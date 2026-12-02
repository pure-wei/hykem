#include "gpu_internal.hpp"
#include "mlkem768_device.cuh"

#include <cstring>

namespace hykem::gpu_detail {
namespace {

using namespace mlkem768;
constexpr unsigned warp_threads = 32;
constexpr unsigned warp_mask = 0xffffffffU;

__device__ __constant__ Lane round_constants[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

// Indexed solely by public lane ID, x + 5*y.
__device__ __constant__ unsigned rotations[25] = {
     0,  1, 62, 28, 27,
    36, 44,  6, 55, 20,
     3, 10, 43, 25, 39,
    41, 45, 15, 21,  8,
    18,  2, 61, 56, 14
};

__device__ __forceinline__ Lane load_word(const unsigned char* address) {
    Lane value;
    memcpy(&value, address, sizeof(value));
    return value;
}

__device__ __forceinline__ void store_word(unsigned char* address, Lane value) {
    memcpy(address, &value, sizeof(value));
}

__device__ __forceinline__ Lane shuffle(Lane value, unsigned source) {
    return __shfl_sync(warp_mask, value, source);
}

__device__ __forceinline__ Lane rotate(Lane value, unsigned bits) {
    return (value << bits) | (value >> ((0u - bits) & 63));
}

struct KeccakWarp {
    const unsigned lane = threadIdx.x % warp_threads;
    const unsigned index = lane % 25;
    const unsigned x = index % 5, y = index / 5;
    const unsigned left = (x + 4) % 5, right = (x + 1) % 5, next = (x + 2) % 5;
    const unsigned pre_pi = (x + 3 * y) % 5 + 5 * x;
    const unsigned rotation = rotations[index];

    // All 32 lanes participate. Only lanes 0–24 hold the state, and shuffle
    // sources always refer to one of those lanes.
    __device__ __forceinline__ Lane permute(Lane state) const {
        #pragma unroll 1
        for (unsigned round = 0; round < 24; ++round) {
            const auto parity = shuffle(state, x) ^ shuffle(state, x + 5) ^
                                shuffle(state, x + 10) ^ shuffle(state, x + 15) ^ shuffle(state, x + 20);
            const auto theta = shuffle(parity, left) ^ rotate(shuffle(parity, right), 1);
            const auto b = shuffle(rotate(state ^ theta, rotation), pre_pi);
            state = b ^ (~shuffle(b, 5 * y + right) & shuffle(b, 5 * y + next));
            if (lane == 0) state ^= round_constants[round];
        }
        return state;
    }
};

enum class WorkspaceLayout { aos, soa, aosoa };
constexpr unsigned tile_items = 8;
constexpr unsigned polynomial_fields = k * k + k + noise_count;
using Polynomial = Coefficient[n];

constexpr unsigned stored_items(WorkspaceLayout layout, unsigned capacity) {
    return layout == WorkspaceLayout::aosoa ? (capacity + tile_items - 1) / tile_items * tile_items : capacity;
}

template<WorkspaceLayout layout>
struct Workspace {
    void* base;
    unsigned capacity;
    unsigned item;

    __device__ unsigned char* seed() const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].rho_prf;
        const unsigned count = layout == WorkspaceLayout::aosoa
            ? (capacity + tile_items - 1) / tile_items * tile_items : capacity;
        return static_cast<unsigned char*>(base) + polynomial_fields * count * sizeof(Polynomial) + item * 32;
    }

    __device__ Coefficient* matrix(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].matrix[poly];
        return field_ptr(poly);
    }

    __device__ Coefficient* key(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].public_ntt[poly];
        return field_ptr(k * k + poly);
    }

    __device__ Coefficient* noise(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].noise[poly];
        return field_ptr(k * k + k + poly);
    }

private:
    __device__ Coefficient* field_ptr(unsigned field_index) const {
        auto* polys = static_cast<Polynomial*>(base);
        if constexpr (layout == WorkspaceLayout::soa) {
            return polys[field_index * capacity + item];
        } else {
            return polys[(item / tile_items * polynomial_fields + field_index) * tile_items + item % tile_items];
        }
    }
};

template<WorkspaceLayout layout>
__global__ void mlkem_warp_hash(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    const KeccakWarp warp;
    const auto* key = args.key(item);
    constexpr unsigned rate = 136;
    Lane state = 0;
    for (unsigned offset = 0; offset < mlkem768_ek_bytes / rate * rate; offset += rate) {
        if (warp.lane < rate / 8) state ^= load_word(key + offset + warp.lane * 8);
        state = warp.permute(state);
    }
    constexpr unsigned last = mlkem768_ek_bytes % rate;
    static_assert(last % 8 == 0);
    if (warp.lane < last / 8) state ^= load_word(key + mlkem768_ek_bytes - last + warp.lane * 8);
    if (warp.lane == last / 8) state ^= 0x06;
    if (warp.lane == rate / 8 - 1) state ^= Lane{1} << 63;
    state = warp.permute(state);

    // G(coins || SHA3-256(ek)), a single padded SHA3-512 block.
    const Lane hash = shuffle(state, (warp.lane + 28) % warp_threads);
    state = 0;
    if (warp.lane < 4) state = load_word(args.random(item) + warp.lane * 8);
    else if (warp.lane < 8) state = hash;
    else if (warp.lane == 8) state = (Lane{1} << 63) | 0x06;
    state = warp.permute(state);
    const Workspace<layout> work{args.workspace, args.capacity, item};
    if (warp.lane < 4) store_word(args.secret(item) + warp.lane * 8, state);
    else if (warp.lane < 8) store_word(work.seed() + (warp.lane - 4) * 8, state);
}

// Extract an unaligned little-endian triplet directly from distributed
// Keccak lanes. The offsets and the matrix state are public.
__device__ unsigned triplet(Lane state, unsigned offset) {
    const unsigned src = offset / 8;
    const unsigned shift = (offset % 8) * 8;
    const auto low = shuffle(state, src);
    const auto high = shuffle(state, (src + 1) % warp_threads);
    const auto word = (low >> shift) | (shift == 0 ? 0 : high << (64 - shift));
    return static_cast<unsigned>(word) & 0xffffff;
}

template<WorkspaceLayout layout>
__global__ void mlkem_matrix_gen_fused(KernelArgs args) {
    const unsigned item = blockIdx.x, poly = threadIdx.x / warp_threads;
    if (item >= *args.actual) return;
    const KeccakWarp warp;
    Lane state = 0;
    if (warp.lane < 4) state = load_word(args.key(item) + mlkem768_ek_bytes - 32 + warp.lane * 8);
    else if (warp.lane == 4) state = poly % k | (poly / k << 8) | 0x1f0000;
    else if (warp.lane == matrix_rate / 8 - 1) state = Lane{1} << 63;

    const Workspace<layout> work{args.workspace, args.capacity, item};
    auto* output = work.matrix(poly);
    const unsigned prior_lanes = (1u << warp.lane) - 1;
    unsigned used = 0;
    while (used < n) {
        state = warp.permute(state);
        for (unsigned start = 0; start < matrix_rate / 3 && used < n; start += warp_threads) {
            const unsigned pair = start + warp.lane;
            const bool valid = pair < matrix_rate / 3;
            const unsigned bits = triplet(state, valid ? 3 * pair : 0);
            const unsigned a = bits & 4095u, b = bits >> 12;
            const auto first = __ballot_sync(warp_mask, valid && a < q);
            const auto second = __ballot_sync(warp_mask, valid && b < q);
            const unsigned rank = used + __popc(first & prior_lanes) + __popc(second & prior_lanes);
            // FIPS 203 rejection branches and writes depend solely on rho.
            if (valid && a < q && rank < n) output[rank] = a;
            const unsigned next = rank + (a < q);
            if (valid && b < q && next < n) output[next] = b;
            used += __popc(first) + __popc(second);
        }
    }
}

template<WorkspaceLayout layout>
__global__ void mlkem_noise_decode_fused(KernelArgs args) {
    const unsigned item = blockIdx.x, poly = threadIdx.x / warp_threads;
    if (item >= *args.actual) return;
    const Workspace<layout> work{args.workspace, args.capacity, item};
    if (poly < noise_count) {
        const KeccakWarp warp;
        Lane state = 0;
        if (warp.lane < 4) state = load_word(work.seed() + warp.lane * 8);
        else if (warp.lane == 4) state = poly | 0x1f00;
        else if (warp.lane == 16) state = Lane{1} << 63;
        state = warp.permute(state);
        auto* output = work.noise(poly);
        for (unsigned base = 0; base < n; base += warp_threads) {
            const unsigned coefficient = base + warp.lane;
            const auto bits = shuffle(state, coefficient / 16);
            const unsigned nibble = (bits >> (4 * (coefficient % 16))) & 15u;
            output[coefficient] = field(q + (nibble & 1) + ((nibble >> 1) & 1) -
                                       ((nibble >> 2) & 1) - (nibble >> 3));
        }
    } else {
        const unsigned lane = threadIdx.x % warp_threads;
        const unsigned index = poly - noise_count;
        auto* output = work.key(index);
        const auto* packed = args.key(item) + index * n * 3 / 2;
        for (unsigned pair = lane; pair < n / 2; pair += warp_threads) {
            const auto* bytes = packed + 3 * pair;
            output[2 * pair] = bytes[0] | ((bytes[1] & 15) << 8);
            output[2 * pair + 1] = (bytes[1] >> 4) | (bytes[2] << 4);
        }
    }
}

template<WorkspaceLayout layout>
__global__ void mlkem_ntt_fused(KernelArgs args) {
    const unsigned item = blockIdx.x, pair = threadIdx.x;
    if (item >= *args.actual) return;
    const Workspace<layout> work{args.workspace, args.capacity, item};
    __shared__ Coefficient r[k][n];
    __shared__ Coefficient u[cipher_polys][n];

    for (unsigned poly = 0; poly < k; ++poly) {
        const auto* sampled = work.noise(poly);
        r[poly][pair] = sampled[pair];
        r[poly][pair + n / 2] = sampled[pair + n / 2];
    }
    __syncthreads();
    for (unsigned len = n / 2; len >= 2; len /= 2) {
        const unsigned group = pair / len, index = 2 * len * group + pair % len;
        const unsigned zeta = zetas[n / (2 * len) + group];
        for (unsigned poly = 0; poly < k; ++poly) {
            const unsigned a = r[poly][index], b = field(zeta * r[poly][index + len]);
            r[poly][index] = field(a + b);
            r[poly][index + len] = field(a + q - b);
        }
        __syncthreads();
    }

    const unsigned gamma = pair % 2 == 0 ? zetas[64 + pair / 2] : q - zetas[64 + pair / 2];
    for (unsigned out = 0; out < cipher_polys; ++out) {
        unsigned x = 0, y = 0;
        for (unsigned row = 0; row < k; ++row) {
            const auto* a = out == k ? work.key(row) : work.matrix(row * k + out);
            const unsigned a0 = a[2 * pair], a1 = a[2 * pair + 1];
            const unsigned b0 = r[row][2 * pair], b1 = r[row][2 * pair + 1];
            x += a0 * b0 + field(a1 * b1) * gamma;
            y += a0 * b1 + a1 * b0;
        }
        u[out][2 * pair] = field(x);
        u[out][2 * pair + 1] = field(y);
    }
    __syncthreads();
    for (unsigned len = 2; len <= n / 2; len *= 2) {
        const unsigned groups = n / (2 * len), group = pair / len;
        const unsigned index = 2 * len * group + pair % len;
        const unsigned zeta = zetas[2 * groups - 1 - group];
        for (unsigned poly = 0; poly < cipher_polys; ++poly) {
            const unsigned a = u[poly][index], b = u[poly][index + len];
            u[poly][index] = field(a + b);
            u[poly][index + len] = field((q + b - a) * zeta);
        }
        __syncthreads();
    }

    auto* ct = args.ciphertext(item);
    if (pair < n / 4) {
        for (unsigned poly = 0; poly < k; ++poly) {
            const auto* error = work.noise(k + poly);
            Lane packed = 0;
            for (unsigned step = 0; step < 4; ++step) {
                const unsigned index = pair * 4 + step;
                const unsigned coefficient = field(field(u[poly][index] * 3303u) + error[index]);
                packed |= static_cast<Lane>(compress<10>(coefficient)) << (10 * step);
            }
            for (unsigned byte = 0; byte < 5; ++byte) {
                ct[320 * poly + 5 * pair + byte] = static_cast<unsigned char>(packed >> (8 * byte));
            }
        }
    }
    const auto* coins = args.random(item);
    const auto* e2 = work.noise(2 * k);
    const unsigned index = 2 * pair;
    const unsigned bits = coins[index / 8] >> (index % 8);
    const unsigned a = field(field(u[k][index] * 3303u) + e2[index] + (bits & 1u) * 1665u);
    const unsigned b = field(field(u[k][index + 1] * 3303u) + e2[index + 1] + ((bits >> 1u) & 1u) * 1665u);
    ct[320 * k + pair] = compress<4>(a) | (compress<4>(b) << 4);
    __syncthreads();

    for (unsigned poly = 0; poly < k; ++poly) {
        auto* values = static_cast<volatile Coefficient*>(r[poly]);
        values[pair] = values[pair + n / 2] = 0;
    }
    for (unsigned poly = 0; poly < cipher_polys; ++poly) {
        auto* values = static_cast<volatile Coefficient*>(u[poly]);
        values[pair] = values[pair + n / 2] = 0;
    }
}

template<WorkspaceLayout layout>
void launch(KernelArgs args, unsigned grid, cudaStream_t stream, const cudaEvent_t* events,
            unsigned flags, GpuImplementation impl) {
    const auto record = [&](unsigned stage, const char* name) {
        require_cuda(cudaGetLastError(), name);
        if (events != nullptr) require_cuda(cudaEventRecordWithFlags(events[stage], stream, flags),
                                            "record V2 kernel stage");
    };
    mlkem_warp_hash<layout><<<grid, warp_threads, 0, stream>>>(args);
    record(0, "launch warp ML-KEM digest");
    if (impl == GpuImplementation::cuda_v2_hash) {
        launch_cuda_after_hash(args, grid, stream, events, flags);
        return;
    }
    mlkem_matrix_gen_fused<layout><<<grid, k * k * warp_threads, 0, stream>>>(args);
    record(1, "launch fused ML-KEM matrix generation");
    mlkem_noise_decode_fused<layout><<<grid, (noise_count + k) * warp_threads, 0, stream>>>(args);
    record(2, "launch fused ML-KEM noise and decode");
    if (impl == GpuImplementation::cuda_v2_sampling) {
        launch_cuda_ntt_pipeline(args, grid, stream, events ? events + 3 : nullptr, flags);
    } else {
        mlkem_ntt_fused<layout><<<grid, n / 2, 0, stream>>>(args);
        record(3, "launch fused ML-KEM NTT and encoding");
    }
}

WorkspaceLayout layout_for(GpuImplementation impl) {
    if (impl == GpuImplementation::cuda_v2_aosoa) return WorkspaceLayout::aosoa;
    if (impl == GpuImplementation::cuda_v2_soa || impl == GpuImplementation::cuda_v2) return WorkspaceLayout::soa;
    return WorkspaceLayout::aos;
}

}  // namespace

std::size_t cuda_v2_workspace_bytes(GpuImplementation impl, unsigned capacity) {
    const auto layout = layout_for(impl);
    if (layout == WorkspaceLayout::aos) return static_cast<std::size_t>(capacity) * sizeof(Work);
    return static_cast<std::size_t>(stored_items(layout, capacity)) * (polynomial_fields * sizeof(Polynomial) + 32);
}

void launch_cuda_v2(GpuImplementation impl, KernelArgs args, unsigned grid, cudaStream_t stream,
                    const cudaEvent_t* phase_events, unsigned event_flags) {
    switch (layout_for(impl)) {
        case WorkspaceLayout::aos:
            launch<WorkspaceLayout::aos>(args, grid, stream, phase_events, event_flags, impl);
            break;
        case WorkspaceLayout::soa:
            launch<WorkspaceLayout::soa>(args, grid, stream, phase_events, event_flags, impl);
            break;
        case WorkspaceLayout::aosoa:
            launch<WorkspaceLayout::aosoa>(args, grid, stream, phase_events, event_flags, impl);
            break;
    }
}

}  // namespace hykem::gpu_detail
