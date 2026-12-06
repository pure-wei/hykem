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

enum class WorkspaceLayout { aos, soa, aosoa, compact };
constexpr unsigned tile_items = 8;
static_assert(Parameters<3>::ek_bytes == mlkem768_ek_bytes && Parameters<3>::ct_bytes == mlkem768_ct_bytes);
static_assert(Parameters<4>::ek_bytes == mlkem1024_ek_bytes && Parameters<4>::ct_bytes == mlkem1024_ct_bytes);
using Polynomial = Coefficient[n];

template<unsigned rank>
constexpr std::size_t compact_workspace = rank * rank * sizeof(Polynomial) + Parameters<rank>::noise_polys * noise_bytes;

constexpr unsigned stored_items(WorkspaceLayout layout, unsigned capacity) {
    return layout == WorkspaceLayout::aosoa ? (capacity + tile_items - 1) / tile_items * tile_items : capacity;
}

template<WorkspaceLayout layout, unsigned rank>
struct Workspace {
    static_assert(layout != WorkspaceLayout::aos || rank == mlkem768::k);
    void* base;
    unsigned capacity;
    unsigned item;

    __device__ unsigned char* seed() const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].rho_prf;
        if constexpr (layout == WorkspaceLayout::compact) return packed_noise(0);
        const unsigned count = layout == WorkspaceLayout::aosoa
            ? (capacity + tile_items - 1) / tile_items * tile_items : capacity;
        return static_cast<unsigned char*>(base) + Parameters<rank>::polynomial_fields * count * sizeof(Polynomial) + item * 32;
    }

    __device__ Coefficient* matrix(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].matrix[poly];
        return field_ptr(poly);
    }

    __device__ Coefficient* key(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].public_ntt[poly];
        return field_ptr(rank * rank + poly);
    }

    __device__ Coefficient* noise(unsigned poly) const {
        if constexpr (layout == WorkspaceLayout::aos) return static_cast<Work*>(base)[item].noise[poly];
        return field_ptr(rank * rank + rank + poly);
    }

    __device__ unsigned char* packed_noise(unsigned poly) const {
        return static_cast<unsigned char*>(base) + rank * rank * capacity * sizeof(Polynomial) +
               (poly * capacity + item) * noise_bytes;
    }

    __device__ Coefficient error(unsigned poly, unsigned coefficient) const {
        if constexpr (layout == WorkspaceLayout::compact) {
            const unsigned byte = packed_noise(poly)[coefficient / 2];
            const unsigned nibble = (byte >> (4 * (coefficient % 2))) & 15u;
            return field(q + (nibble & 1) + ((nibble >> 1) & 1) -
                         ((nibble >> 2) & 1) - (nibble >> 3));
        } else {
            return noise(poly)[coefficient];
        }
    }

private:
    __device__ Coefficient* field_ptr(unsigned field_index) const {
        auto* polys = static_cast<Polynomial*>(base);
        if constexpr (layout == WorkspaceLayout::soa || layout == WorkspaceLayout::compact) {
            return polys[field_index * capacity + item];
        } else {
            return polys[(item / tile_items * Parameters<rank>::polynomial_fields + field_index) * tile_items + item % tile_items];
        }
    }
};

template<WorkspaceLayout layout, unsigned rank>
__global__ void mlkem_warp_hash(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    const KeccakWarp warp;
    const auto* key = args.key(item);
    constexpr unsigned rate = 136;
    Lane state = 0;
    for (unsigned offset = 0; offset < Parameters<rank>::ek_bytes / rate * rate; offset += rate) {
        if (warp.lane < rate / 8) state ^= load_word(key + offset + warp.lane * 8);
        state = warp.permute(state);
    }
    constexpr unsigned last = Parameters<rank>::ek_bytes % rate;
    static_assert(last % 8 == 0);
    if (warp.lane < last / 8) state ^= load_word(key + Parameters<rank>::ek_bytes - last + warp.lane * 8);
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
    const Workspace<layout, rank> work{args.workspace, args.capacity, item};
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

template<WorkspaceLayout layout, unsigned rank>
__global__ void mlkem_matrix_gen_fused(KernelArgs args) {
    const unsigned item = blockIdx.x, poly = threadIdx.x / warp_threads;
    if (item >= *args.actual) return;
    const KeccakWarp warp;
    Lane state = 0;
    if (warp.lane < 4) state = load_word(args.key(item) + Parameters<rank>::ek_bytes - 32 + warp.lane * 8);
    else if (warp.lane == 4) state = poly % rank | (poly / rank << 8) | 0x1f0000;
    else if (warp.lane == matrix_rate / 8 - 1) state = Lane{1} << 63;

    const Workspace<layout, rank> work{args.workspace, args.capacity, item};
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
            const unsigned coefficient = used + __popc(first & prior_lanes) + __popc(second & prior_lanes);
            // FIPS 203 rejection branches and writes depend solely on rho.
            if (valid && a < q && coefficient < n) output[coefficient] = a;
            const unsigned next = coefficient + (a < q);
            if (valid && b < q && next < n) output[next] = b;
            used += __popc(first) + __popc(second);
        }
    }
}

template<WorkspaceLayout layout, unsigned rank>
__global__ void mlkem_noise_decode_fused(KernelArgs args) {
    static_assert(Parameters<rank>::eta1 == 2 && Parameters<rank>::eta2 == 2);
    const unsigned item = blockIdx.x, poly = threadIdx.x / warp_threads;
    if (item >= *args.actual) return;
    const Workspace<layout, rank> work{args.workspace, args.capacity, item};
    if constexpr (layout == WorkspaceLayout::compact) {
        const KeccakWarp warp;
        Lane state = 0;
        if (warp.lane < 4) state = load_word(work.seed() + warp.lane * 8);
        else if (warp.lane == 4) state = poly | 0x1f00;
        else if (warp.lane == 16) state = Lane{1} << 63;
        // All warps read the PRF seed before polynomial zero reuses its range.
        __syncthreads();
        state = warp.permute(state);
        if (warp.lane < noise_bytes / sizeof(Lane)) {
            store_word(work.packed_noise(poly) + warp.lane * sizeof(Lane), state);
        }
    } else if (poly < Parameters<rank>::noise_polys) {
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
        const unsigned index = poly - Parameters<rank>::noise_polys;
        auto* output = work.key(index);
        const auto* packed = args.key(item) + index * n * 3 / 2;
        for (unsigned pair = lane; pair < n / 2; pair += warp_threads) {
            const auto* bytes = packed + 3 * pair;
            output[2 * pair] = bytes[0] | ((bytes[1] & 15) << 8);
            output[2 * pair + 1] = (bytes[1] >> 4) | (bytes[2] << 4);
        }
    }
}

// FIPS 203 ByteEncode for eight 11-bit or 5-bit coefficients. Each half
// ends at a nibble boundary and only one thread writes the resulting bytes.
template<unsigned bits, typename CoefficientAt>
__device__ void pack_eight(unsigned char* output, CoefficientAt at) {
    static_assert(bits == 11 || bits == 5);
    Lane low = 0, high = 0;
    #pragma unroll
    for (unsigned step = 0; step < 4; ++step) {
        low |= static_cast<Lane>(compress<bits>(at(step))) << (bits * step);
        high |= static_cast<Lane>(compress<bits>(at(step + 4))) << (bits * step);
    }
    constexpr unsigned middle = bits / 2;
    #pragma unroll
    for (unsigned byte = 0; byte < middle; ++byte) {
        output[byte] = static_cast<unsigned char>(low >> (8 * byte));
        output[middle + 1 + byte] = static_cast<unsigned char>(high >> (4 + 8 * byte));
    }
    output[middle] = static_cast<unsigned char>((low >> (8 * middle)) | (high << 4));
}

template<WorkspaceLayout layout, unsigned rank>
__global__ void mlkem_ntt_fused(KernelArgs args) {
    const unsigned item = blockIdx.x, pair = threadIdx.x;
    if (item >= *args.actual) return;
    const Workspace<layout, rank> work{args.workspace, args.capacity, item};
    constexpr unsigned cipher_polys = Parameters<rank>::cipher_polys;
    __shared__ Coefficient r[rank][n];
    __shared__ Coefficient u[cipher_polys][n];

    for (unsigned poly = 0; poly < rank; ++poly) {
        if constexpr (layout == WorkspaceLayout::compact) {
            r[poly][pair] = work.error(poly, pair);
            r[poly][pair + n / 2] = work.error(poly, pair + n / 2);
        } else {
            const auto* sampled = work.noise(poly);
            r[poly][pair] = sampled[pair];
            r[poly][pair + n / 2] = sampled[pair + n / 2];
        }
    }
    __syncthreads();
    for (unsigned len = n / 2; len >= 2; len /= 2) {
        const unsigned group = pair / len, index = 2 * len * group + pair % len;
        const unsigned zeta = zetas[n / (2 * len) + group];
        for (unsigned poly = 0; poly < rank; ++poly) {
            const unsigned a = r[poly][index], b = field(zeta * r[poly][index + len]);
            r[poly][index] = field(a + b);
            r[poly][index + len] = field(a + q - b);
        }
        __syncthreads();
    }

    const unsigned gamma = pair % 2 == 0 ? zetas[64 + pair / 2] : q - zetas[64 + pair / 2];
    for (unsigned out = 0; out < cipher_polys; ++out) {
        unsigned x = 0, y = 0;
        for (unsigned row = 0; row < rank; ++row) {
            unsigned a0, a1;
            if constexpr (layout == WorkspaceLayout::compact) {
                if (out == rank) {
                    const auto* packed = args.key(item) + row * n * 3 / 2 + 3 * pair;
                    const unsigned middle = packed[1];
                    a0 = packed[0] | ((middle & 15) << 8);
                    a1 = (middle >> 4) | (packed[2] << 4);
                } else {
                    const auto* a = work.matrix(row * rank + out);
                    a0 = a[2 * pair];
                    a1 = a[2 * pair + 1];
                }
            } else {
                const auto* a = out == rank ? work.key(row) : work.matrix(row * rank + out);
                a0 = a[2 * pair];
                a1 = a[2 * pair + 1];
            }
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
    const auto* coins = args.random(item);
    const auto* e2 = layout == WorkspaceLayout::compact ? nullptr : work.noise(2 * rank);
    constexpr unsigned du = Parameters<rank>::du, dv = Parameters<rank>::dv;
    constexpr unsigned poly_bytes = n * du / 8;
    if constexpr (rank == 4) {
        if (pair < n / 8) {
            const unsigned first = 8 * pair;
            for (unsigned poly = 0; poly < rank; ++poly) {
                const auto* error = layout == WorkspaceLayout::compact ? nullptr : work.noise(rank + poly);
                const auto* product = u[poly];
                pack_eight<du>(ct + poly_bytes * poly + du * pair, [&](unsigned step) {
                    const unsigned index = first + step;
                    const auto e = layout == WorkspaceLayout::compact ? work.error(rank + poly, index) : error[index];
                    return field(field(product[index] * 3303u) + e);
                });
            }
            const unsigned message = coins[pair];
            const auto* product = u[rank];
            pack_eight<dv>(ct + poly_bytes * rank + dv * pair, [&](unsigned step) {
                const unsigned index = first + step;
                const auto e = layout == WorkspaceLayout::compact ? work.error(2 * rank, index) : e2[index];
                return field(field(product[index] * 3303u) + e + ((message >> step) & 1u) * 1665u);
            });
        }
    } else {
        if (pair < n / 4) {
            for (unsigned poly = 0; poly < rank; ++poly) {
                const auto* error = layout == WorkspaceLayout::compact ? nullptr : work.noise(rank + poly);
                Lane packed = 0;
                for (unsigned step = 0; step < 4; ++step) {
                    const unsigned index = pair * 4 + step;
                    const unsigned coefficient = field(field(u[poly][index] * 3303u) +
                        (layout == WorkspaceLayout::compact ? work.error(rank + poly, index) : error[index]));
                    packed |= static_cast<Lane>(compress<du>(coefficient)) << (du * step);
                }
                for (unsigned byte = 0; byte < 5; ++byte) {
                    ct[poly_bytes * poly + 5 * pair + byte] = static_cast<unsigned char>(packed >> (8 * byte));
                }
            }
        }
        const unsigned index = 2 * pair;
        const unsigned bits = coins[index / 8] >> (index % 8);
        const unsigned a = field(field(u[rank][index] * 3303u) +
            (layout == WorkspaceLayout::compact ? work.error(2 * rank, index) : e2[index]) + (bits & 1u) * 1665u);
        const unsigned b = field(field(u[rank][index + 1] * 3303u) +
            (layout == WorkspaceLayout::compact ? work.error(2 * rank, index + 1) : e2[index + 1]) +
            ((bits >> 1u) & 1u) * 1665u);
        ct[poly_bytes * rank + pair] = compress<dv>(a) | (compress<dv>(b) << dv);
    }
    __syncthreads();

    for (unsigned poly = 0; poly < rank; ++poly) {
        auto* values = static_cast<volatile Coefficient*>(r[poly]);
        values[pair] = values[pair + n / 2] = 0;
    }
    for (unsigned poly = 0; poly < cipher_polys; ++poly) {
        auto* values = static_cast<volatile Coefficient*>(u[poly]);
        values[pair] = values[pair + n / 2] = 0;
    }
}

template<WorkspaceLayout layout, unsigned rank>
void launch(KernelArgs args, unsigned grid, cudaStream_t stream, const cudaEvent_t* events,
            unsigned flags, GpuImplementation impl) {
    const auto record = [&](unsigned stage, const char* name) {
        require_cuda(cudaGetLastError(), name);
        if (events != nullptr) require_cuda(cudaEventRecordWithFlags(events[stage], stream, flags),
                                            "record V2 kernel stage");
    };
    mlkem_warp_hash<layout, rank><<<grid, warp_threads, 0, stream>>>(args);
    record(0, "launch warp ML-KEM digest");
    if constexpr (rank == mlkem768::k) {
        if (impl == GpuImplementation::cuda_v2_hash) {
            launch_cuda_after_hash(args, grid, stream, events, flags);
            return;
        }
    }
    mlkem_matrix_gen_fused<layout, rank><<<grid, rank * rank * warp_threads, 0, stream>>>(args);
    record(1, "launch fused ML-KEM matrix generation");
    constexpr auto noise_warps = Parameters<rank>::noise_polys + (layout == WorkspaceLayout::compact ? 0 : rank);
    mlkem_noise_decode_fused<layout, rank><<<grid, noise_warps * warp_threads, 0, stream>>>(args);
    record(2, "launch fused ML-KEM noise and decode");
    if constexpr (rank == mlkem768::k) {
        if (impl == GpuImplementation::cuda_v2_sampling) {
            launch_cuda_ntt_pipeline(args, grid, stream, events ? events + 3 : nullptr, flags);
            return;
        }
    }
    mlkem_ntt_fused<layout, rank><<<grid, n / 2, 0, stream>>>(args);
    record(3, "launch fused ML-KEM NTT and encoding");
}

WorkspaceLayout layout_for(GpuImplementation impl) {
    if (impl == GpuImplementation::cuda_v2_aosoa) return WorkspaceLayout::aosoa;
    if (impl == GpuImplementation::cuda_v2) return WorkspaceLayout::compact;
    if (impl == GpuImplementation::cuda_v2_soa || impl == GpuImplementation::cuda_v2_legacy) return WorkspaceLayout::soa;
    return WorkspaceLayout::aos;
}

}  // namespace

std::size_t cuda_v2_workspace_bytes(GpuImplementation impl, Group group, unsigned capacity) {
    if (impl == GpuImplementation::cuda_v2) {
        return capacity * (group == Group::p384_mlkem1024 ? compact_workspace<4> : compact_workspace<3>);
    }
    if (group == Group::p384_mlkem1024) {
        return static_cast<std::size_t>(capacity) * (Parameters<4>::polynomial_fields * sizeof(Polynomial) + 32);
    }
    const auto layout = layout_for(impl);
    if (layout == WorkspaceLayout::aos) return static_cast<std::size_t>(capacity) * sizeof(Work);
    return static_cast<std::size_t>(stored_items(layout, capacity)) *
           (Parameters<mlkem768::k>::polynomial_fields * sizeof(Polynomial) + 32);
}

void launch_cuda_v2(GpuImplementation impl, Group group, KernelArgs args, unsigned grid, cudaStream_t stream,
                    const cudaEvent_t* phase_events, unsigned event_flags) {
    if (impl == GpuImplementation::cuda_v2) {
        if (group == Group::p384_mlkem1024) {
            launch<WorkspaceLayout::compact, 4>(args, grid, stream, phase_events, event_flags, impl);
        } else {
            launch<WorkspaceLayout::compact, 3>(args, grid, stream, phase_events, event_flags, impl);
        }
        return;
    }
    if (group == Group::p384_mlkem1024) {
        launch<WorkspaceLayout::soa, 4>(args, grid, stream, phase_events, event_flags, impl);
        return;
    }
    switch (layout_for(impl)) {
        case WorkspaceLayout::aos:
            launch<WorkspaceLayout::aos, mlkem768::k>(args, grid, stream, phase_events, event_flags, impl);
            break;
        case WorkspaceLayout::soa:
            launch<WorkspaceLayout::soa, mlkem768::k>(args, grid, stream, phase_events, event_flags, impl);
            break;
        case WorkspaceLayout::aosoa:
            launch<WorkspaceLayout::aosoa, mlkem768::k>(args, grid, stream, phase_events, event_flags, impl);
            break;
        case WorkspaceLayout::compact:
            throw std::logic_error("compact path must be dispatched by rank");
    }
}

}  // namespace hykem::gpu_detail
