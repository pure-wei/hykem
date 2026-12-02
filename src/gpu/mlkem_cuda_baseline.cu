#include "gpu_internal.hpp"

#include <cstdint>

namespace hykem::gpu_detail {
namespace {

constexpr unsigned q = 3329;
constexpr unsigned n = 256;
constexpr unsigned k = 3;
constexpr unsigned matrix_rate = 168;
constexpr unsigned matrix_bytes = 3 * matrix_rate;
constexpr unsigned noise_bytes = 128;
constexpr unsigned noise_count = 2 * k + 1;
constexpr unsigned cipher_polys = k + 1;
using Coefficient = std::uint16_t;
using Lane = std::uint64_t;

// FIPS 203 Algorithms 7–14 and 17. Each work item owns all of its
// intermediates. Thread and address selection use only public indices.
struct Work {
    unsigned char rho_prf[32];
    Lane matrix_state[k * k][25];
    unsigned char matrix_stream[k * k][matrix_bytes];
    unsigned char noise_stream[noise_count][noise_bytes];
    Coefficient matrix[k * k][n];
    Coefficient public_ntt[k][n];
    Coefficient noise[noise_count][n];
    Coefficient product[cipher_polys][n];
};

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
__device__ __constant__ unsigned rotations[24] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
};
__device__ __constant__ unsigned permutation[24] = {
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
};

__device__ __constant__ Coefficient zetas[128] = {
    1, 1729, 2580, 3289, 2642, 630, 1897, 848,
    1062, 1919, 193, 797, 2786, 3260, 569, 1746,
    296, 2447, 1339, 1476, 3046, 56, 2240, 1333,
    1426, 2094, 535, 2882, 2393, 2879, 1974, 821,
    289, 331, 3253, 1756, 1197, 2304, 2277, 2055,
    650, 1977, 2513, 632, 2865, 33, 1320, 1915,
    2319, 1435, 807, 452, 1438, 2868, 1534, 2402,
    2647, 2617, 1481, 648, 2474, 3110, 1227, 910,
    17, 2761, 583, 2649, 1637, 723, 2288, 1100,
    1409, 2662, 3281, 233, 756, 2156, 3015, 3050,
    1703, 1651, 2789, 1789, 1847, 952, 1461, 2687,
    939, 2308, 2437, 2388, 733, 2337, 268, 641,
    1584, 2298, 2037, 3220, 375, 2549, 2090, 1645,
    1063, 319, 2773, 757, 2099, 561, 2466, 2594,
    2804, 1092, 403, 1026, 1143, 2150, 2775, 886,
    1722, 1212, 1874, 1029, 2110, 2935, 885, 2154,
};  // zetas[i] = 17^BitRev7(i) mod 3329

template<class T, unsigned count>
__device__ void wipe(T (&data)[count]) {
    volatile T* p = data;
    for (unsigned i = 0; i < count; ++i) p[i] = 0;
}

__device__ Lane rotate(Lane a, unsigned bits) {
    return (a << bits) | (a >> (64 - bits));
}

__device__ void keccak(Lane* a) {
    Lane columns[5];
    for (unsigned r = 0; r < 24; ++r) {
        for (unsigned x = 0; x < 5; ++x) {
            columns[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for (unsigned x = 0; x < 5; ++x) {
            const auto d = columns[(x + 4) % 5] ^ rotate(columns[(x + 1) % 5], 1);
            for (unsigned i = x; i < 25; i += 5) a[i] ^= d;
        }
        auto carry = a[1];
        for (unsigned i = 0; i < 24; ++i) {
            const auto destination = permutation[i];
            const auto next = a[destination];
            a[destination] = rotate(carry, rotations[i]);
            carry = next;
        }
        for (unsigned y = 0; y < 25; y += 5) {
            for (unsigned x = 0; x < 5; ++x) columns[x] = a[y + x];
            for (unsigned x = 0; x < 5; ++x) {
                a[y + x] = columns[x] ^ ((~columns[(x + 1) % 5]) & columns[(x + 2) % 5]);
            }
        }
        a[0] ^= round_constants[r];
    }
    wipe(columns);
}

__device__ void xor_byte(Lane* a, unsigned position, unsigned char byte) {
    a[position / 8] ^= static_cast<Lane>(byte) << (8 * (position % 8));
}

__device__ unsigned char get_byte(const Lane* a, unsigned position) {
    return static_cast<unsigned char>(a[position / 8] >> (8 * (position % 8)));
}

template<unsigned rate, unsigned char domain>
__device__ void absorb(Lane* a, const unsigned char* input, unsigned length) {
    for (unsigned i = 0; i < 25; ++i) a[i] = 0;
    while (length >= rate) {
        for (unsigned i = 0; i < rate; ++i) xor_byte(a, i, input[i]);
        keccak(a);
        input += rate;
        length -= rate;
    }
    for (unsigned i = 0; i < length; ++i) xor_byte(a, i, input[i]);
    xor_byte(a, length, domain);
    xor_byte(a, rate - 1, 0x80);
    keccak(a);
}

template<unsigned rate, unsigned char domain>
__device__ void digest(const unsigned char* input, unsigned length, unsigned char* output,
                       unsigned output_bytes) {
    Lane state[25];
    absorb<rate, domain>(state, input, length);
    for (unsigned i = 0; i < output_bytes; ++i) output[i] = get_byte(state, i);
    wipe(state);
}

__device__ unsigned field(unsigned a) { return a % q; }

__global__ void mlkem_hash(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    unsigned char message[64];
    unsigned char key_and_seed[64];
    const auto* ek = args.ek + item * mlkem768_ek_bytes;
    const auto* coins = args.coins + item * mlkem768_secret_bytes;
    for (unsigned i = 0; i < 32; ++i) message[i] = coins[i];
    digest<136, 0x06>(ek, mlkem768_ek_bytes, message + 32, 32);  // SHA3-256
    digest<72, 0x06>(message, sizeof(message), key_and_seed, 64);  // SHA3-512
    for (unsigned i = 0; i < 32; ++i) {
        args.ss[item * mlkem768_secret_bytes + i] = key_and_seed[i];
        work.rho_prf[i] = key_and_seed[i + 32];
    }
    wipe(message);
    wipe(key_and_seed);
}

__global__ void mlkem_matrix_xof(KernelArgs args) {
    const unsigned item = blockIdx.x, poly = threadIdx.x;
    if (item >= *args.actual || poly >= k * k) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    const auto* rho = args.ek + (item + 1) * mlkem768_ek_bytes - 32;
    unsigned char seed[34];
    for (unsigned i = 0; i < 32; ++i) seed[i] = rho[i];
    // FIPS 203 creates A[i,j] with indices (j,i). Encryption uses A^T.
    seed[32] = static_cast<unsigned char>(poly % k);
    seed[33] = static_cast<unsigned char>(poly / k);
    auto* state = work.matrix_state[poly];
    absorb<matrix_rate, 0x1f>(state, seed, sizeof(seed));  // SHAKE128
    for (unsigned block = 0; block < matrix_bytes / matrix_rate; ++block) {
        if (block != 0) keccak(state);
        for (unsigned i = 0; i < matrix_rate; ++i) {
            work.matrix_stream[poly][block * matrix_rate + i] = get_byte(state, i);
        }
    }
}

__device__ void accept_pair(Coefficient* dest, unsigned& used, unsigned a, unsigned b, unsigned c) {
    const auto first = a | ((b & 15) << 8);
    const auto second = (b >> 4) | (c << 4);
    // Rejection depends exclusively on public rho and (row,col).
    if (first < q) dest[used++] = first;
    if (used < n && second < q) dest[used++] = second;
}

__global__ void mlkem_matrix_sample(KernelArgs args) {
    const unsigned item = blockIdx.x, poly = threadIdx.x;
    if (item >= *args.actual || poly >= k * k) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    auto* output = work.matrix[poly];
    const auto* bytes = work.matrix_stream[poly];
    unsigned used = 0;
    for (unsigned i = 0; i < matrix_bytes && used < n; i += 3) {
        accept_pair(output, used, bytes[i], bytes[i + 1], bytes[i + 2]);
    }
    auto* state = work.matrix_state[poly];
    while (used < n) {
        keccak(state);
        for (unsigned i = 0; i < matrix_rate && used < n; i += 3) {
            accept_pair(output, used, get_byte(state, i), get_byte(state, i + 1), get_byte(state, i + 2));
        }
    }
}

__global__ void mlkem_noise_xof(KernelArgs args) {
    const unsigned item = blockIdx.x, nonce = threadIdx.x;
    if (item >= *args.actual || nonce >= noise_count) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    unsigned char seed[33];
    for (unsigned i = 0; i < 32; ++i) seed[i] = work.rho_prf[i];
    seed[32] = nonce;
    digest<136, 0x1f>(seed, sizeof(seed), work.noise_stream[nonce], noise_bytes);  // SHAKE256 PRF
    wipe(seed);
}

__global__ void mlkem_noise_sample_decode(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    const auto* ek = args.ek + item * mlkem768_ek_bytes;
    for (unsigned i = threadIdx.x; i < noise_count * n; i += blockDim.x) {
        const auto bit = (work.noise_stream[i / n][i % n / 2] >> (4 * (i % 2))) & 15u;
        work.noise[i / n][i % n] = field(q + (bit & 1) + ((bit >> 1) & 1) -
                                        ((bit >> 2) & 1) - (bit >> 3));
    }
    for (unsigned i = threadIdx.x; i < k * n / 2; i += blockDim.x) {
        const unsigned byte = 3 * i;
        auto* poly = work.public_ntt[i / (n / 2)];
        const unsigned pair = i % (n / 2);
        poly[2 * pair] = ek[byte] | ((ek[byte + 1] & 15) << 8);
        poly[2 * pair + 1] = (ek[byte + 1] >> 4) | (ek[byte + 2] << 4);
    }
}

__global__ void mlkem_ntt(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto* poly = static_cast<Work*>(args.workspace)[item].noise[blockIdx.y];
    const unsigned pair = threadIdx.x;
    for (unsigned len = n / 2; len >= 2; len /= 2) {
        const unsigned group = pair / len;
        const unsigned index = 2 * len * group + pair % len;
        const unsigned a = poly[index], b = field(zetas[n / (2 * len) + group] * poly[index + len]);
        poly[index] = field(a + b);
        poly[index + len] = field(a + q - b);
        __syncthreads();
    }
}

__global__ void mlkem_multiply(KernelArgs args) {
    const unsigned item = blockIdx.x, out = blockIdx.y;
    if (item >= *args.actual) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    const unsigned pair = threadIdx.x;
    const unsigned gamma = pair % 2 == 0 ? zetas[64 + pair / 2] : q - zetas[64 + pair / 2];
    unsigned x = 0, y = 0;
    for (unsigned row = 0; row < k; ++row) {
        const auto* a = out == k ? work.public_ntt[row] : work.matrix[row * k + out];
        const auto* b = work.noise[row];
        const unsigned a0 = a[2 * pair], a1 = a[2 * pair + 1];
        const unsigned b0 = b[2 * pair], b1 = b[2 * pair + 1];
        x += a0 * b0 + field(a1 * b1) * gamma;
        y += a0 * b1 + a1 * b0;
    }
    work.product[out][2 * pair] = field(x);
    work.product[out][2 * pair + 1] = field(y);
}

__global__ void mlkem_intt(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto* poly = static_cast<Work*>(args.workspace)[item].product[blockIdx.y];
    const unsigned pair = threadIdx.x;
    for (unsigned len = 2; len <= n / 2; len *= 2) {
        const unsigned groups = n / (2 * len), group = pair / len;
        const unsigned index = 2 * len * group + pair % len;
        const unsigned a = poly[index], b = poly[index + len];
        poly[index] = field(a + b);
        poly[index + len] = field((b + q - a) * zetas[2 * groups - 1 - group]);
        __syncthreads();
    }
    poly[2 * pair] = field(poly[2 * pair] * 3303u);
    poly[2 * pair + 1] = field(poly[2 * pair + 1] * 3303u);
}

template<unsigned bits>
__device__ unsigned compress(unsigned a) {
    return (((a << bits) + q / 2) / q) & ((1u << bits) - 1);
}

__global__ void mlkem_encode(KernelArgs args) {
    const unsigned item = blockIdx.x, out = blockIdx.y;
    if (item >= *args.actual) return;
    auto& work = static_cast<Work*>(args.workspace)[item];
    auto* ct = args.ct + item * mlkem768_ct_bytes;
    const auto* product = work.product[out];
    const auto* error = work.noise[k + out];
    if (out < k) {
        const unsigned index = threadIdx.x * 4;
        auto* packed = ct + 320 * out + 5 * threadIdx.x;
        Lane word = 0;
        for (unsigned i = 0; i < 4; ++i) {
            word |= static_cast<Lane>(compress<10>(field(product[index + i] + error[index + i]))) << (10 * i);
        }
        for (unsigned i = 0; i < 5; ++i) packed[i] = get_byte(&word, i);
    } else {
        const auto* coins = args.coins + item * mlkem768_secret_bytes;
        for (unsigned pair = threadIdx.x; pair < n / 2; pair += blockDim.x) {
            const unsigned index = 2 * pair;
            const unsigned bits = coins[index / 8] >> (index % 8);
            const unsigned a = field(product[index] + error[index] + (bits & 1u) * 1665u);
            const unsigned b = field(product[index + 1] + error[index + 1] + ((bits >> 1u) & 1u) * 1665u);
            ct[320 * k + pair] = compress<4>(a) | (compress<4>(b) << 4);
        }
    }
}

}  // namespace

std::size_t cuda_workspace_stride() { return sizeof(Work); }

void launch_cuda_baseline(KernelArgs args, unsigned grid, cudaStream_t stream,
                          const cudaEvent_t* phase_events, unsigned event_flags) {
    const auto record = [&](unsigned stage, const char* name) {
        require_cuda(cudaGetLastError(), name);
        if (phase_events != nullptr) {
            require_cuda(cudaEventRecordWithFlags(phase_events[stage], stream, event_flags), "record kernel stage");
        }
    };
    mlkem_hash<<<grid, 1, 0, stream>>>(args);
    record(0, "launch ML-KEM hash");
    mlkem_matrix_xof<<<grid, 32, 0, stream>>>(args);
    record(1, "launch ML-KEM matrix SHAKE");
    mlkem_matrix_sample<<<grid, 32, 0, stream>>>(args);
    record(2, "launch ML-KEM matrix sampling");
    mlkem_noise_xof<<<grid, 32, 0, stream>>>(args);
    record(3, "launch ML-KEM noise SHAKE");
    mlkem_noise_sample_decode<<<grid, 128, 0, stream>>>(args);
    record(4, "launch ML-KEM CBD and decoding");
    mlkem_ntt<<<dim3(grid, k), n / 2, 0, stream>>>(args);
    record(5, "launch ML-KEM NTT");
    mlkem_multiply<<<dim3(grid, cipher_polys), n / 2, 0, stream>>>(args);
    record(6, "launch ML-KEM NTT-domain multiplication");
    mlkem_intt<<<dim3(grid, cipher_polys), n / 2, 0, stream>>>(args);
    record(7, "launch ML-KEM inverse NTT");
    mlkem_encode<<<dim3(grid, cipher_polys), n / 4, 0, stream>>>(args);
    record(8, "launch ML-KEM compression and encoding");
}

}  // namespace hykem::gpu_detail
