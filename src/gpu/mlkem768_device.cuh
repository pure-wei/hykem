#pragma once

#include <cstdint>

namespace hykem::gpu_detail::mlkem768 {

constexpr unsigned q = 3329;
constexpr unsigned n = 256;

// The fused 768/1024 path shares field, NTT and SHAKE primitives.
template<unsigned Rank>
struct Parameters {
    static_assert(Rank == 3 || Rank == 4);
    static constexpr unsigned eta1 = 2, eta2 = 2;
    static constexpr unsigned du = Rank == 3 ? 10 : 11;
    static constexpr unsigned dv = Rank == 3 ? 4 : 5;
    static constexpr unsigned noise_polys = 2 * Rank + 1;
    static constexpr unsigned cipher_polys = Rank + 1;
    static constexpr unsigned polynomial_fields = Rank * Rank + Rank + noise_polys;
    static constexpr unsigned ek_bytes = Rank * n * 3 / 2 + 32;
    static constexpr unsigned ct_bytes = n * (Rank * du + dv) / 8;
};

constexpr unsigned k = 3;
constexpr unsigned noise_count = Parameters<k>::noise_polys;
constexpr unsigned cipher_polys = Parameters<k>::cipher_polys;
using Coefficient = std::uint16_t;
using Lane = std::uint64_t;
constexpr unsigned matrix_rate = 168;
constexpr unsigned matrix_bytes = 3 * matrix_rate;
constexpr unsigned noise_bytes = 128;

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

static __device__ __constant__ Coefficient zetas[128] = {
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

__device__ inline unsigned field(unsigned a) { return a % q; }

template<unsigned bits>
__device__ unsigned compress(unsigned a) {
    return (((a << bits) + q / 2) / q) & ((1u << bits) - 1);
}

}  // namespace hykem::gpu_detail::mlkem768
