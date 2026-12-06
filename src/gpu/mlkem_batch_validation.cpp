#include "mlkem_batch_validation.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <stdexcept>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HYKEM_AVX2_VALIDATION
#endif

namespace hykem::gpu_detail {
namespace {

#ifdef HYKEM_AVX2_VALIDATION
template<unsigned rank>
__attribute__((target("avx2")))
bool canonical_avx2(const unsigned char* keys, unsigned count, std::size_t stride) {
    constexpr std::size_t coefficient_bytes = rank * 384;
    const auto unpack = _mm256_setr_epi8(
        0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11,
        0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    const auto mask = _mm256_set1_epi16(0xfff);
    const auto max = _mm256_set1_epi16(3328);
    auto invalid = _mm256_setzero_si256();
    for (unsigned item = 0; item < count; ++item) {
        for (std::size_t offset = 0; offset < coefficient_bytes; offset += 24) {
            const auto* key = keys + item * stride + offset;
            // Each 16-byte load consumes 12 coefficient bytes. The final
            // load can safely read four extra bytes from the public rho.
            const auto block = _mm256_loadu2_m128i(reinterpret_cast<const __m128i*>(key + 12),
                                                   reinterpret_cast<const __m128i*>(key));
            const auto pairs = _mm256_shuffle_epi8(block, unpack);
            const auto coefficients = _mm256_and_si256(
                _mm256_blend_epi16(pairs, _mm256_srli_epi16(pairs, 4), 0xaa), mask);
            invalid = _mm256_or_si256(invalid, _mm256_cmpgt_epi16(coefficients, max));
        }
    }
    return _mm256_testz_si256(invalid, invalid) != 0;
}
#endif

}  // namespace

void validate_mlkem_batch(Group group, const unsigned char* keys, unsigned count, std::size_t stride) {
    const auto key_bytes = spec(group).kem_public_bytes;
    if (stride == 0) stride = key_bytes;
#ifdef HYKEM_AVX2_VALIDATION
    if (__builtin_cpu_supports("avx2")) {
        const bool canonical = group == Group::p384_mlkem1024
            ? canonical_avx2<4>(keys, count, stride) : canonical_avx2<3>(keys, count, stride);
        if (!canonical) throw std::invalid_argument("non-canonical ML-KEM encapsulation key");
        return;
    }
#endif
    for (unsigned item = 0; item < count; ++item) {
        validate_kem_public_key(group, keys + item * stride, key_bytes);
    }
}

}  // namespace hykem::gpu_detail
