#include "x25519_cuda.hpp"

#include <cstdint>
#include <cstring>

namespace hykem::gpu_detail {
namespace {

using Word = std::uint32_t;
using Wide = std::uint64_t;
constexpr int limbs = 8;
constexpr Word top_bit = Word{1} << 31;
constexpr Word a24 = 121665;

// Limbs represent residues modulo p, with 2^256 == 38 mod p.
// Every field primitive takes and returns eight full, little-endian words.
struct Field { Word w[limbs]; };
constexpr Field one{{1}};

__device__ __forceinline__ Word load_word(const unsigned char* address) {
    Word value;
    memcpy(&value, address, sizeof(value));
    return value;
}

__device__ __forceinline__ Field select(Word bit, Field yes, Field no) {
    const Word mask = Word{0} - bit;
    #pragma unroll
    for (int j = 0; j < limbs; ++j) no.w[j] ^= mask & (yes.w[j] ^ no.w[j]);
    return no;
}

__device__ __forceinline__ void cswap(Word bit, Field& a, Field& b) {
    const Word mask = Word{0} - bit;
    #pragma unroll
    for (int j = 0; j < limbs; ++j) {
        const Word t = mask & (a.w[j] ^ b.w[j]);
        a.w[j] ^= t;
        b.w[j] ^= t;
    }
}

__device__ __forceinline__ Field decode(const unsigned char* u) {
    Field result;
    #pragma unroll
    for (int j = 0; j < limbs; ++j) result.w[j] = load_word(u + sizeof(Word) * j);
    result.w[limbs - 1] &= ~top_bit;
    return result;
}

// Keep carry/borrow in PTX CC across all words. Temporaries keep
// outputs from aliasing inputs that the same assembly still needs.
#define HYKEM_FIELD_CHAIN(op, opc, w0, w1, w2, w3, w4, w5, w6, w7) \
    asm("{\n\t" \
        ".reg .u32 t0, t1, t2, t3, t4, t5, t6, t7;\n\t" \
        op  ".cc.u32 t0, %0, " w0 ";\n\t" \
        opc ".cc.u32 t1, %1, " w1 ";\n\t" \
        opc ".cc.u32 t2, %2, " w2 ";\n\t" \
        opc ".cc.u32 t3, %3, " w3 ";\n\t" \
        opc ".cc.u32 t4, %4, " w4 ";\n\t" \
        opc ".cc.u32 t5, %5, " w5 ";\n\t" \
        opc ".cc.u32 t6, %6, " w6 ";\n\t" \
        opc ".cc.u32 t7, %7, " w7 ";\n\t" \
        opc ".u32 %8, 0, 0;\n\t" \
        "mov.b32 %0, t0; mov.b32 %1, t1; mov.b32 %2, t2; mov.b32 %3, t3;\n\t" \
        "mov.b32 %4, t4; mov.b32 %5, t5; mov.b32 %6, t6; mov.b32 %7, t7;\n\t" \
        "}" : "+r"(a.w[0]), "+r"(a.w[1]), "+r"(a.w[2]), "+r"(a.w[3]), \
              "+r"(a.w[4]), "+r"(a.w[5]), "+r"(a.w[6]), "+r"(a.w[7]), "=r"(top) :

template<bool subtract>
__device__ __forceinline__ Word add_word(Field& a, Word word) {
    Word top;
    if constexpr (subtract) {
        HYKEM_FIELD_CHAIN("sub", "subc", "%9", "0", "0", "0", "0", "0", "0", "0") "r"(word));
        return Word{0} - top;
    } else {
        HYKEM_FIELD_CHAIN("add", "addc", "%9", "0", "0", "0", "0", "0", "0", "0") "r"(word));
        return top;
    }
}

template<bool subtract, bool fast = false>
__device__ __forceinline__ Field fold(Field a, Word top) {
    // A first-fold wrap leaves the low word within 38*a24 of zero
    // (addition) or UINT32_MAX (subtraction). The final ±38 stays in it.
    top = add_word<subtract>(a, 38 * top);
    if constexpr (fast) {
        if constexpr (subtract) a.w[0] -= 38 * top;
        else a.w[0] += 38 * top;
    } else {
        add_word<subtract>(a, 38 * top);
    }
    return a;
}

template<bool subtract = false, bool fast = false>
__device__ __forceinline__ Field combine(Field a, Field b) {
    Word top;
    if constexpr (subtract) {
        HYKEM_FIELD_CHAIN("sub", "subc", "%9", "%10", "%11", "%12", "%13", "%14", "%15", "%16")
            "r"(b.w[0]), "r"(b.w[1]), "r"(b.w[2]), "r"(b.w[3]),
            "r"(b.w[4]), "r"(b.w[5]), "r"(b.w[6]), "r"(b.w[7]));
        return fold<true, fast>(a, Word{0} - top);
    } else {
        HYKEM_FIELD_CHAIN("add", "addc", "%9", "%10", "%11", "%12", "%13", "%14", "%15", "%16")
            "r"(b.w[0]), "r"(b.w[1]), "r"(b.w[2]), "r"(b.w[3]),
            "r"(b.w[4]), "r"(b.w[5]), "r"(b.w[6]), "r"(b.w[7]));
        return fold<false, fast>(a, top);
    }
}
#undef HYKEM_FIELD_CHAIN

template<bool fast = false>
__device__ __forceinline__ Field add(Field a, Field b) { return combine<false, fast>(a, b); }

template<bool fast = false>
__device__ __forceinline__ Field sub(Field a, Field b) { return combine<true, fast>(a, b); }

struct Accumulator {
    Word low = 0, mid = 0, high = 0;

    __device__ __forceinline__ void product(Word a, Word b) {
        // At most eight full-width products plus the preceding carry
        // fit into this 96-bit column. The two carries stay in CC.CF.
        asm("{\n\t"
            ".reg .u32 p0, p1;\n\t"
            "mad.lo.cc.u32 p0, %3, %4, %0;\n\t"
            "madc.hi.cc.u32 p1, %3, %4, %1;\n\t"
            "addc.u32 %2, %2, 0;\n\t"
            "mov.b32 %0, p0;\n\t"
            "mov.b32 %1, p1;\n\t"
            "}" : "+r"(low), "+r"(mid), "+r"(high) : "r"(a), "r"(b));
    }

    __device__ __forceinline__ void double_and_add(Accumulator pairs) {
        const Wide l = Wide(pairs.low) * 2 + low;
        const Wide m = Wide(pairs.mid) * 2 + mid + (l >> 32);
        low = Word(l);
        mid = Word(m);
        high += 2 * pairs.high + Word(m >> 32);
    }

    __device__ __forceinline__ Word next() {
        const Word result = low;
        low = mid;
        mid = high;
        high = 0;
        return result;
    }
};

template<bool squared, bool fast = false>
__device__ __forceinline__ Field multiply(Field a, Field b) {
    Field out;
    Accumulator sum;
    Word carry = 0;
    #pragma unroll
    for (int column = 0; column < 2 * limbs; ++column) {
        Accumulator pairs;
        #pragma unroll
        for (int j = 0; j < limbs; ++j) {
            const int k = column - j;
            if (k < 0 || k >= limbs) continue;
            if constexpr (squared) {
                if (j < k) pairs.product(a.w[j], a.w[k]);
                if (j == k) sum.product(a.w[j], a.w[j]);
            } else {
                sum.product(a.w[j], b.w[k]);
            }
        }
        if constexpr (squared) {
            if (column > 0 && column < 2 * limbs - 2) sum.double_and_add(pairs);
        }
        const Word value = sum.next();
        if (column < limbs) {
            out.w[column] = value;
        } else {
            const int j = column - limbs;
            const Wide folded = Wide(value) * 38 + out.w[j] + carry;
            out.w[j] = Word(folded);
            carry = Word(folded >> 32);
        }
    }
    return fold<false, fast>(out, carry);
}

template<bool fast = false>
__device__ __forceinline__ Field mul(Field a, Field b) { return multiply<false, fast>(a, b); }
__device__ __forceinline__ Field square(Field a) { return multiply<true>(a, a); }

__device__ __forceinline__ Field small_mul(Field a) {
    Word carry = 0;
    #pragma unroll
    for (int j = 0; j < limbs; ++j) {
        const Wide t = Wide(a.w[j]) * a24 + carry;
        a.w[j] = Word(t);
        carry = Word(t >> 32);
    }
    return fold<false>(a, carry);
}

__device__ __forceinline__ Field canonical(Field a) {
    const Word bit = a.w[limbs - 1] >> 31;
    a.w[limbs - 1] &= ~top_bit;
    add_word<false>(a, 19 * bit);
    Field minus_p = a;
    add_word<false>(minus_p, 19);
    const Word at_least_p = minus_p.w[limbs - 1] >> 31;
    minus_p.w[limbs - 1] &= ~top_bit;
    return select(at_least_p, minus_p, a);
}

__device__ __forceinline__ unsigned char encode(Field a, unsigned char* out) {
    a = canonical(a);
    Word nonzero = 0;
    #pragma unroll
    for (int j = 0; j < limbs; ++j) {
        nonzero |= a.w[j];
        memcpy(out + sizeof(Word) * j, &a.w[j], sizeof(Word));
    }
    return static_cast<unsigned char>((nonzero | (Word{0} - nonzero)) >> 31);
}

template<unsigned N>
__device__ __forceinline__ Field repeated_square(Field x) {
    #pragma unroll 1
    for (unsigned j = 0; j < N; ++j) x = square(x);
    return x;
}

__device__ __forceinline__ Field invert(Field z) {
    const Field z2 = square(z);
    const Field z9 = mul(repeated_square<2>(z2), z);
    const Field z11 = mul(z9, z2);
    const Field p5 = mul(square(z11), z9);
    const Field p10 = mul(repeated_square<5>(p5), p5);
    const Field p20 = mul(repeated_square<10>(p10), p10);
    const Field p40 = mul(repeated_square<20>(p20), p20);
    const Field p50 = mul(repeated_square<10>(p40), p10);
    const Field p100 = mul(repeated_square<50>(p50), p50);
    const Field p200 = mul(repeated_square<100>(p100), p100);
    const Field p250 = mul(repeated_square<50>(p200), p50);
    return mul(repeated_square<5>(p250), z11);
}

struct Projective { Field x, z; };

__device__ __forceinline__ Word scalar_word(const unsigned char* scalar, int offset) {
    Word word = load_word(scalar + sizeof(Word) * offset);
    if (offset == limbs - 1) word = (word & ~top_bit) | (top_bit >> 1);
    if (offset == 0) word &= ~Word{7};
    return word;
}

__device__ __forceinline__ Projective ladder(const unsigned char* scalar, Field u) {
    Projective n{one, {}}, m{u, one};
    Word swap = 0;
    #pragma unroll 1
    for (int limb = limbs - 1; limb >= 0; --limb) {
        const Word word = scalar_word(scalar, limb);
        #pragma unroll 1
        for (int pos = limb == limbs - 1 ? 30 : 31; pos >= 0; --pos) {
            const Word bit = (word >> pos) & 1;
            cswap(swap ^ bit, n.x, m.x);
            cswap(swap ^ bit, n.z, m.z);
            swap = bit;
            const Field a = add(n.x, n.z), b = sub(n.x, n.z);
            const Field aa = square(a), bb = square(b), e = sub(aa, bb);
            const Field da = mul(sub(m.x, m.z), a), cb = mul(add(m.x, m.z), b);
            m.x = square(add(da, cb));
            m.z = mul(u, square(sub(da, cb)));
            n.x = mul(aa, bb);
            n.z = mul(e, add(aa, small_mul(e)));
        }
    }
    cswap(swap, n.x, m.x);
    cswap(swap, n.z, m.z);
    return n;
}

// Adjacent lanes co-compute a ladder. Replicate its projective point
// state and exchange only the results of independent field operations.
__device__ __forceinline__ Field partner(Field a, unsigned mask) {
    #pragma unroll
    for (int j = 0; j < limbs; ++j) a.w[j] = __shfl_xor_sync(mask, a.w[j], 1);
    return a;
}

__device__ __forceinline__ Projective ladder2(const unsigned char* scalar, Field u, Word upper, unsigned mask) {
    Projective n{one, {}}, m{u, one};
    Word swap = 0;
    #pragma unroll 1
    for (int limb = limbs - 1; limb >= 0; --limb) {
        const Word word = scalar_word(scalar, limb);
        #pragma unroll 1
        for (int pos = limb == limbs - 1 ? 30 : 31; pos >= 0; --pos) {
            const Word bit = (word >> pos) & 1;
            cswap(swap ^ bit, n.x, m.x);
            cswap(swap ^ bit, n.z, m.z);
            swap = bit;
            const Field a = add(n.x, n.z), b = sub(n.x, n.z);
            const Field even = select(upper, b, a);
            const Field sq = square(even);
            const Field peer_sq = partner(sq, mask);
            const Field aa = select(upper, peer_sq, sq);
            const Field bb = select(upper, sq, peer_sq);
            const Field cd = select(upper, add(m.x, m.z), sub(m.x, m.z));
            const Field cross = mul(even, cd);
            const Field peer_cross = partner(cross, mask);
            const Field da = select(upper, peer_cross, cross);
            const Field cb = select(upper, cross, peer_cross);
            const Field cross_sq = square(select(upper, sub(da, cb), add(da, cb)));
            const Field peer_cross_sq = partner(cross_sq, mask);
            m.x = select(upper, peer_cross_sq, cross_sq);
            const Field xx_or_z3 = mul(select(upper, u, aa), select(upper, cross_sq, bb));
            const Field peer_xx_or_z3 = partner(xx_or_z3, mask);
            n.x = select(upper, peer_xx_or_z3, xx_or_z3);
            m.z = select(upper, xx_or_z3, peer_xx_or_z3);
            const Field e = sub(aa, bb);
            n.z = mul(e, add(aa, small_mul(e)));
        }
    }
    cswap(swap, n.x, m.x);
    cswap(swap, n.z, m.z);
    return n;
}

constexpr unsigned block = 64;

__global__ __launch_bounds__(block, 8) void x25519_int32(X25519Args args) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned item = thread / 2;
    if (item >= *args.actual) return;
    const bool derive = thread % 2 != 0;
    const auto input = item * args.input_stride, output = item * args.output_stride;
    const auto u = derive ? decode(args.peer + input) : Field{{9}};
    const auto point = ladder(args.scalar + input, u);
    const auto result = mul(point.x, invert(point.z));
    const auto ok = encode(result, (derive ? args.secret : args.server_public) + output);
    if (derive) args.ok[output] = ok;
}


__device__ __forceinline__ Field broadcast(Field a, unsigned source, unsigned mask) {
    #pragma unroll
    for (int j = 0; j < limbs; ++j) a.w[j] = __shfl_sync(mask, a.w[j], source);
    return a;
}

__global__ __launch_bounds__(block, 8) void x25519_ladder2(X25519Args args) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned item = thread / 4;
    const unsigned count = *args.actual;
    const bool active = item < count;
    const auto mask = __ballot_sync(0xffffffffu, active);
    if (!active) return;
    const Word upper = thread & 1;
    const bool derive = (thread & 2) != 0;
    const auto input = item * args.input_stride, output = item * args.output_stride;
    const auto u = derive ? decode(args.peer + input) : Field{{9}};
    const auto point = ladder2(args.scalar + input, u, upper, mask);
    if (upper) return;
    const auto result = mul(point.x, invert(point.z));
    const auto ok = encode(result, (derive ? args.secret : args.server_public) + output);
    if (derive) args.ok[output] = ok;
}

// Four lanes evaluate AA/BB/DA/CB in one multiply, then the two
// cross squares, AA*BB and a24*E in another. Use the same multiply
// instruction schedule in each lane of both phases.
__device__ __forceinline__ Projective ladder4(const unsigned char* scalar, Field u, unsigned mask) {
    const unsigned lane = threadIdx.x & 3u;
    const unsigned first = threadIdx.x & 28u;
    const Word odd = lane & 1u, cross = lane >> 1;
    Projective n{one, {}}, m{u, one};
    Word swap = 0;
    #pragma unroll 1
    for (int limb = limbs - 1; limb >= 0; --limb) {
        const Word word = scalar_word(scalar, limb);
        #pragma unroll 1
        for (int pos = limb == limbs - 1 ? 30 : 31; pos >= 0; --pos) {
            const Word bit = (word >> pos) & 1;
            cswap(swap ^ bit, n.x, m.x);
            cswap(swap ^ bit, n.z, m.z);
            swap = bit;
            const Field ab = select(odd, sub<true>(n.x, n.z), add<true>(n.x, n.z));
            const Field cd = select(odd, add<true>(m.x, m.z), sub<true>(m.x, m.z));
            const Field product = mul<true>(ab, select(cross, cd, ab));
            const Field aa = broadcast(product, first, mask);
            const Field bb = broadcast(product, first + 1, mask);
            const Field da = broadcast(product, first + 2, mask);
            const Field cb = broadcast(product, first + 3, mask);
            const Field e = sub<true>(aa, bb);
            const Field dc = select(odd, sub<true>(da, cb), add<true>(da, cb));
            const Field a = select(cross, select(odd, e, aa), dc);
            const Field b = select(cross, select(odd, Field{{a24}}, bb), dc);
            const Field next = mul<true>(a, b);
            m.x = broadcast(next, first, mask);
            const Field dz = broadcast(next, first + 1, mask);
            n.x = broadcast(next, first + 2, mask);
            const Field t = broadcast(next, first + 3, mask);
            const Field denom = mul<true>(select(odd, u, e), select(odd, dz, add<true>(aa, t)));
            n.z = broadcast(denom, first, mask);
            m.z = broadcast(denom, first + 1, mask);
        }
    }
    cswap(swap, n.x, m.x);
    cswap(swap, n.z, m.z);
    return n;
}

template<bool spread>
__global__ __launch_bounds__((spread ? 32 : block), 14) void x25519_ladder4_fast(X25519Args args) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    // Spread one request across each block to use more SMs at small grids.
    // The participating lanes and the assignment of the two ladders are public.
    const unsigned item = spread ? blockIdx.x : thread / 8;
    const bool active = item < *args.actual && (!spread || threadIdx.x < 8);
    const auto mask = __ballot_sync(0xffffffffu, active);
    if (!active) return;
    const bool derive = (thread & 4) != 0;
    const auto input = item * args.input_stride, output = item * args.output_stride;
    const auto u = derive ? decode(args.peer + input) : Field{{9}};
    const auto point = ladder4(args.scalar + input, u, mask);
    if (thread & 3u) return;
    const auto result = mul<true>(point.x, invert(point.z));
    const auto ok = encode(result, (derive ? args.secret : args.server_public) + output);
    if (derive) args.ok[output] = ok;
}

}  // namespace

void launch_x25519_int32(X25519Args args, unsigned grid, cudaStream_t stream, X25519Implementation implementation) {
    switch (implementation) {
        case X25519Implementation::int32:
            x25519_int32<<<(2 * grid + block - 1) / block, block, 0, stream>>>(args);
            break;
        case X25519Implementation::ladder2:
            x25519_ladder2<<<(4 * grid + block - 1) / block, block, 0, stream>>>(args);
            break;
        case X25519Implementation::ladder4_fast:
            x25519_ladder4_fast<false><<<(8 * grid + block - 1) / block, block, 0, stream>>>(args);
            break;
        case X25519Implementation::ladder4_spread:
            x25519_ladder4_fast<true><<<grid, 32, 0, stream>>>(args);
            break;
        default:
            throw std::invalid_argument("unavailable X25519 implementation");
    }
    require_cuda(cudaGetLastError(), "launch 32-bit X25519");
}

}  // namespace hykem::gpu_detail
