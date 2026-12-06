#include "x25519_cuda.hpp"

#include <cstdint>
#include <cstring>

namespace hykem {

const char* x25519_implementation_name(X25519Implementation implementation) {
    switch (implementation) {
        case X25519Implementation::v1: return "x25519_v1";
        case X25519Implementation::int32: return "x25519_int32";
        case X25519Implementation::ladder2: return "x25519_ladder2";
        case X25519Implementation::ladder4_fast: return "x25519_ladder4_fast";
    }
    throw std::invalid_argument("unknown X25519 implementation");
}

X25519Implementation parse_x25519_implementation(std::string_view name) {
    for (auto implementation : {X25519Implementation::v1, X25519Implementation::int32,
                                X25519Implementation::ladder2, X25519Implementation::ladder4_fast}) {
        if (name == x25519_implementation_name(implementation)) return implementation;
    }
    throw std::invalid_argument("unknown X25519 implementation");
}

namespace gpu_detail {
namespace {

using U = std::uint64_t;
using Wide = unsigned __int128;
constexpr U mask51 = (U{1} << 51) - 1;
constexpr U a24 = 121665;

struct Field { U a0, a1, a2, a3, a4; };

// Radix 2^51 with 2^255 == 19 mod p. The largest accumulator
// (including loose sums/differences) fits within the 128-bit product.
__device__ __forceinline__ Field reduce(Wide a0, Wide a1, Wide a2, Wide a3, Wide a4) {
    a1 += a0 >> 51;
    a2 += a1 >> 51;
    a3 += a2 >> 51;
    a4 += a3 >> 51;
    Field r{(U(a0) & mask51) + 19 * U(a4 >> 51), U(a1) & mask51, U(a2) & mask51,
            U(a3) & mask51, U(a4) & mask51};
    // First fold may carry across the top limb once more. The next
    // sweep normalizes that carry without a data-dependent loop.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        r.a1 += r.a0 >> 51; r.a0 &= mask51;
        r.a2 += r.a1 >> 51; r.a1 &= mask51;
        r.a3 += r.a2 >> 51; r.a2 &= mask51;
        r.a4 += r.a3 >> 51; r.a3 &= mask51;
        r.a0 += 19 * (r.a4 >> 51); r.a4 &= mask51;
    }
    return r;
}

__device__ __forceinline__ Field add(Field x, Field y) {
    return {x.a0 + y.a0, x.a1 + y.a1, x.a2 + y.a2, x.a3 + y.a3, x.a4 + y.a4};
}

__device__ __forceinline__ Field sub(Field x, Field y) {
    // Add 2p before subtraction to keep every loose limb nonnegative.
    return {x.a0 + 2 * (mask51 - 18) - y.a0, x.a1 + 2 * mask51 - y.a1,
            x.a2 + 2 * mask51 - y.a2, x.a3 + 2 * mask51 - y.a3, x.a4 + 2 * mask51 - y.a4};
}

__device__ __forceinline__ Field mul(Field x, Field y) {
    const U y1 = 19*y.a1, y2 = 19*y.a2, y3 = 19*y.a3, y4 = 19*y.a4;
    return reduce(
        Wide(x.a0)*y.a0 + Wide(x.a1)*y4 + Wide(x.a2)*y3 + Wide(x.a3)*y2 + Wide(x.a4)*y1,
        Wide(x.a0)*y.a1 + Wide(x.a1)*y.a0 + Wide(x.a2)*y4 + Wide(x.a3)*y3 + Wide(x.a4)*y2,
        Wide(x.a0)*y.a2 + Wide(x.a1)*y.a1 + Wide(x.a2)*y.a0 + Wide(x.a3)*y4 + Wide(x.a4)*y3,
        Wide(x.a0)*y.a3 + Wide(x.a1)*y.a2 + Wide(x.a2)*y.a1 + Wide(x.a3)*y.a0 + Wide(x.a4)*y4,
        Wide(x.a0)*y.a4 + Wide(x.a1)*y.a3 + Wide(x.a2)*y.a2 + Wide(x.a3)*y.a1 + Wide(x.a4)*y.a0);
}

__device__ __forceinline__ Field square(Field x) {
    return reduce(
        Wide(x.a0)*x.a0 + Wide(38*x.a1)*x.a4 + Wide(38*x.a2)*x.a3,
        Wide(2*x.a0)*x.a1 + Wide(38*x.a2)*x.a4 + Wide(19*x.a3)*x.a3,
        Wide(2*x.a0)*x.a2 + Wide(x.a1)*x.a1 + Wide(38*x.a3)*x.a4,
        Wide(2*x.a0)*x.a3 + Wide(2*x.a1)*x.a2 + Wide(19*x.a4)*x.a4,
        Wide(2*x.a0)*x.a4 + Wide(2*x.a1)*x.a3 + Wide(x.a2)*x.a2);
}

__device__ __forceinline__ Field small_mul(Field x) {
    return reduce(Wide(x.a0)*a24, Wide(x.a1)*a24, Wide(x.a2)*a24, Wide(x.a3)*a24, Wide(x.a4)*a24);
}

__device__ __forceinline__ void swap_limb(U& a, U& b, U mask) {
    const U difference = (a ^ b) & mask;
    a ^= difference;
    b ^= difference;
}

__device__ __forceinline__ void cswap(Field& x, Field& y, U bit) {
    const U mask = U{0} - bit;
    swap_limb(x.a0,y.a0,mask); swap_limb(x.a1,y.a1,mask); swap_limb(x.a2,y.a2,mask);
    swap_limb(x.a3,y.a3,mask); swap_limb(x.a4,y.a4,mask);
}

__device__ __forceinline__ U load_word(const unsigned char* address) {
    U value;
    memcpy(&value, address, sizeof(value));
    return value;
}

__device__ __forceinline__ Field decode(const unsigned char* u) {
    const U w0 = load_word(u), w1 = load_word(u+8), w2 = load_word(u+16), w3 = load_word(u+24);
    // The final mask also discards bit 255. Non-canonical u is reduced by
    // field arithmetic just like its canonical representative.
    return {w0 & mask51, ((w0>>51)|(w1<<13)) & mask51, ((w1>>38)|(w2<<26)) & mask51,
            ((w2>>25)|(w3<<39)) & mask51, (w3>>12) & mask51};
}

__device__ __forceinline__ unsigned char encode(Field r, unsigned char* out) {
    // The carry of r+19 out of bit 254 is the branch-free test r >= p.
    U carry = (r.a0 + 19) >> 51;
    carry = (r.a1 + carry) >> 51;
    carry = (r.a2 + carry) >> 51;
    carry = (r.a3 + carry) >> 51;
    carry = (r.a4 + carry) >> 51;
    r.a0 += 19*carry;
    r.a1 += r.a0>>51; r.a0 &= mask51;
    r.a2 += r.a1>>51; r.a1 &= mask51;
    r.a3 += r.a2>>51; r.a2 &= mask51;
    r.a4 += r.a3>>51; r.a3 &= mask51; r.a4 &= mask51;
    const U w0 = r.a0 | (r.a1<<51), w1 = (r.a1>>13) | (r.a2<<38);
    const U w2 = (r.a2>>26) | (r.a3<<25), w3 = (r.a3>>39) | (r.a4<<12);
    memcpy(out,&w0,8); memcpy(out+8,&w1,8); memcpy(out+16,&w2,8); memcpy(out+24,&w3,8);
    const U nonzero = w0 | w1 | w2 | w3;
    return static_cast<unsigned char>((nonzero | (U{0}-nonzero)) >> 63);
}

template<unsigned N>
__device__ __forceinline__ Field repeated_square(Field x) {
    #pragma unroll 1
    for (unsigned i = 0; i < N; ++i) x = square(x);
    return x;
}

__device__ __forceinline__ Field invert(Field z) {
    // Fixed addition chain for z^(p-2), including z=0 for low-order points.
    const Field z2 = square(z);
    const Field z9 = mul(repeated_square<2>(z2),z);
    const Field z11 = mul(z9,z2);
    const Field p5 = mul(square(z11),z9);
    const Field p10 = mul(repeated_square<5>(p5),p5);
    const Field p20 = mul(repeated_square<10>(p10),p10);
    const Field p40 = mul(repeated_square<20>(p20),p20);
    const Field p50 = mul(repeated_square<10>(p40),p10);
    const Field p100 = mul(repeated_square<50>(p50),p50);
    const Field p200 = mul(repeated_square<100>(p100),p100);
    const Field p250 = mul(repeated_square<50>(p200),p50);
    return mul(repeated_square<5>(p250),z11);
}

__device__ __forceinline__ Field x25519(const unsigned char* scalar, Field u) {
    const U k0 = load_word(scalar) & ~U{7};
    const U k1 = load_word(scalar+8), k2 = load_word(scalar+16);
    const U k3 = (load_word(scalar+24) & ~(U{1}<<63)) | (U{1}<<62);
    Field x2{1,0,0,0,0}, z2{}, x3=u, z3{1,0,0,0,0};
    U swap = 0;
    // RFC 7748 Montgomery ladder. Only the public loop index selects a
    // scalar word. Each bit is used only in a mask-based field swap.
    #pragma unroll 1
    for (int i = 254; i >= 0; --i) {
        const U word = i < 64 ? k0 : i < 128 ? k1 : i < 192 ? k2 : k3;
        const U bit = (word >> (i & 63)) & 1;
        cswap(x2,x3,swap ^ bit);
        cswap(z2,z3,swap ^ bit);
        swap = bit;
        const Field a = add(x2,z2), b = sub(x2,z2);
        const Field aa = square(a), bb = square(b), e = sub(aa,bb);
        const Field da = mul(sub(x3,z3),a), cb = mul(add(x3,z3),b);
        x3 = square(add(da,cb));
        z3 = mul(u,square(sub(da,cb)));
        x2 = mul(aa,bb);
        z2 = mul(e,add(aa,small_mul(e)));
    }
    cswap(x2,x3,swap);
    cswap(z2,z3,swap);
    return mul(x2,invert(z2));
}

__global__ void x25519_v1(X25519Args args) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned item = thread / 2;
    if (item >= *args.actual) return;
    const bool derive = thread % 2 != 0;
    const auto input = item * args.input_stride, output = item * args.output_stride;
    const Field u = derive ? decode(args.peer + input) : Field{9,0,0,0,0};
    const Field result = x25519(args.scalar + input,u);
    const unsigned char ok = encode(result, (derive ? args.secret : args.server_public) + output);
    if (derive) args.ok[output] = ok;
}

}  // namespace

void launch_x25519(X25519Args args, unsigned grid, cudaStream_t stream, X25519Implementation implementation) {
    if (implementation != X25519Implementation::v1) {
        launch_x25519_int32(args, grid, stream, implementation);
        return;
    }
    constexpr unsigned block = 64;
    x25519_v1<<<(2*grid+block-1)/block,block,0,stream>>>(args);
    require_cuda(cudaGetLastError(),"launch X25519 keygen and derive");
}

}  // namespace gpu_detail
}  // namespace hykem
