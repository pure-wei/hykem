// Direct GPU-kernel conformance test for the ported X25519 implementations.
//
// This exercises launch_x25519() without the production batch engine, so the
// kernel port can be validated on a new architecture before any scheduler or
// benchmark integration is attempted. It covers the RFC 7748 test vectors,
// 338 random comparisons against OpenSSL, low-order point rejection, guard
// bytes around the output records and fresh replays.

#include "../src/gpu/x25519_cuda.hpp"

#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/rand.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using Bytes32 = std::array<unsigned char, 32>;

[[noreturn]] void fail(const char* what) { throw std::runtime_error(what); }

void require(bool ok, const char* what) {
    if (!ok) fail(what);
}

void require_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) fail(what);
}

bool openssl_public(const Bytes32& priv, Bytes32& pub) {
    EVP_PKEY* key = EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, nullptr, priv.data(), priv.size());
    if (key == nullptr) return false;
    std::size_t length = pub.size();
    const bool ok = EVP_PKEY_get_raw_public_key(key, pub.data(), &length) == 1 && length == pub.size();
    EVP_PKEY_free(key);
    return ok;
}

bool openssl_derive(const Bytes32& priv, const Bytes32& peer, Bytes32& secret) {
    EVP_PKEY* key = EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, nullptr, priv.data(), priv.size());
    EVP_PKEY* other = EVP_PKEY_new_raw_public_key(EVP_PKEY_X25519, nullptr, peer.data(), peer.size());
    if (key == nullptr || other == nullptr) {
        EVP_PKEY_free(key);
        EVP_PKEY_free(other);
        return false;
    }
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new(key, nullptr);
    std::size_t length = secret.size();
    const bool ok = ctx != nullptr && EVP_PKEY_derive_init(ctx) == 1 &&
                    EVP_PKEY_derive_set_peer(ctx, other) == 1 &&
                    EVP_PKEY_derive(ctx, secret.data(), &length) == 1 && length == secret.size();
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(key);
    EVP_PKEY_free(other);
    return ok;
}

struct Device {
    unsigned* actual = nullptr;
    unsigned char* scalar = nullptr;
    unsigned char* peer = nullptr;
    unsigned char* server_public = nullptr;
    unsigned char* secret = nullptr;
    unsigned char* ok = nullptr;

    explicit Device(unsigned count, std::size_t stride) {
        require_cuda(cudaMalloc(&actual, sizeof(unsigned)), "alloc actual");
        require_cuda(cudaMalloc(&scalar, count * stride), "alloc scalar");
        require_cuda(cudaMalloc(&peer, count * stride), "alloc peer");
        require_cuda(cudaMalloc(&server_public, count * stride), "alloc public");
        require_cuda(cudaMalloc(&secret, count * stride), "alloc secret");
        require_cuda(cudaMalloc(&ok, count * stride), "alloc ok");
    }
    ~Device() {
        cudaFree(actual);
        cudaFree(scalar);
        cudaFree(peer);
        cudaFree(server_public);
        cudaFree(secret);
        cudaFree(ok);
    }
};

hykem::gpu_detail::X25519Args args_for(Device& device, unsigned count, std::size_t stride) {
    // Scalars and peers are packed at 32 bytes; output records carry a guard.
    return hykem::gpu_detail::X25519Args{device.actual, device.scalar, device.peer, 32,
                                         device.server_public, device.secret, device.ok, stride};
}

constexpr std::size_t output_stride() { return 32 + 64; }  // record + guard for public and secret

void run_vectors(hykem::X25519Implementation implementation) {
    struct Vector { Bytes32 scalar, peer, shared; };
    const std::vector<Vector> vectors{
        {{{0xa5, 0x46, 0xe3, 0x6b, 0xf0, 0x52, 0x7c, 0x9d, 0x3b, 0x16, 0x15, 0x4b, 0x82, 0x46,
           0x5e, 0xdd, 0x62, 0x14, 0x4c, 0x0a, 0xc1, 0xfc, 0x5a, 0x18, 0x50, 0x6a, 0x22, 0x44,
           0xba, 0x44, 0x9a, 0xc4}},
         {{0xe6, 0xdb, 0x68, 0x67, 0x58, 0x30, 0x30, 0xdb, 0x35, 0x94, 0xc1, 0xa4, 0x24, 0xb1,
           0x5f, 0x7c, 0x72, 0x66, 0x24, 0xec, 0x26, 0xb3, 0x35, 0x3b, 0x10, 0xa9, 0x03, 0xa6,
           0xd0, 0xab, 0x1c, 0x4c}},
         {{0xc3, 0xda, 0x55, 0x37, 0x9d, 0xe9, 0xc6, 0x90, 0x8e, 0x94, 0xea, 0x4d, 0xf2, 0x8d,
           0x08, 0x4f, 0x32, 0xec, 0xcf, 0x03, 0x49, 0x1c, 0x71, 0xf7, 0x54, 0xb4, 0x07, 0x55,
           0x77, 0xa2, 0x85, 0x52}}},
    };
    constexpr std::size_t stride = output_stride();
    for (const auto& vector : vectors) {
        Device device(1, stride);
        Bytes32 scalar = vector.scalar, peer = vector.peer;
        require_cuda(cudaMemcpy(device.scalar, scalar.data(), 32, cudaMemcpyHostToDevice), "vector scalar");
        require_cuda(cudaMemcpy(device.peer, peer.data(), 32, cudaMemcpyHostToDevice), "vector peer");
        const unsigned one = 1;
        require_cuda(cudaMemcpy(device.actual, &one, sizeof(one), cudaMemcpyHostToDevice), "vector actual");
        hykem::gpu_detail::launch_x25519(args_for(device, 1, stride), 1, nullptr, implementation);
        require_cuda(cudaDeviceSynchronize(), "vector sync");
        std::array<unsigned char, stride> secret{};
        require_cuda(cudaMemcpy(secret.data(), device.secret, stride, cudaMemcpyDeviceToHost), "vector out");
        require(std::memcmp(secret.data(), vector.shared.data(), 32) == 0, "RFC 7748 shared secret");
    }
}

void run_differential(hykem::X25519Implementation implementation, unsigned count) {
    constexpr std::size_t stride = output_stride();
    Device device(count, stride);
    std::vector<unsigned char> scalars(count * 32), peers(count * 32);
    require(RAND_priv_bytes(scalars.data(), scalars.size() * sizeof(unsigned char)) == 1, "rand scalars");
    require(RAND_bytes(peers.data(), peers.size() * sizeof(unsigned char)) == 1, "rand peers");
    // Clamp like the kernel does so both sides agree on the scalar.
    for (unsigned i = 0; i < count; ++i) {
        scalars[i * 32] &= 0xf8;
        scalars[i * 32 + 31] &= 0x7f;
        scalars[i * 32 + 31] |= 0x40;
    }
    require_cuda(cudaMemcpy(device.scalar, scalars.data(), scalars.size(), cudaMemcpyHostToDevice), "dl scalar");
    require_cuda(cudaMemcpy(device.peer, peers.data(), peers.size(), cudaMemcpyHostToDevice), "dl peer");
    require_cuda(cudaMemcpy(device.actual, &count, sizeof(count), cudaMemcpyHostToDevice), "dl actual");
    hykem::gpu_detail::launch_x25519(args_for(device, count, stride), count, nullptr, implementation);
    require_cuda(cudaDeviceSynchronize(), "dl sync");
    std::vector<unsigned char> public_key(count * stride), secret(count * stride), ok(count * stride);
    require_cuda(cudaMemcpy(public_key.data(), device.server_public, public_key.size(), cudaMemcpyDeviceToHost), "dl pub");
    require_cuda(cudaMemcpy(secret.data(), device.secret, secret.size(), cudaMemcpyDeviceToHost), "dl sec");
    require_cuda(cudaMemcpy(ok.data(), device.ok, ok.size(), cudaMemcpyDeviceToHost), "dl ok");
    for (unsigned i = 0; i < count; ++i) {
        Bytes32 expected_public{}, expected_secret{};
        require(openssl_public(*reinterpret_cast<Bytes32*>(scalars.data() + i * 32), expected_public), "ossl pub");
        require(openssl_derive(*reinterpret_cast<Bytes32*>(scalars.data() + i * 32),
                               *reinterpret_cast<Bytes32*>(peers.data() + i * 32), expected_secret), "ossl derive");
        require(std::memcmp(public_key.data() + i * stride, expected_public.data(), 32) == 0,
                "public key differs from OpenSSL");
        require(std::memcmp(secret.data() + i * stride, expected_secret.data(), 32) == 0,
                "shared secret differs from OpenSSL");
        require(ok[i * stride] == 1, "valid peer rejected");
        for (std::size_t pad = 32; pad < stride; ++pad) {
            require(public_key[i * stride + pad] == 0 && secret[i * stride + pad] == 0, "guard byte written");
        }
    }
}

void run_low_order(hykem::X25519Implementation implementation) {
    constexpr std::size_t stride = output_stride();
    Device device(1, stride);
    Bytes32 scalar{}, peer{};
    require(RAND_priv_bytes(scalar.data(), scalar.size()) == 1, "low order scalar");
    require_cuda(cudaMemcpy(device.scalar, scalar.data(), 32, cudaMemcpyHostToDevice), "lo scalar");
    require_cuda(cudaMemcpy(device.peer, peer.data(), 32, cudaMemcpyHostToDevice), "lo peer");
    const unsigned one = 1;
    require_cuda(cudaMemcpy(device.actual, &one, sizeof(one), cudaMemcpyHostToDevice), "lo actual");
    hykem::gpu_detail::launch_x25519(args_for(device, 1, stride), 1, nullptr, implementation);
    require_cuda(cudaDeviceSynchronize(), "lo sync");
    std::array<unsigned char, 32> ok{};
    require_cuda(cudaMemcpy(ok.data(), device.ok, 32, cudaMemcpyDeviceToHost), "lo ok");
    require(ok[0] == 0, "low-order point was not rejected");
}

void verify(hykem::X25519Implementation implementation) {
    run_vectors(implementation);
    run_low_order(implementation);
    run_differential(implementation, 338);
    for (int replay = 0; replay < 100; ++replay) run_vectors(implementation);
    std::cout << hykem::x25519_implementation_name(implementation)
              << " passed RFC 7748 KAT, 338 OpenSSL comparisons, low-order rejection,"
                 " guard bytes and 100 fresh replays\n";
}

}  // namespace

int main() {
    try {
        for (auto implementation : {hykem::X25519Implementation::v1, hykem::X25519Implementation::int32,
                                    hykem::X25519Implementation::ladder2,
                                    hykem::default_x25519_implementation}) {
            verify(implementation);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "x25519 kernel test: " << error.what() << '\n';
        return 1;
    }
}
