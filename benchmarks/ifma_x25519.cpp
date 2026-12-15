#include "ifma_x25519.hpp"
#include <crypto_mb/x25519.h>
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <array>
#include <cstring>
#include <stdexcept>

namespace hykem::bench {
void check_ifma_cpu() {
    if (!__builtin_cpu_supports("avx512ifma") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq"))
        throw std::runtime_error("Intel crypto_mb K1 needs AVX-512 IFMA/BW/VL/DQ");
}

void ifma_x25519(const Bytes* const peers[], Bytes* const pubs[], SecretBytes* const secrets[], unsigned n) {
    if (n == 0 || n > 8) throw std::invalid_argument("bad MB8 width");
    const std::array<unsigned char, 32> base{9}, zero{};
    SecretBytes keys(8 * 32), shared(8 * 32);
    if (RAND_priv_bytes(keys.data(), 8 * 32) != 1) throw std::runtime_error("X25519 RNG");
    unsigned char public_keys[8][32];
    const unsigned char *priv[8], *peer[8];
    unsigned char *pub[8], *out[8];
    for (unsigned i = 0; i < 8; ++i) {
        if (i < n && peers[i]->size() != 32) throw std::invalid_argument("invalid X25519 peer");
        priv[i] = keys.data() + 32*i;
        peer[i] = i < n ? peers[i]->data() : base.data();
        pub[i] = public_keys[i];
        out[i] = shared.data() + 32*i;
    }
    auto status = mbx_x25519_public_key_mb8(pub, priv);
    status |= mbx_x25519_mb8(out, priv, peer);
    for (unsigned i = 0; i < n; ++i) status |= (CRYPTO_memcmp(out[i], zero.data(), 32) == 0);
    if (status) throw std::invalid_argument("MB8 failure or low-order X25519 peer");
    for (unsigned i = 0; i < n; ++i) {
        pubs[i]->assign(pub[i], pub[i]+32);
        *secrets[i] = SecretBytes(32);
        std::memcpy(secrets[i]->data(), out[i], 32);
    }
}
}
