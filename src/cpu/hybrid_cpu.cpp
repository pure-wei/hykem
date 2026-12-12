#include "hykem/hybrid_cpu.hpp"
#include "mlkem_testing.hpp"

#include <openssl/core_names.h>
#include <openssl/err.h>
#include <openssl/kdf.h>
#include <openssl/params.h>
#include <openssl/rand.h>
#include <climits>
#include <oqs/oqs.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace hykem {
namespace {

using KeyContext = std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)>;
using OqsKem = std::unique_ptr<OQS_KEM, decltype(&OQS_KEM_free)>;

void check(bool success, const char* context) {
    if (success) return;
    const auto code = ERR_peek_last_error();
    if (code == 0) throw std::runtime_error(context);
    std::array<char, 256> error{};
    ERR_error_string_n(code, error.data(), error.size());
    ERR_clear_error();
    throw std::runtime_error(std::string(context) + ": " + error.data());
}

KeyContext key_context(const char* name) {
    KeyContext context(EVP_PKEY_CTX_new_from_name(nullptr, name, nullptr), EVP_PKEY_CTX_free);
    check(context != nullptr, "initialize OpenSSL key context");
    return context;
}

KeyContext key_context(const Pkey& key) {
    KeyContext context(EVP_PKEY_CTX_new_from_pkey(nullptr, key.get(), nullptr), EVP_PKEY_CTX_free);
    check(context != nullptr, "initialize OpenSSL key operation context");
    return context;
}

OSSL_PARAM octets(const char* name, const Bytes& input) {
    return OSSL_PARAM_construct_octet_string(name, const_cast<std::uint8_t*>(input.data()), input.size());
}

Pkey generate(KeyContext& context) {
    EVP_PKEY* value = nullptr;
    const auto result = EVP_PKEY_generate(context.get(), &value);
    Pkey key(value, EVP_PKEY_free);
    check(result == 1 && key != nullptr, "generate OpenSSL key");
    return key;
}

Pkey from_data(const char* name, int selection, OSSL_PARAM* params) {
    auto context = key_context(name);
    check(EVP_PKEY_fromdata_init(context.get()) == 1, "initialize OpenSSL key import");
    EVP_PKEY* value = nullptr;
    const auto result = EVP_PKEY_fromdata(context.get(), &value, selection, params);
    Pkey key(value, EVP_PKEY_free);
    check(result == 1 && key != nullptr, "import OpenSSL key");
    return key;
}

Bytes encoded_public(const Pkey& key, const char* param, std::size_t length) {
    Bytes result(length);
    std::size_t actual = 0;
    check(EVP_PKEY_get_octet_string_param(key.get(), param, result.data(), result.size(), &actual) == 1 &&
              actual == length, "encode OpenSSL public key");
    return result;
}

OqsKem oqs(Group group) {
    OqsKem kem(OQS_KEM_new(spec(group).kem_name.data()), OQS_KEM_free);
    check(kem != nullptr, "initialize liboqs ML-KEM");
    return kem;
}

std::size_t private_length(Group group) {
    return group == Group::p384_mlkem1024 ? 3168 : 2400;
}

}  // namespace

// FIPS 203 encapsulation key modulus check. The final 32 bytes are rho.
void validate_kem_public_key(Group group, const unsigned char* key, std::size_t length) {
    if (key == nullptr || length != spec(group).kem_public_bytes) {
        throw std::invalid_argument("invalid ML-KEM encapsulation key length");
    }
    for (std::size_t index = 0; index < length - 32; index += 3) {
        const unsigned int first = key[index] | ((key[index + 1] & 0x0fu) << 8);
        const unsigned int second = (key[index + 1] >> 4) | (static_cast<unsigned int>(key[index + 2]) << 4);
        if (first >= 3329 || second >= 3329) throw std::invalid_argument("non-canonical ML-KEM encapsulation key");
    }
}

void make_encapsulation_coins(unsigned char* output, std::size_t length) {
    if (output == nullptr || length == 0 || length % 32 != 0 || length > INT_MAX) {
        throw std::invalid_argument("invalid encapsulation coins buffer");
    }
    check(RAND_priv_bytes(output, static_cast<int>(length)) == 1, "generate ML-KEM encapsulation coins");
}

namespace {

KemKey generate_kem(Group group, Backend backend, const Bytes* seed) {
    const auto& definition = spec(group);
    if (seed != nullptr && seed->size() != 64) throw std::invalid_argument("invalid ML-KEM keygen seed length");
    KemKey output{Bytes(definition.kem_public_bytes), group, backend, Pkey(nullptr, EVP_PKEY_free), SecretBytes()};
    if (backend == Backend::openssl) {
        auto context = key_context(definition.kem_name.data());
        check(EVP_PKEY_keygen_init(context.get()) == 1, "initialize ML-KEM key generation");
        if (seed != nullptr) {
            OSSL_PARAM params[]{octets(OSSL_PKEY_PARAM_ML_KEM_SEED, *seed), OSSL_PARAM_construct_end()};
            check(EVP_PKEY_CTX_set_params(context.get(), params) == 1, "set ML-KEM testing seed");
        }
        output.openssl_key = generate(context);
        output.public_key = encoded_public(output.openssl_key, OSSL_PKEY_PARAM_PUB_KEY, definition.kem_public_bytes);
    } else if (backend == Backend::liboqs) {
        const auto kem = oqs(group);
        output.oqs_private = SecretBytes(kem->length_secret_key);
        const auto status = seed == nullptr
            ? OQS_KEM_keypair(kem.get(), output.public_key.data(), output.oqs_private.data())
            : OQS_KEM_keypair_derand(kem.get(), output.public_key.data(), output.oqs_private.data(), seed->data());
        check(status == OQS_SUCCESS, "generate liboqs ML-KEM keypair");
    } else {
        throw std::invalid_argument("unknown ML-KEM backend");
    }
    return output;
}

KemEncapsulation encapsulate(Group group, Backend backend, const Bytes& public_key, const unsigned char* test_coins) {
    validate_kem_public_key(group, public_key.data(), public_key.size());
    SecretBytes fresh(test_coins == nullptr ? 32 : 0);
    if (test_coins == nullptr) make_encapsulation_coins(fresh.data(), fresh.size());
    const auto* coins = test_coins != nullptr ? test_coins : fresh.data();
    const auto& definition = spec(group);
    KemEncapsulation output{Bytes(definition.kem_ciphertext_bytes), SecretBytes(32)};
    if (backend == Backend::openssl) {
        OSSL_PARAM key_params[]{octets(OSSL_PKEY_PARAM_PUB_KEY, public_key), OSSL_PARAM_construct_end()};
        const auto pkey = from_data(definition.kem_name.data(), EVP_PKEY_PUBLIC_KEY, key_params);
        const auto context = key_context(pkey);
        OSSL_PARAM randomness[]{OSSL_PARAM_construct_octet_string(OSSL_KEM_PARAM_IKME,
                                                                  const_cast<unsigned char*>(coins), 32),
                                OSSL_PARAM_construct_end()};
        check(EVP_PKEY_encapsulate_init(context.get(), randomness) == 1, "initialize OpenSSL ML-KEM encapsulation");
        auto ciphertext_length = output.ciphertext.size();
        auto secret_length = output.shared_secret.size();
        check(EVP_PKEY_encapsulate(context.get(), output.ciphertext.data(), &ciphertext_length,
                                  output.shared_secret.data(), &secret_length) == 1 &&
                  ciphertext_length == output.ciphertext.size() && secret_length == output.shared_secret.size(),
              "encapsulate OpenSSL ML-KEM secret");
    } else if (backend == Backend::liboqs) {
        const auto kem = oqs(group);
        const auto status = OQS_KEM_encaps_derand(kem.get(), output.ciphertext.data(), output.shared_secret.data(),
                                                  public_key.data(), coins);
        check(status == OQS_SUCCESS, "encapsulate liboqs ML-KEM secret");
    } else {
        throw std::invalid_argument("unknown ML-KEM backend");
    }
    return output;
}

}  // namespace

SecretBytes derive_hybrid_key(const SecretBytes& shared) {
    using Kdf = std::unique_ptr<EVP_KDF, decltype(&EVP_KDF_free)>;
    using KdfContext = std::unique_ptr<EVP_KDF_CTX, decltype(&EVP_KDF_CTX_free)>;
    const Kdf kdf(EVP_KDF_fetch(nullptr, "HKDF", nullptr), EVP_KDF_free);
    check(kdf != nullptr, "fetch HKDF");
    const KdfContext context(EVP_KDF_CTX_new(kdf.get()), EVP_KDF_CTX_free);
    check(context != nullptr, "initialize HKDF context");
    char mode[] = "EXTRACT_ONLY";
    char digest[] = "SHA384";
    std::array<unsigned char, 48> salt{};
    OSSL_PARAM parameters[]{OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_MODE, mode, 0),
                            OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, digest, 0),
                            OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_SALT, salt.data(), salt.size()),
                            OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_KEY,
                                                              const_cast<std::uint8_t*>(shared.data()), shared.size()),
                            OSSL_PARAM_construct_end()};
    SecretBytes output(48);
    check(EVP_KDF_derive(context.get(), output.data(), output.size(), parameters) == 1, "derive hybrid HKDF secret");
    return output;
}

KemKey kem_keygen(Group group, Backend backend) { return generate_kem(group, backend, nullptr); }

KemEncapsulation kem_encaps(Group group, Backend backend, const Bytes& public_key) {
    return encapsulate(group, backend, public_key, nullptr);
}

SecretBytes kem_decaps(Group group, Backend backend, const KemKey& key, const Bytes& ciphertext) {
    if (key.group != group || key.backend != backend || ciphertext.size() != spec(group).kem_ciphertext_bytes) {
        throw std::invalid_argument("invalid ML-KEM key or ciphertext length");
    }
    SecretBytes output(32);
    if (backend == Backend::openssl) {
        if (!key.openssl_key) throw std::invalid_argument("empty OpenSSL ML-KEM key");
        const auto context = key_context(key.openssl_key);
        auto length = output.size();
        check(EVP_PKEY_decapsulate_init(context.get(), nullptr) == 1 &&
                  EVP_PKEY_decapsulate(context.get(), output.data(), &length, ciphertext.data(), ciphertext.size()) == 1 &&
                  length == output.size(), "decapsulate OpenSSL ML-KEM secret");
    } else if (backend == Backend::liboqs) {
        const auto kem = oqs(group);
        if (key.oqs_private.size() != kem->length_secret_key) throw std::invalid_argument("empty liboqs ML-KEM key");
        check(OQS_KEM_decaps(kem.get(), output.data(), ciphertext.data(), key.oqs_private.data()) == OQS_SUCCESS,
              "decapsulate liboqs ML-KEM secret");
    } else {
        throw std::invalid_argument("unknown ML-KEM backend");
    }
    return output;
}

EcdheKey ecdhe_keygen(Group group) {
    const auto& definition = spec(group);
    const bool x25519 = group == Group::x25519_mlkem768;
    auto context = key_context(x25519 ? "X25519" : "EC");
    check(EVP_PKEY_keygen_init(context.get()) == 1, "initialize ECDHE key generation");
    if (!x25519) {
        check(EVP_PKEY_CTX_set_group_name(context.get(), definition.ecdhe_name.data()) == 1, "select ECDHE curve");
    }
    auto pkey = generate(context);
    auto bytes = encoded_public(pkey, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY, definition.ecdhe_share_bytes);
    return {std::move(bytes), group, std::move(pkey)};
}

SecretBytes ecdhe_derive(Group group, const EcdheKey& key, const Bytes& peer_public) {
    const auto& definition = spec(group);
    const bool x25519 = group == Group::x25519_mlkem768;
    if (group != key.group || !key.private_key || peer_public.size() != definition.ecdhe_share_bytes ||
        (!x25519 && peer_public.front() != 0x04)) {
        throw std::invalid_argument("invalid ECDHE group or key share");
    }
    Pkey peer(nullptr, EVP_PKEY_free);
    if (x25519) {
        peer.reset(EVP_PKEY_new_raw_public_key_ex(nullptr, "X25519", nullptr, peer_public.data(), peer_public.size()));
        check(peer != nullptr, "import X25519 public key");
    } else {
        OSSL_PARAM params[]{OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME,
                                                           const_cast<char*>(definition.ecdhe_name.data()), 0),
                            octets(OSSL_PKEY_PARAM_PUB_KEY, peer_public), OSSL_PARAM_construct_end()};
        peer = from_data("EC", EVP_PKEY_PUBLIC_KEY, params);
    }
    const auto context = key_context(key.private_key);
    check(EVP_PKEY_derive_init(context.get()) == 1 && EVP_PKEY_derive_set_peer(context.get(), peer.get()) == 1,
          "validate ECDHE peer key");
    SecretBytes secret(definition.ecdhe_secret_bytes);
    auto size = secret.size();
    check(EVP_PKEY_derive(context.get(), secret.data(), &size) == 1 && size == secret.size(), "derive ECDHE shared secret");
    if (x25519) {
        constexpr std::array<std::uint8_t, 32> zero{};
        if (CRYPTO_memcmp(secret.data(), zero.data(), zero.size()) == 0) {
            throw std::invalid_argument("all-zero X25519 shared secret");
        }
    }
    return secret;
}

ClientState generate_client(Group group, Backend backend) {
    auto ecdhe = ecdhe_keygen(group);
    auto kem = kem_keygen(group, backend);
    return {encode_share(group, ShareRole::client, ecdhe.public_key, kem.public_key), std::move(ecdhe), std::move(kem)};
}

ServerResult respond(Group group, Backend backend, const Bytes& client_share, StageTimes* timing,
                     HybridOutput output) {
    const Timer request_timer;
    auto client = decode_share(group, ShareRole::client, client_share);
    const auto pre = request_timer.elapsed_ns();
    auto ecdhe = ecdhe_keygen(group);
    auto ec_secret = ecdhe_derive(group, ecdhe, client.ecdhe);
    const auto x = request_timer.elapsed_ns();
    auto kem = kem_encaps(group, backend, client.kem);
    const auto kem_end = request_timer.elapsed_ns();
    auto shared = combine_shared_secret(group, ec_secret, kem.shared_secret);
    auto derived = output == HybridOutput::prototype_key ? derive_hybrid_key(shared) : SecretBytes();
    const auto key = request_timer.elapsed_ns();
    auto share = encode_share(group, ShareRole::server, ecdhe.public_key, kem.ciphertext);
    const auto post = request_timer.elapsed_ns();
    if (timing != nullptr) *timing = {pre, x - pre, kem_end - x, key - kem_end, post - key};
    return {std::move(share), std::move(shared), std::move(derived)};
}

ClientResult finish(Group group, Backend backend, ClientState client, const Bytes& server_share) {
    const auto server = decode_share(group, ShareRole::server, server_share);
    auto ec_secret = ecdhe_derive(group, client.ecdhe, server.ecdhe);
    auto kem_secret = kem_decaps(group, backend, client.kem, server.kem);
    auto shared = combine_shared_secret(group, ec_secret, kem_secret);
    auto key = derive_hybrid_key(shared);
    return {std::move(shared), std::move(key)};
}

namespace testing {

KemKey kem_keygen_derandomized(Group group, Backend backend, const Bytes& seed) { return generate_kem(group, backend, &seed); }

KemEncapsulation kem_encaps_derandomized(Group group, Backend backend, const Bytes& public_key, const Bytes& coins) {
    return kem_encaps_derandomized(group, backend, public_key, coins.data(), coins.size());
}

KemEncapsulation kem_encaps_derandomized(Group group, Backend backend, const Bytes& public_key,
                                          const unsigned char* coins, std::size_t count) {
    if (coins == nullptr || count != 32) throw std::invalid_argument("invalid ML-KEM encapsulation seed length");
    return encapsulate(group, backend, public_key, coins);
}

SecretBytes kem_export_private(const KemKey& key) {
    SecretBytes result(private_length(key.group));
    if (key.backend == Backend::liboqs) {
        check(key.oqs_private.size() == result.size(), "inconsistent liboqs private key length");
        std::copy_n(key.oqs_private.data(), result.size(), result.data());
    } else {
        std::size_t actual = 0;
        check(EVP_PKEY_get_octet_string_param(key.openssl_key.get(), OSSL_PKEY_PARAM_PRIV_KEY,
                                             result.data(), result.size(), &actual) == 1 && actual == result.size(),
              "export OpenSSL ML-KEM test private key");
    }
    return result;
}

KemKey kem_import_private(Group group, Backend backend, const Bytes& raw) {
    const auto& definition = spec(group);
    if (raw.size() != private_length(group)) throw std::invalid_argument("invalid ML-KEM test private key length");
    const auto ek = raw.end() - 64 - definition.kem_public_bytes;
    KemKey key{Bytes(ek, raw.end() - 64), group, backend, Pkey(nullptr, EVP_PKEY_free), SecretBytes()};
    if (backend == Backend::openssl) {
        OSSL_PARAM params[]{octets(OSSL_PKEY_PARAM_PRIV_KEY, raw), OSSL_PARAM_construct_end()};
        key.openssl_key = from_data(definition.kem_name.data(), EVP_PKEY_KEYPAIR, params);
    } else {
        key.oqs_private = SecretBytes(raw.size());
        std::copy(raw.begin(), raw.end(), key.oqs_private.data());
    }
    return key;
}

}  // namespace testing
}  // namespace hykem
