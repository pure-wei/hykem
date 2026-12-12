#pragma once

#include "hykem/spec.hpp"
#include "hykem/timer.hpp"

#include <openssl/evp.h>

#include <memory>

namespace hykem {

enum class Backend { openssl, liboqs };

using Pkey = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;

struct KemKey {
    Bytes public_key;
    Group group;
    Backend backend;
    Pkey openssl_key{nullptr, EVP_PKEY_free};
    SecretBytes oqs_private;
};

struct KemEncapsulation {
    Bytes ciphertext;
    SecretBytes shared_secret;
};

struct EcdheKey {
    Bytes public_key;
    Group group;
    Pkey private_key;
};

struct ClientState {
    Bytes share;
    EcdheKey ecdhe;
    KemKey kem;
};

struct ClientResult {
    SecretBytes shared_secret;
    SecretBytes derived_key;
};

struct ServerResult {
    Bytes share;
    SecretBytes shared_secret;
    SecretBytes derived_key;
};

void validate_kem_public_key(Group group, const unsigned char* key, std::size_t length);
void make_encapsulation_coins(unsigned char* output, std::size_t length);
SecretBytes derive_hybrid_key(const SecretBytes& shared);

KemKey kem_keygen(Group group, Backend backend);
KemEncapsulation kem_encaps(Group group, Backend backend, const Bytes& public_key);
SecretBytes kem_decaps(Group group, Backend backend, const KemKey& key, const Bytes& ciphertext);
EcdheKey ecdhe_keygen(Group group);
SecretBytes ecdhe_derive(Group group, const EcdheKey& local, const Bytes& peer_public_key);

ClientState generate_client(Group group, Backend backend);
// TLS owns its key schedule and consumes only the raw hybrid secret.
enum class HybridOutput { prototype_key, raw_secret };
ServerResult respond(Group group, Backend backend, const Bytes& client_share, StageTimes* timing = nullptr,
                     HybridOutput output = HybridOutput::prototype_key);
ClientResult finish(Group group, Backend backend, ClientState client, const Bytes& server_share);

}  // namespace hykem
