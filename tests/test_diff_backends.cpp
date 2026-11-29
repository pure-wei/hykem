#include "hykem/hybrid_cpu.hpp"
#include "../src/cpu/mlkem_testing.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {

using namespace hykem;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Operation>
void must_reject(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid input unexpectedly accepted");
}

void check_bounds_and_roundtrip(Group group, Backend backend, Backend peer_backend) {
    auto client = generate_client(group, backend);
    StageTimes timing;
    const auto server = respond(group, peer_backend, client.share, &timing);
    require(server.shared_secret.size() == spec(group).shared_secret_bytes &&
                server.derived_key.size() == 48, "full hybrid output length mismatch");
    require(timing.x_ns > 0 && timing.kem_ns > 0 && timing.k_ns > 0, "missing hybrid stage timings");
    auto other_client = generate_client(group, backend);
    require(other_client.share != client.share, "client key material was reused");
    const auto another_server = respond(group, peer_backend, client.share);
    require(another_server.share != server.share, "server key material was reused");

    for (const auto role : {ShareRole::client, ShareRole::server}) {
        auto malformed = role == ShareRole::client ? client.share : server.share;
        malformed.pop_back();
        must_reject([&] { decode_share(group, role, malformed); });
        malformed.push_back(0);
        malformed.push_back(0);
        must_reject([&] { decode_share(group, role, malformed); });
    }

    auto split = decode_share(group, ShareRole::client, client.share);
    if (group == Group::x25519_mlkem768) {
        split.ecdhe.assign(split.ecdhe.size(), 0x00);
    } else {
        // Encoded as an uncompressed point but outside the curve.
        split.ecdhe.assign(split.ecdhe.size(), 0xFF);
        split.ecdhe[0] = 0x04;
    }
    const auto invalid_ec = encode_share(group, ShareRole::client, split.ecdhe, split.kem);
    must_reject([&] { respond(group, peer_backend, invalid_ec); });

    split = decode_share(group, ShareRole::client, client.share);
    split.kem[0] = 0xFF;
    split.kem[1] |= 0x0F;
    const auto invalid_kem = encode_share(group, ShareRole::client, split.ecdhe, split.kem);
    must_reject([&] { respond(group, peer_backend, invalid_kem); });

    auto malformed_server_share = server.share;
    malformed_server_share.pop_back();
    must_reject([&] { finish(group, backend, std::move(other_client), malformed_server_share); });
    const auto at_client = finish(group, backend, std::move(client), server.share);
    require(at_client.shared_secret == server.shared_secret, "hybrid shared secret mismatch");
    require(at_client.derived_key == server.derived_key, "hybrid HKDF result mismatch");
}

void check_differential(Group group, std::mt19937_64& random) {
    Bytes seed(64);
    Bytes coins(32);
    for (auto& byte : seed) {
        byte = static_cast<std::uint8_t>(random());
    }
    for (auto& byte : coins) {
        byte = static_cast<std::uint8_t>(random());
    }

    const auto openssl_key = testing::kem_keygen_derandomized(group, Backend::openssl, seed);
    const auto oqs_key = testing::kem_keygen_derandomized(group, Backend::liboqs, seed);
    require(openssl_key.public_key == oqs_key.public_key, "ML-KEM public key mismatch");
    require(testing::kem_export_private(openssl_key) == testing::kem_export_private(oqs_key),
            "ML-KEM private key mismatch");
    const auto openssl_enc = testing::kem_encaps_derandomized(group, Backend::openssl, oqs_key.public_key, coins);
    const auto oqs_enc = testing::kem_encaps_derandomized(group, Backend::liboqs, openssl_key.public_key, coins);
    require(openssl_enc.ciphertext == oqs_enc.ciphertext, "ML-KEM ciphertext mismatch");
    require(openssl_enc.shared_secret == oqs_enc.shared_secret, "ML-KEM encapsulation secret mismatch");
    require(kem_decaps(group, Backend::openssl, openssl_key, oqs_enc.ciphertext) == oqs_enc.shared_secret,
            "OpenSSL decapsulation mismatch");
    require(kem_decaps(group, Backend::liboqs, oqs_key, openssl_enc.ciphertext) == openssl_enc.shared_secret,
            "liboqs decapsulation mismatch");

    auto tampered = openssl_enc.ciphertext;
    tampered[random() % tampered.size()] ^= 0x01;
    const auto openssl_reject = kem_decaps(group, Backend::openssl, openssl_key, tampered);
    const auto oqs_reject = kem_decaps(group, Backend::liboqs, oqs_key, tampered);
    require(openssl_reject == oqs_reject && !(openssl_reject == openssl_enc.shared_secret),
            "ML-KEM implicit rejection mismatch");

    tampered.pop_back();
    must_reject([&] { kem_decaps(group, Backend::openssl, openssl_key, tampered); });
    must_reject([&] { kem_decaps(group, Backend::liboqs, oqs_key, tampered); });
    tampered.push_back(0);
    tampered.push_back(0);
    must_reject([&] { kem_decaps(group, Backend::openssl, openssl_key, tampered); });
    must_reject([&] { kem_decaps(group, Backend::liboqs, oqs_key, tampered); });
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const bool full = argc == 2 && std::string_view(argv[1]) == "--full";
        if (argc != 1 && !full) {
            throw std::invalid_argument("usage: test_diff_backends [--full]");
        }
        constexpr std::array groups{hykem::Group::x25519_mlkem768, hykem::Group::p256_mlkem768,
                                    hykem::Group::p384_mlkem1024};
        for (const auto group : groups) {
            check_bounds_and_roundtrip(group, Backend::openssl, Backend::liboqs);
            check_bounds_and_roundtrip(group, Backend::liboqs, Backend::openssl);
        }
        constexpr std::array variants{hykem::Group::x25519_mlkem768, hykem::Group::p384_mlkem1024};
        const std::size_t count = full ? 100'000 : 1'000;
        std::mt19937_64 random(0x48594B454DULL);
        for (std::size_t trial = 0; trial < count; ++trial) {
            check_differential(variants[trial % variants.size()], random);
        }
        std::cout << count << " OpenSSL/liboqs differential cases passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
