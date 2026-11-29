#include "hykem/hybrid_cpu.hpp"
#include "../src/cpu/mlkem_testing.hpp"
#include "mlkem_acvp_vectors.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace hykem;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::uint8_t hex_digit(char digit) {
    if (digit >= '0' && digit <= '9') {
        return digit - '0';
    }
    if (digit >= 'a' && digit <= 'f') {
        return digit - 'a' + 10;
    }
    if (digit >= 'A' && digit <= 'F') {
        return digit - 'A' + 10;
    }
    throw std::invalid_argument("invalid hexadecimal digit");
}

Bytes unhex(std::string_view hex) {
    require(hex.size() % 2 == 0, "odd hexadecimal length");
    Bytes result(hex.size() / 2);
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = (hex_digit(hex[2 * i]) << 4) | hex_digit(hex[2 * i + 1]);
    }
    return result;
}

Bytes sha256(const std::uint8_t* data, std::size_t length) {
    Bytes result(32);
    std::size_t actual = 0;
    require(EVP_Q_digest(nullptr, "SHA256", nullptr, data, length, result.data(), &actual) == 1 &&
                actual == result.size(), "SHA-256 failed");
    return result;
}

bool equals_hex(const SecretBytes& secret, std::string_view expected_hex) {
    const auto expected = unhex(expected_hex);
    return expected.size() == secret.size() &&
           std::equal(expected.begin(), expected.end(), secret.data());
}

void check_spec() {
    constexpr std::array groups{Group::x25519_mlkem768, Group::p256_mlkem768,
                                Group::p384_mlkem1024};
    constexpr std::array names{"X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024"};
    constexpr std::array<std::size_t, 3> client_lengths{1216, 1249, 1665};
    constexpr std::array<std::size_t, 3> server_lengths{1120, 1153, 1665};
    constexpr std::array<std::size_t, 3> secret_lengths{64, 64, 80};
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto group = groups[i];
        const auto& descriptor = spec(group);
        require(descriptor.name == names[i] && parse_group(names[i]) == group, "group name mismatch");
        require(descriptor.client_share_bytes == client_lengths[i], "client share size mismatch");
        require(descriptor.server_share_bytes == server_lengths[i], "server share size mismatch");
        require(descriptor.shared_secret_bytes == secret_lengths[i], "combined secret size mismatch");
        require(descriptor.kem_first == (i == 0), "component order mismatch");

        const Bytes ec_share(descriptor.ecdhe_share_bytes, 0x04);
        const Bytes ek(descriptor.kem_public_bytes, 0x22);
        const Bytes ct(descriptor.kem_ciphertext_bytes, 0x33);
        for (const auto role : {ShareRole::client, ShareRole::server}) {
            const auto& kem = role == ShareRole::client ? ek : ct;
            auto serialized = encode_share(group, role, ec_share, kem);
            const auto ec_offset = i == 0 ? kem.size() : 0;
            const auto kem_offset = i == 0 ? 0 : ec_share.size();
            require(serialized.size() == (role == ShareRole::client ? client_lengths[i] : server_lengths[i]),
                    "encoded share size mismatch");
            require(std::equal(ec_share.begin(), ec_share.end(), serialized.begin() + ec_offset),
                    "ECDHE share offset mismatch");
            require(std::equal(kem.begin(), kem.end(), serialized.begin() + kem_offset),
                    "KEM share offset mismatch");
            const auto decoded = decode_share(group, role, serialized);
            require(decoded.ecdhe == ec_share && decoded.kem == kem, "share split mismatch");
        }

        SecretBytes ec(descriptor.ecdhe_secret_bytes);
        SecretBytes kem(32);
        std::fill_n(ec.data(), ec.size(), 0xA5);
        std::fill_n(kem.data(), kem.size(), 0x5A);
        const auto combined = combine_shared_secret(group, ec, kem);
        const std::size_t ec_offset = i == 0 ? 32 : 0;
        const std::size_t kem_offset = i == 0 ? 0 : ec.size();
        require(combined.size() == secret_lengths[i] &&
                    std::equal(ec.data(), ec.data() + ec.size(), combined.data() + ec_offset) &&
                    std::equal(kem.data(), kem.data() + kem.size(), combined.data() + kem_offset),
                "combined secret ordering mismatch");
    }
}

void check_kat(Backend backend) {
    for (const auto& test : acvp::vectors) {
        const auto seed = unhex(test.keygen_seed);
        const auto key = testing::kem_keygen_derandomized(test.group, backend, seed);
        const auto private_key = testing::kem_export_private(key);
        require(sha256(key.public_key.data(), key.public_key.size()) == unhex(test.keygen_ek_sha256),
                "ACVP generated encapsulation key mismatch");
        require(sha256(private_key.data(), private_key.size()) == unhex(test.keygen_dk_sha256),
                "ACVP generated decapsulation key mismatch");

        const auto output = testing::kem_encaps_derandomized(test.group, backend,
                                                               unhex(test.encaps_ek), unhex(test.encaps_m));
        require(sha256(output.ciphertext.data(), output.ciphertext.size()) == unhex(test.encaps_c_sha256),
                "ACVP ciphertext mismatch");
        require(equals_hex(output.shared_secret, test.encaps_k), "ACVP encapsulation secret mismatch");

        const auto imported = testing::kem_import_private(test.group, backend, unhex(test.decaps_dk));
        const auto secret = kem_decaps(test.group, backend, imported, unhex(test.decaps_c));
        require(equals_hex(secret, test.decaps_k), "ACVP decapsulation secret mismatch");
    }
}

} // namespace

int main() {
    try {
        check_spec();
        check_kat(Backend::openssl);
        check_kat(Backend::liboqs);
        std::cout << "RFC 10024 wire formats and NIST ACVP ML-KEM-768/1024 known answers passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
