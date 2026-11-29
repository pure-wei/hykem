#include "hykem/spec.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace hykem {
namespace {

constexpr std::array<GroupSpec, 3> groups{{
    {"X25519MLKEM768", "X25519", "ML-KEM-768", 32, 1184, 1088, 32, 1216, 1120, 64, true},
    {"SecP256r1MLKEM768", "prime256v1", "ML-KEM-768", 65, 1184, 1088, 32, 1249, 1153, 64, false},
    {"SecP384r1MLKEM1024", "secp384r1", "ML-KEM-1024", 97, 1568, 1568, 48, 1665, 1665, 80, false},
}};

std::size_t kem_share_bytes(const GroupSpec& group, ShareRole role) {
    switch (role) {
        case ShareRole::client: return group.kem_public_bytes;
        case ShareRole::server: return group.kem_ciphertext_bytes;
    }
    throw std::invalid_argument("invalid RFC 10024 share role");
}

}  // namespace

SecretBytes::SecretBytes(std::size_t bytes) : bytes_(bytes) {}
SecretBytes::~SecretBytes() { cleanse(); }
SecretBytes::SecretBytes(SecretBytes&& other) noexcept : bytes_(std::move(other.bytes_)) {}

SecretBytes& SecretBytes::operator=(SecretBytes&& other) noexcept {
    if (this != &other) {
        cleanse();
        bytes_ = std::move(other.bytes_);
    }
    return *this;
}

bool SecretBytes::operator==(const SecretBytes& other) const noexcept {
    return size() == other.size() && (size() == 0 || CRYPTO_memcmp(data(), other.data(), size()) == 0);
}

void SecretBytes::cleanse() noexcept {
    if (!bytes_.empty()) OPENSSL_cleanse(bytes_.data(), bytes_.size());
}

const GroupSpec& spec(Group group) {
    const auto index = static_cast<std::size_t>(group);
    if (index >= groups.size()) throw std::invalid_argument("unknown RFC 10024 group");
    return groups[index];
}

Group parse_group(std::string_view name) {
    const auto match = std::find_if(groups.begin(), groups.end(), [name](const auto& group) {
        return group.name == name;
    });
    if (match == groups.end()) throw std::invalid_argument("unknown RFC 10024 group name");
    return static_cast<Group>(match - groups.begin());
}

Bytes encode_share(Group group, ShareRole role, const Bytes& ecdhe, const Bytes& kem) {
    const auto& definition = spec(group);
    if (ecdhe.size() != definition.ecdhe_share_bytes || kem.size() != kem_share_bytes(definition, role)) {
        throw std::invalid_argument("incorrect RFC 10024 component length");
    }
    const auto& first = definition.kem_first ? kem : ecdhe;
    const auto& second = definition.kem_first ? ecdhe : kem;
    Bytes encoded;
    encoded.reserve(first.size() + second.size());
    encoded.insert(encoded.end(), first.begin(), first.end());
    encoded.insert(encoded.end(), second.begin(), second.end());
    return encoded;
}

ShareParts decode_share(Group group, ShareRole role, const Bytes& share) {
    const auto& definition = spec(group);
    const auto kem_bytes = kem_share_bytes(definition, role);
    if (share.size() != definition.ecdhe_share_bytes + kem_bytes) {
        throw std::invalid_argument("incorrect RFC 10024 share length");
    }
    const auto begin = share.begin(), end = share.end();
    if (definition.kem_first) {
        const auto split = begin + kem_bytes;
        return {Bytes(split, end), Bytes(begin, split)};
    }
    const auto split = begin + definition.ecdhe_share_bytes;
    return {Bytes(begin, split), Bytes(split, end)};
}

SecretBytes combine_shared_secret(Group group, const SecretBytes& ecdhe, const SecretBytes& kem) {
    const auto& definition = spec(group);
    if (ecdhe.size() != definition.ecdhe_secret_bytes || kem.size() != 32) {
        throw std::invalid_argument("incorrect RFC 10024 shared-secret length");
    }
    const auto& first = definition.kem_first ? kem : ecdhe;
    const auto& second = definition.kem_first ? ecdhe : kem;
    SecretBytes combined(definition.shared_secret_bytes);
    std::copy_n(first.data(), first.size(), combined.data());
    std::copy_n(second.data(), second.size(), combined.data() + first.size());
    return combined;
}

}  // namespace hykem
