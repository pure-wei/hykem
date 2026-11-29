#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace hykem {

using Bytes = std::vector<std::uint8_t>;

enum class Group { x25519_mlkem768, p256_mlkem768, p384_mlkem1024 };
enum class ShareRole { client, server };

struct GroupSpec {
    std::string_view name;
    std::string_view ecdhe_name;
    std::string_view kem_name;
    std::size_t ecdhe_share_bytes;
    std::size_t kem_public_bytes;
    std::size_t kem_ciphertext_bytes;
    std::size_t ecdhe_secret_bytes;
    std::size_t client_share_bytes;
    std::size_t server_share_bytes;
    std::size_t shared_secret_bytes;
    bool kem_first;
};

class SecretBytes {
public:
    explicit SecretBytes(std::size_t bytes = 0);
    ~SecretBytes();
    SecretBytes(SecretBytes&& other) noexcept;
    SecretBytes& operator=(SecretBytes&& other) noexcept;
    SecretBytes(const SecretBytes&) = delete;
    SecretBytes& operator=(const SecretBytes&) = delete;

    std::uint8_t* data() noexcept { return bytes_.data(); }
    const std::uint8_t* data() const noexcept { return bytes_.data(); }
    std::size_t size() const noexcept { return bytes_.size(); }
    bool operator==(const SecretBytes& other) const noexcept;

private:
    void cleanse() noexcept;
    Bytes bytes_;
};

struct ShareParts {
    Bytes ecdhe;
    Bytes kem;
};

const GroupSpec& spec(Group group);
Group parse_group(std::string_view name);
Bytes encode_share(Group group, ShareRole role, const Bytes& ecdhe, const Bytes& kem);
ShareParts decode_share(Group group, ShareRole role, const Bytes& share);
SecretBytes combine_shared_secret(Group group, const SecretBytes& ecdhe, const SecretBytes& kem);

}  // namespace hykem
