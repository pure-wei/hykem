#pragma once

#include "hykem/gpu_backend.hpp"

#include <memory>

namespace hykem {

inline constexpr std::size_t x25519_bytes = 32;

struct X25519BatchOutput {
    explicit X25519BatchOutput(unsigned count)
        : public_keys(count * x25519_bytes), secrets(count * x25519_bytes) {}
    Bytes public_keys;
    SecretBytes secrets;
    bool accepted(std::size_t index) const;
};

enum class ReverseLayout { packed, spread };
inline constexpr unsigned reverse_min_gpu_batch = 48;
inline constexpr unsigned reverse_gpu_reserve_us = 2'000;

namespace testing { struct ReverseSplitAccess; }

// Group A's X25519-only Graph transport. Tokens and cleanup have the same
// lifetime as the production ML-KEM transport.
class ReverseSplitBackend {
public:
    explicit ReverseSplitBackend(const std::vector<unsigned>& buckets, ReverseLayout layout = ReverseLayout::packed);
    ~ReverseSplitBackend();

    GpuRequest submit(std::uint64_t id, const Bytes& peers);
    GpuTransferTimes wait(GpuRequest token, X25519BatchOutput& output);
    bool batch_ready(GpuRequest token) const;
    bool cleanup_ready(GpuRequest token) const;
    void notify_batch(GpuRequest token, cudaHostFn_t callback, void* context);
    void drain();

private:
    friend struct testing::ReverseSplitAccess;
    GpuRequest submit_impl(std::uint64_t id, const Bytes& peers, const unsigned char* test_scalars);
    bool slot_is_clean(GpuRequest token) const;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace hykem
