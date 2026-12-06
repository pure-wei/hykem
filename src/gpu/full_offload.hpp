#pragma once

#include "gpu_internal.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace hykem {

namespace testing { struct FullOffloadBatchAccess; }

// One result record per request: ML-KEM ciphertext/secret plus the X25519
// server public key and shared secret produced by the same Graph replay.
struct FullBatchTotals {
    unsigned count = 0;
    std::vector<unsigned char> ciphertext;
    SecretBytes kem_secret;
    std::vector<unsigned char> server_public;
    SecretBytes ecdhe_secret;
    std::vector<unsigned char> ecdhe_ok;
};

// Group A full-offload batch engine, kept separate from GpuBackend so the
// production split path is untouched. Inputs are one record per request:
//   [ML-KEM-768 ek 1184][client X25519 public 32][padding 32][coins 32][scalar 32]
// The Graph runs the ML-KEM and X25519 branches on two streams joined by
// events, with one payload transfer in each direction and a separate count upload.
class FullOffloadBackend {
public:
    explicit FullOffloadBackend(const std::vector<unsigned>& buckets);
    ~FullOffloadBackend();
    FullOffloadBackend(const FullOffloadBackend&) = delete;
    FullOffloadBackend& operator=(const FullOffloadBackend&) = delete;

    std::uint64_t submit(const unsigned char* shares, std::size_t bytes, unsigned count);
    void wait(std::uint64_t token, FullBatchTotals& out);
    void drain();

private:
    friend struct testing::FullOffloadBatchAccess;
    std::uint64_t submit_impl(const unsigned char* shares, std::size_t bytes, unsigned count,
                              const unsigned char* test_coins, const unsigned char* test_scalars);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hykem
