#pragma once

#include "gpu_internal.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace hykem {

// One result record per request: ML-KEM ciphertext/secret plus the X25519
// server public key and shared secret produced by the same Graph replay.
struct FullBatchTotals {
    unsigned count = 0;
    std::vector<unsigned char> ciphertext;
    std::vector<unsigned char> kem_secret;
    std::vector<unsigned char> server_public;
    std::vector<unsigned char> ecdhe_secret;
    std::vector<unsigned char> ecdhe_ok;
};

// Group A full-offload batch engine, kept separate from GpuBackend so the
// production split path is untouched. Inputs are one record per request:
//   [ML-KEM-768 ek 1184][client X25519 public 32][fresh coins 32][scalar 32]
// and the Graph runs the ML-KEM and X25519 branches on two streams joined
// by events, with one H2D and one D2H per batch.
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
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hykem
