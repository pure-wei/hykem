#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace hykem {

enum class Group;
enum class HostMemory { pageable, pinned };

struct GpuTransferTimes {
    double h2d_us;
    double launch_us;
    double d2h_us;
    double wall_us;
    double cleanse_us;
};

struct SlotBuffer {
    std::uint64_t request_id = 0;
    std::uint64_t generation = 0;
    cudaEvent_t done_event = nullptr;

private:
    friend class GpuBackend;
    void cleanse();
    std::chrono::steady_clock::time_point started;
    cudaStream_t stream = nullptr;
    cudaEvent_t transfer_start = nullptr;
    cudaEvent_t upload_complete = nullptr;
    cudaEvent_t launch_complete = nullptr;
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    std::size_t capacity = 0;
    std::size_t length = 0;
    bool busy = false;
};

struct GpuRequest {
    std::size_t slot;
    std::uint64_t request_id;
    std::uint64_t generation;
};

class GpuBackend {
public:
    GpuBackend(std::size_t bytes_per_slot, HostMemory memory);
    ~GpuBackend();
    GpuBackend(const GpuBackend&) = delete;
    GpuBackend& operator=(const GpuBackend&) = delete;

    // The submitting thread owns the backend. Both slots may be in flight.
    GpuRequest submit(std::uint64_t request_id, const void* input, std::size_t bytes);
    GpuTransferTimes wait(GpuRequest request, void* output, std::size_t output_bytes);
    GpuTransferTimes transfer(std::uint64_t request_id, const void* input, void* output,
                              std::size_t bytes);
    bool slot_is_clean(GpuRequest completed) const;
    std::size_t device_bytes() const;
    std::size_t pinned_bytes() const;
    static bool cupqc_available();

private:
    void release() noexcept;

    HostMemory memory_;
    std::array<SlotBuffer, 2> slots_{};
};

// Synchronous cuPQC KEM operation. The caller owns the returned 32-byte secret.
void gpu_encapsulate(Group group, const unsigned char* public_key, std::size_t public_key_bytes,
                     unsigned char* ciphertext, std::size_t ciphertext_bytes,
                     std::array<unsigned char, 32>& shared_secret);

}  // namespace hykem
