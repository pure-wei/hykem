#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hykem {

enum class Group;
enum class HostMemory { pageable, pinned };
enum class GpuImplementation { cuda_baseline, cupqc_async };
enum class GpuExecution { eager, graph };

inline constexpr std::size_t mlkem768_ek_bytes = 1184;
inline constexpr std::size_t mlkem768_ct_bytes = 1088;
inline constexpr std::size_t mlkem768_secret_bytes = 32;
inline constexpr std::array<const char*, 9> cuda_stage_names{
    "hash", "matrix_xof", "matrix_sample", "noise_xof", "noise_sample_decode",
    "ntt", "multiply", "intt", "encode"
};

namespace testing { struct GpuBatchAccess; }

struct GpuTransferTimes {
    double h2d_us;
    double launch_us;
    double d2h_us;
    double wall_us;
    double cleanse_us;
};

struct GpuBatchTimes : GpuTransferTimes {
    std::array<double, cuda_stage_names.size()> stages_us{};
};

struct SlotBuffer {
    std::uint64_t batch_id = 0;
    std::uint64_t generation_id = 0;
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
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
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
    GpuBackend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
               bool measure_kernel_stages = false);
    ~GpuBackend();
    GpuBackend(const GpuBackend&) = delete;
    GpuBackend& operator=(const GpuBackend&) = delete;

    // The submitting thread owns the backend. Both slots may be in flight.
    GpuRequest submit(std::uint64_t request_id, const void* input, std::size_t bytes);
    GpuTransferTimes wait(GpuRequest request, void* output, std::size_t output_bytes);
    GpuTransferTimes transfer(std::uint64_t request_id, const void* input, void* output,
                              std::size_t bytes);
    // Packed arrays contain one key, ciphertext or secret per request. The caller
    // retains output ownership. submit_batch synchronously validates and stages the
    // input and generates fresh 32-byte coins for every item before enqueueing work.
    GpuRequest submit_batch(std::uint64_t batch_id, const unsigned char* ek, std::size_t ek_bytes,
                            unsigned actual_batch, GpuExecution execution);
    GpuBatchTimes wait_batch(GpuRequest request, unsigned char* ct, std::size_t ct_bytes,
                             unsigned char* ss, std::size_t ss_bytes);

    bool slot_is_clean(GpuRequest completed) const;
    std::size_t device_bytes() const;
    std::size_t pinned_bytes() const;
    static bool cupqc_available();

private:
    friend struct testing::GpuBatchAccess;
    struct BatchState;
    GpuRequest submit_batch_impl(std::uint64_t batch_id, const unsigned char* ek, std::size_t ek_bytes,
                                 unsigned actual_batch, GpuExecution execution, const unsigned char* test_coins);
    SlotBuffer& acquire(std::uint64_t id);
    SlotBuffer& pending(GpuRequest request);
    void allocate_slots(std::size_t bytes_per_slot);
    void release_batches() noexcept;
    void release() noexcept;

    HostMemory memory_;
    std::array<SlotBuffer, 2> slots_{};
    BatchState* batch_ = nullptr;
};

// Synchronous cuPQC KEM operation. The caller owns the returned 32-byte secret.
void gpu_encapsulate(Group group, const unsigned char* public_key, std::size_t public_key_bytes,
                     unsigned char* ciphertext, std::size_t ciphertext_bytes,
                     std::array<unsigned char, 32>& shared_secret);

}  // namespace hykem
