#pragma once

#include "hykem/spec.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hykem {

enum class HostMemory { pageable, pinned };
enum class GpuImplementation {
    cuda_baseline, cupqc_async, cuda_v2_transport, cuda_v2_validate, cuda_v2_hash, cuda_v2_sampling,
    cuda_v2_ntt, cuda_v2_soa, cuda_v2_aosoa, cuda_v2, cuda_v2_legacy
};

inline constexpr const char* gpu_implementation_name(GpuImplementation implementation) {
    switch (implementation) {
        case GpuImplementation::cuda_baseline: return "cuda_baseline";
        case GpuImplementation::cupqc_async: return "cupqc_async";
        case GpuImplementation::cuda_v2_transport: return "cuda_v2_transport";
        case GpuImplementation::cuda_v2_validate: return "cuda_v2_validate";
        case GpuImplementation::cuda_v2_hash: return "cuda_v2_hash";
        case GpuImplementation::cuda_v2_sampling: return "cuda_v2_sampling";
        case GpuImplementation::cuda_v2_ntt: return "cuda_v2_ntt";
        case GpuImplementation::cuda_v2_soa: return "cuda_v2_soa";
        case GpuImplementation::cuda_v2_aosoa: return "cuda_v2_aosoa";
        case GpuImplementation::cuda_v2: return "cuda_v2";
        case GpuImplementation::cuda_v2_legacy: return "cuda_v2_legacy";
    }
    return "unknown";
}
inline constexpr bool uses_compact_transport(GpuImplementation implementation) {
    return implementation != GpuImplementation::cuda_baseline;
}
enum class GpuExecution { eager, graph };

// Full offload runs the ML-KEM and X25519 branches inside one CUDA Graph and
// keeps the CPU out of the handshake path. Split keeps the engine's existing
// ML-KEM-only batches with the CPU ECDHE.
enum class GpuOffloadMode { split_mlkem, full_hybrid };
enum class X25519Implementation { v1, int32, ladder2, ladder4_fast };
inline constexpr auto default_x25519_implementation = X25519Implementation::ladder4_fast;
inline constexpr std::size_t x25519_bytes = 32;
const char* x25519_implementation_name(X25519Implementation implementation);
X25519Implementation parse_x25519_implementation(std::string_view name);

inline constexpr std::size_t mlkem768_ek_bytes = 1184;
inline constexpr std::size_t mlkem768_ct_bytes = 1088;
inline constexpr std::size_t mlkem_secret_bytes = 32;
inline constexpr std::size_t mlkem768_secret_bytes = mlkem_secret_bytes;
inline constexpr std::array<const char*, 9> cuda_stage_names{
    "hash", "matrix_xof", "matrix_sample", "noise_xof", "noise_sample_decode",
    "ntt", "multiply", "intt", "encode"
};

inline constexpr std::array<const char*, 7> cuda_sampling_stage_names{
    "hash", "matrix_gen", "noise", "ntt", "multiply", "intt", "encode"
};
inline constexpr std::array<const char*, 4> cuda_v2_stage_names{
    "hash", "matrix_gen", "noise", "ntt_fused"
};

inline constexpr bool uses_warp_sampling(GpuImplementation impl) {
    return impl >= GpuImplementation::cuda_v2_hash && impl <= GpuImplementation::cuda_v2_legacy;
}

inline constexpr std::size_t gpu_stage_count(GpuImplementation impl) {
    if (impl == GpuImplementation::cuda_v2_sampling) return cuda_sampling_stage_names.size();
    return impl >= GpuImplementation::cuda_v2_ntt ? cuda_v2_stage_names.size() : cuda_stage_names.size();
}

inline constexpr const char* gpu_stage_name(GpuImplementation impl, std::size_t index) {
    if (impl == GpuImplementation::cuda_v2_sampling) return cuda_sampling_stage_names[index];
    return impl >= GpuImplementation::cuda_v2_ntt ? cuda_v2_stage_names[index] : cuda_stage_names[index];
}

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
    double validation_us = 0;
    double pack_us = 0;
    double reuse_wait_us = 0;
    double launch_outer_us = 0;
    double graph_front_us = 0;
    double graph_tail_us = 0;
};

struct SlotBuffer {
    std::uint64_t batch_id = 0;
    std::uint64_t generation_id = 0;
    cudaEvent_t done_event = nullptr;

private:
    friend class GpuBackend;
    void cleanse();
    void cleanse_host();
    void wait_clean();
    std::chrono::steady_clock::time_point started;
    cudaStream_t stream = nullptr;
    cudaEvent_t transfer_start = nullptr;
    cudaEvent_t upload_complete = nullptr;
    cudaEvent_t launch_complete = nullptr;
    cudaEvent_t clean_event = nullptr;
    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_end = nullptr;
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    std::size_t capacity = 0;
    std::size_t length = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    bool busy = false;
    bool clean_pending = false;
};

struct GpuRequest {
    std::size_t slot;
    std::uint64_t request_id;
    std::uint64_t generation;
};

class GpuBackend {
public:
    GpuBackend(std::size_t bytes_per_slot, HostMemory memory);
    // Eager-only backends allocate one slot and do not build CUDA Graphs.
    GpuBackend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
               bool measure_kernel_stages = false, Group group = Group::x25519_mlkem768,
               bool eager_only = false);
    ~GpuBackend();
    GpuBackend(const GpuBackend&) = delete;
    GpuBackend& operator=(const GpuBackend&) = delete;

    // Host calls sharing a backend must be serialized on the same CUDA
    // device. Both slots may be in flight.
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
    Group group() const;  // Batch backends only.

    // Charge outstanding asynchronous cleanup to round throughput or shutdown.
    void drain_cleanup();
    bool batch_ready(GpuRequest request) const;
    // The host function only signals readiness and must not invoke CUDA.
    // Its context must outlive drain_notifications().
    void notify_batch(GpuRequest request, cudaHostFn_t function, void* context);
    void drain_notifications();
    bool cleanup_ready(GpuRequest completed) const;
    // Diagnostic interval from D2H completion through asynchronous device wipe.
    double device_cleanup_us(GpuRequest completed) const;
    bool slot_is_clean(GpuRequest completed) const;
    std::size_t device_bytes() const;
    std::size_t pinned_bytes() const;
    // Global device scratch per admitted request, excluding slot input/output.
    std::size_t workspace_bytes_per_request() const noexcept;
    static bool cupqc_available();

private:
    friend struct testing::GpuBatchAccess;
    struct BatchState;
    GpuRequest submit_batch_impl(std::uint64_t batch_id, const unsigned char* ek, std::size_t ek_bytes,
                                 unsigned actual_batch, GpuExecution execution, const unsigned char* test_coins);
    SlotBuffer& acquire(std::uint64_t id);
    SlotBuffer& pending(GpuRequest request);
    const SlotBuffer& pending(GpuRequest request) const;
    const SlotBuffer& completed_slot(GpuRequest request) const;
    void allocate_slots(std::size_t bytes_per_slot, bool blocking_wait = false);
    void release_batches() noexcept;
    void release() noexcept;

    HostMemory memory_;
    std::array<SlotBuffer, 2> slots_{};
    std::size_t slot_count_ = slots_.size();
    BatchState* batch_ = nullptr;
};

// Synchronous cuPQC KEM operation. The caller owns the returned 32-byte secret.
void gpu_encapsulate(Group group, const unsigned char* public_key, std::size_t public_key_bytes,
                     unsigned char* ciphertext, std::size_t ciphertext_bytes,
                     std::array<unsigned char, 32>& shared_secret);

}  // namespace hykem
