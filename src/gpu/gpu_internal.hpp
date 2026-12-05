#pragma once

#include "hykem/gpu_backend.hpp"

#include <stdexcept>
#include <string>

namespace hykem::gpu_detail {

using Clock = std::chrono::steady_clock;
inline constexpr std::size_t mlkem1024_ek_bytes = 1568;
inline constexpr std::size_t mlkem1024_ct_bytes = 1568;

inline double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

inline void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline double event_us(cudaEvent_t from, cudaEvent_t to) {
    float milliseconds = 0;
    require_cuda(cudaEventElapsedTime(&milliseconds, from, to), "cudaEventElapsedTime");
    return milliseconds * 1000.0;
}

// All bindings point into the slot and remain stable throughout graph lifetime.
struct KernelArgs {
    const unsigned* actual;
    unsigned char* ek;
    unsigned char* coins;
    unsigned char* ct;
    unsigned char* ss;
    void* workspace;
    std::size_t key_stride = mlkem768_ek_bytes;
    std::size_t coin_stride = mlkem768_secret_bytes;
    std::size_t ct_stride = mlkem768_ct_bytes;
    std::size_t ss_stride = mlkem768_secret_bytes;
    unsigned capacity = 0;

    __device__ const unsigned char* key(unsigned item) const { return ek + item * key_stride; }
    __device__ const unsigned char* random(unsigned item) const { return coins + item * coin_stride; }
    __device__ unsigned char* ciphertext(unsigned item) const { return ct + item * ct_stride; }
    __device__ unsigned char* secret(unsigned item) const { return ss + item * ss_stride; }
};

std::size_t cuda_workspace_stride();
void launch_cuda_baseline(KernelArgs args, unsigned grid, cudaStream_t stream,
                          const cudaEvent_t* phase_events, unsigned event_flags = cudaEventRecordDefault);
void launch_cuda_after_hash(KernelArgs args, unsigned grid, cudaStream_t stream,
                             const cudaEvent_t* phase_events, unsigned event_flags);
void launch_cuda_ntt_pipeline(KernelArgs args, unsigned grid, cudaStream_t stream,
                              const cudaEvent_t* phase_events, unsigned event_flags);
std::size_t cuda_v2_workspace_bytes(GpuImplementation impl, Group group, unsigned capacity);
void launch_cuda_v2(GpuImplementation impl, Group group, KernelArgs args, unsigned grid, cudaStream_t stream,
                    const cudaEvent_t* phase_events, unsigned event_flags);
std::size_t cupqc_workspace_stride(Group group);
void launch_cupqc(Group group, KernelArgs args, unsigned grid, cudaStream_t stream);

}  // namespace hykem::gpu_detail
