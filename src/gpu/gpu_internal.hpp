#pragma once

#include "hykem/gpu_backend.hpp"

#include <stdexcept>
#include <string>

namespace hykem::gpu_detail {

using Clock = std::chrono::steady_clock;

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
};

std::size_t cuda_workspace_stride();
void launch_cuda_baseline(KernelArgs args, unsigned grid, cudaStream_t stream,
                          const cudaEvent_t* phase_events, unsigned event_flags = cudaEventRecordDefault);
std::size_t cupqc_workspace_stride();
void launch_cupqc(KernelArgs args, unsigned grid, cudaStream_t stream);

}  // namespace hykem::gpu_detail
