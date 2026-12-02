#pragma once

#include "hykem/gpu_backend.hpp"

namespace hykem::testing {

struct GpuBatchAccess {
    static GpuRequest submit(GpuBackend& backend, std::uint64_t id, const unsigned char* ek,
                             std::size_t ek_bytes, unsigned actual, GpuExecution execution,
                             const unsigned char* coins) {
        return backend.submit_batch_impl(id, ek, ek_bytes, actual, execution, coins);
    }
};

}  // namespace hykem::testing
