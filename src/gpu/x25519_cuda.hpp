#pragma once

#include "gpu_internal.hpp"

namespace hykem::gpu_detail {

struct X25519Args {
    const unsigned* actual;
    const unsigned char* scalar;
    const unsigned char* peer;
    std::size_t input_stride;
    unsigned char* server_public;
    unsigned char* secret;
    unsigned char* ok;
    std::size_t output_stride;
};

// Two lanes per request, both invoking the same fixed ladder.
void launch_x25519(X25519Args args, unsigned grid, cudaStream_t stream);

}  // namespace hykem::gpu_detail
