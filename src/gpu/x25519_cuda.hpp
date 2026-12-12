#pragma once

#include "gpu_internal.hpp"

namespace hykem {
enum class X25519Implementation { v1, int32, ladder2, ladder4_fast, ladder4_spread };
}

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

void launch_x25519_int32(X25519Args args, unsigned grid, cudaStream_t stream, X25519Implementation implementation);

}  // namespace hykem::gpu_detail
