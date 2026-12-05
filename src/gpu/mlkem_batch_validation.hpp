#pragma once

#include "hykem/spec.hpp"

namespace hykem::gpu_detail {

// Fixed-stride ML-KEM keys already passed the caller's length check.
void validate_mlkem_batch(Group group, const unsigned char* keys, unsigned count);

}  // namespace hykem::gpu_detail
