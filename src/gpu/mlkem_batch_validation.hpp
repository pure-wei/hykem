#pragma once

#include "hykem/spec.hpp"

namespace hykem::gpu_detail {

// Keys may be packed or the first field of fixed-stride records.
// The caller has checked the record lengths.
void validate_mlkem_batch(Group group, const unsigned char* keys, unsigned count,
                          std::size_t stride = 0);

}  // namespace hykem::gpu_detail
