#pragma once

namespace hykem::gpu_detail {

// Fixed-stride ML-KEM-768 keys already passed the caller's length check.
void validate_mlkem768_batch(const unsigned char* keys, unsigned count);

}  // namespace hykem::gpu_detail
