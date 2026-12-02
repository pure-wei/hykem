#pragma once

#include "hykem/hybrid_cpu.hpp"

namespace hykem::testing {

KemKey kem_keygen_derandomized(Group group, Backend backend, const Bytes& seed);
KemEncapsulation kem_encaps_derandomized(Group group, Backend backend, const Bytes& public_key, const Bytes& coins);
KemEncapsulation kem_encaps_derandomized(Group group, Backend backend, const Bytes& public_key,
                                          const unsigned char* coins, std::size_t count);
SecretBytes kem_export_private(const KemKey& key);
KemKey kem_import_private(Group group, Backend backend, const Bytes& raw);

}  // namespace hykem::testing
