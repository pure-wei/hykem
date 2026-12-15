#pragma once
#include "hykem/hybrid_cpu.hpp"

namespace hykem::bench {
// Exactly 1..8 real peers. Any unused lanes compute on independent ephemeral
// keys and a public base point. No real peer is skipped for a short batch.
void ifma_x25519(const Bytes* const peers[], Bytes* const pubs[], SecretBytes* const secrets[], unsigned n);
void check_ifma_cpu();
}
