---
name: hykem-kernel-opt
description: Evaluate or optimize Group A X25519MLKEM768 GPU kernels, eager execution and CUDA Graph replay using HyKEM's frozen matrix, correctness gates and profiling ledger.
---

# HyKEM Group A kernel optimization

The frozen batch matrix is **1, 4, 8, 16, 32, 64, 128**. Keep the bucket list, affinity and sample counts in [bench_v1.conf](../../../configs/bench_v1.conf). Select the target with `-DCMAKE_CUDA_ARCHITECTURES=89` or `120`. Use a toolkit that supports the selected architecture and an SDK build that supports that target when enabling cuPQC.

## Preserve the workload

- Route GPU implementations through `GpuBackend::submit_batch` and `wait_batch`. Require the shared FIPS 203 length and modulus check on every encapsulation key before launching. Use the shared `RAND_priv_bytes` path to generate a fresh 32-byte message for every item in every timed call.
- Keep Graph bindings fixed per slot. Upload only the active public keys, their fresh coins and the public count before replay. Inactive grid entries return before reading item data. Download only the active outputs. Do the same encapsulation, X25519 and HKDF work in every treatment.
- Bind completion to both batch and generation IDs, and wipe pinned and device slot data and scratch after consumption. Secret-dependent branches and memory indices are prohibited. Public-`rho` rejection sampling follows FIPS 203 and may take variable time. Keep deterministic coins confined to differential tests. [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final)
- Include input preparation, validation, RNG, staging, compute, transfers, join, HKDF, encoding and cleansing in end-to-end wall time. Measure H2D, kernel and D2H with the same stream events for eager and Graph. Report one batch at a time under the fixed CPU budget.

## Run gates before timing

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Require 100% byte-for-byte ciphertext and shared-secret agreement with independent OpenSSL and liboqs references for both modes, all buckets and tails 3, 17 and 65. The GPU tests prefill outputs with `0xA5` and check untouched guards and padded entries. They also verify `slot_is_clean()`, stale-token rejection, the modulus check and 100 consecutive Graph replays on a fixed public key. Each fresh ciphertext must be unique and its secret must decapsulate correctly. Run the same gates for cuPQC when enabled. The hybrid test verifies the client/server result for every route.

## Measure and decide

```bash
cpus=$(awk '$1 == "cpu_affinity" {print $2}' configs/bench_v1.conf)
taskset -c "$cpus" build/bench_hybrid_overlap --output results/overlap.csv
python3 scripts/profile_ncu.py --bench build/bench_hybrid_overlap \
    --batch 16 --batch 64 --batch 128 --output results/ncu.md
```

- Benchmark `cpu_avx2_mt`, `gpu_sync`, `gpu_overlap_eager` and `gpu_overlap_graph` for seven paired rounds. The harness reverses treatment order in successive rounds. Use `--backend cuda_baseline --compare cupqc_async` to pair the two GPU implementations when both are available. Preserve the raw CSV for all shapes and check wall p50/p95/p99, throughput and phase timings by shape.
- Run NCU separately from formal timing. The summary records SM and DRAM throughput, L2 hit rate, registers per thread, achieved occupancy and the leading warp stalls. If counters are unavailable, keep the tool's error and use the separate CUDA Event stage samples. Event intervals include memory traffic and cannot identify individual stall reasons.
- Record exact revisions, environment, configuration, gate logs, paired metrics, profiler evidence and the keep or revert decision in the [kernel ledger](../../../results/kernel_ledger.md). Describe the next change in terms of the observed bottleneck and check regressions across the full matrix before keeping it. [BBuf/KDA-Pilot](https://github.com/BBuf/KDA-Pilot)
- Link follow-up evidence from the relevant V1–V8 reports and the paper summary for the measured architecture. Date the addendum and preserve the original tables. Identify the matched control, the raw CSV, and acceptance targets that the new evidence leaves open.
