# HyKEM Group A kernel ledger

## Iteration template

| Field | Record |
|---|---|
| Date, author and hypothesis | |
| Baseline / candidate commit or working-tree identifier | |
| GPU / SM architecture, driver, CUDA and cuPQC versions | |
| CPU affinity, compiler, OpenSSL/liboqs, active configuration | |
| Correctness gates and logs | |
| Seven paired rounds by batch, wall and CUDA stages | |
| p50 / p95 / p99, throughput and paired deltas | |
| NCU per-kernel signals and leading stalls, or Event fallback | |
| Decision (keep/revert), rationale and follow-up | |

## 2026-12-02 · Group A V1 baseline

| Field | Record |
|---|---|
| Revision | Base `ab29d90af075567fc28dac1afc6bac2212609c7e` plus V1 working tree. Source set SHA-256 `8e990e74c0c9de7fa8dbd34124d873f5033c90703bee65198d6b35309c414aa2`. |
| Hardware | RTX 4070 Ti SUPER / sm_89, driver 621.01, CUDA 12.6.20, WSL2, Ryzen 7 9700X with affinity 0,2,4,6. |
| Gates | CUDA CTest 7/7. Native GPU 676 byte-exact cases, 100 fresh and decapsulatable replays, output guards and slot cleanup. [CTest log](v1_sm89_ctest.log) |
| Compare | Seven reversed-order paired rounds across all seven sizes. Graph versus sync median p50 delta at B=16/64/128 is -25.6% / -26.0% / -28.4%. CPU had the lowest p50 at every tested size. [CSV](v1_sm89_overlap.csv) |
| Profile | NCU blocked by `ERR_NVGPUCTRPERM`. Graph events identified SHA3/SHAKE (57.1%–67.3%) and transfers/cleanup/graph boundary (22.4%–32.6%) as the top two categories. [Profile](v1_sm89_ncu.md) |
| Decision | Keep native baseline and both dispatch modes as V2 controls. Start with Keccak state layout and matrix XOF, then reduce transfer and cleanup overhead. [Full report](v1_sm89_report.md) |
