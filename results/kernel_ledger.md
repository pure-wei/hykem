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

## 2026-12-02 · Group A V2

Base `2f836a8` plus V2 working tree. Final source SHA-256 `aad003fa6e3d1c2e57db4d20a9485c3f12aae79f61af977beafb2e65b3c66b64`. RTX 4070 Ti SUPER / sm_89, CUDA 12.6.20, driver 621.01, WSL2 and cores 0,2,4,6. Each row uses a separate seven-round A/B reversal with the entire frozen matrix. Columns show the geometric mean of the seven per-bucket median paired ratios. Lower durations are better. [V2 report](v2_sm89_report.md) · [gate log](v2_sm89_ctest.log)

| Ablation | Baseline → candidate | Graph p50 | Graph p99 | Kernel event | Decision |
|---|---|---:|---:|---:|---|
| [主机封包、单次双向拷贝、BlockingSync 与异步清理](v2_ablation/transport.csv) | `cuda_baseline` → `cuda_v2_transport` | -35.1% | -31.7% | -1.9% | 保留 |
| [16 系数一组的 AVX2 并行模数检查](v2_ablation/validation.csv) | `cuda_v2_transport` → `cuda_v2_validate` | +0.9% | -1.9% | +1.4% | 保留，整批校验成本下降 |
| [仅替换 SHA3-256 / SHA3-512 Hash](v2_ablation/warp_hash.csv) | `cuda_v2_validate` → `cuda_v2_hash` | -9.9% | -1.0% | -27.4% | 保留 |
| [warp SHAKE + 矩阵拒绝 / CBD / 解包融合](v2_ablation/sampling.csv) | `cuda_v2_hash` → `cuda_v2_sampling` | -16.5% | -4.8% | -79.9% | 保留 |
| [Shared Memory NTT / MatVec / INTT / Encode](v2_ablation/ntt.csv) | `cuda_v2_sampling` → `cuda_v2_ntt` | -0.2% | +0.2% | -0.8% | 保留，Graph p50 整体近持平 |
| [AoS → 紧凑 SoA](v2_ablation/compact_soa.csv) | `cuda_v2_ntt` → `cuda_v2_soa` | +1.0% | -0.1% | +1.1% | 保留，减少 48.7% 工作区 |
| [紧凑 SoA → AoSoA，8 请求一组](v2_ablation/layouts.csv) | `cuda_v2_soa` → `cuda_v2_aosoa` | +0.8% | -1.8% | -0.8% | AoSoA 仅用于复现实验，默认采用 SoA |
| [B=128 的 HKDF/编码从 worker 池切到协调线程](v2_ablation/finalize.csv) | `cuda_v2_soa` → `cuda_v2` | -0.6% | -1.8% | +1.1% | 保留 |

- Validation at B=128 dropped from 23.9 µs to 2.4 µs. Overall p50 was within ~1% across the matrix. AVX2 is retained to cut validation CPU cost while preserving scalar fallback and identical rejection rules.
- Inline finalization at B=128 changed paired Wall p50 by -4.7% and p99 by -0.3%. `cuda_v2` keeps the inline policy.
- SoA reduces per-item workspace from 19,040 B to 9,760 B relative to the staged AoS layout. AoSoA stays available as a comparison selector. For measured layout packing and p50/p95/p99, see the layout section of the report. NCU counters returned `ERR_NVGPUCTRPERM`; only static load-sector bounds and CUDA Event timings are available. [Profiler summary](v2_sm89_ncu.md)
- The fused stages are retained for the compute and memory reductions. Same-batch high-B wall is constrained by CPU ECDHE, so a large kernel speedup can yield a small change in p50. The same-GPU direct V1 pair and independent V2 four-path run are archived. [V1/V2 pair](v2_ablation/v1_v2.csv) · [V2 overlap](v2_sm89_overlap.csv)

## 2026-12-02 · Group A V3

Base `3f072e2` plus V3 working tree. Source and configuration SHA-256 `6cf1cdb693d94ef69edbee2041d92609bac1917e6c3e5d4dd5715b65594da834`. RTX 4070 Ti SUPER sm_89, WSL2, CUDA 12.6.20, affinity 0,2,4,6.

| 模块 / 对照 | 验证与指标 | 决策 |
|---|---|---|
| Coordinator + 3 parked workers | B=128 Graph Tx V2 1349.7 → 1163.5 µs。CPU/GPU 同口径 Tx service 分别 1062.8/1069.4 µs。 [闭合 CSV](v3_sm89_overlap.csv) | 保留 |
| 固定分工 → 动态工作块 | B=128 Graph 调度剩余由 165.4 降至 92.7 µs。 [固定分工消融](v3_ablation/overlap_caller_striped.csv) | 保留动态工作块 |
| Graph 内部 Event | 精确拆出 Graph 前后间隙，和 D2H/擦除隔离。固定 B128 同机再测与单独采样仍显示运行波动。 [内核阶段](v3_sm89_b128_overlap_events.csv) | 保留，硬件波动归因未完全闭合 |
| 双槽位与 SLA 调度 | 正确性门禁覆盖同 batch_id 异槽交错、过期 generation、尾批、CPU 回退、GPU 提交、排队与执行中超时，以及取消后清理。 [CTest](v3_sm89_ctest.log) | 保留 |
| 开放到达 | 648 轮实测，三个场景、三个 p99 SLA、八档速率和三次重复。CPU 用同一核预算，所有延迟按计划到达计入排队。 [开放到达 CSV](v3_sm89_open_loop.csv) | 保留 |
| OpenSSL Provider + ASYNC | 24 条真正 GPU-backed Group A TLS 连接通过双槽位、证书、exporter 和记录验证。放弃跨 OSSL_LIB_CTX 共享证书私钥对象，引入各库上下文独立加载并通过 20 轮重跑。 | 保留 Provider 路径 |

[V3 完整报告](v3_sm89_report.md)

## 2026-12-02 · Group A 全卸载实验

`exp/gpu-full-offload` 基于 `bb571ff`。源码与配置 SHA-256 `70b5ba9a849ce128583ceec06d74df6677642de2c983bbb3fc071f60c833928c`。RTX 4070 Ti SUPER / sm_89，驱动 621.01，CUDA 12.6.20，WSL2，固定 `0,2,4,6`。[报告](exp_full_gpu_sm89_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| GPU X25519 对 OpenSSL | RFC 7748 KAT、338 组随机差分、非规范和低阶公钥。sm_89 核函数 REG 130 / STACK 0 / LOCAL 0。 [CTest](exp_full_gpu_sm89_ctest.log) · [资源](exp_full_gpu_sm89_cuda_resources.log) | 保留为实验基线 |
| 双分支全卸载 Graph 对 CPU 与拆分 Graph | 差分、毒化、清理与 100 次新鲜重放通过。冻结矩阵七轮中，B=128 相对 CPU 的配对 p50/吞吐为 1.144×/1.128×，相对拆分为 1.138×/1.142×。p50 区间均跨 1×。 [闭合 CSV](exp_full_gpu_sm89_overlap.csv) | 保留独立分支，复测 B=128 |
| `sla_full_gpu` 对 CPU 与 `sla_hybrid` | 648 轮。全卸载策略有 38 轮实际卸载，只有 1 轮达标。三轮均达标的档位均回退 CPU。两策略用同轮闭合数据校准，非法公钥回退队列的 FIFO 回归门禁通过。 [开放 CSV](exp_full_gpu_sm89_open_loop.csv) | 保留选择器，主线沿用 V3 策略 |
| GPU 关键路径 | X25519 占两分支 Event 时长之和 92.1%–93.4%，ML-KEM 计时窗口基本被覆盖。NCU 返回 `ERR_NVGPUCTRPERM`。 [节点 Event](exp_full_gpu_sm89_b128_events.csv) · [NCU](exp_full_gpu_sm89_ncu.log) | 优先优化 X25519，暂缓 ML-KEM Mega-Kernel |

## 2026-12-04 · Group A 全卸载二期

`exp/gpu-full-offload` 基于 `6972ac5`，改动源码和测量配置 SHA-256 `e463ec62441b1489c709eabbc2f0d4cc83495038d7acff6c63d8eb0cdd0e618f`。RTX 4070 Ti SUPER / sm_89，CUDA 12.6.20，WSL2，固定 `0,2,4,6`。四个保留 X25519 版本通过 RFC 7748、OpenSSL/liboqs 差分、100 次新鲜重放、毒化、低阶拒绝和擦除。 [报告](exp_full_gpu_v2_sm89_report.md) · [CTest](exp_full_gpu_v2_sm89_ctest.log)

| 消融或对照 | 证据 | 决策 |
|---|---|---|
| 8×32 PTX 对 radix-51 | X25519 1.308×，墙钟 p50 1.225×。 [配对](exp_full_gpu_v2_ablation/01-int32.csv) | 保留 `x25519_v1` 和正向 `x25519_int32` 对照 |
| 2-lane 协作对单 lane | X25519 1.426×，墙钟 p50 1.310×。 [配对](exp_full_gpu_v2_ablation/02-ladder2.csv) | 保留 `x25519_ladder2` |
| 半 warp 批量求逆对独立求逆 | X25519 1.004×，p99 0.990×。 [配对](exp_full_gpu_v2_ablation/03-batch-inverse.csv) | 回退 |
| 四 lane、寄存器约束、末次规约 | 四 lane 分支 1.144×，70 regs / STACK=LOCAL=SHARED=0。末次规约分支再改善 1.036×。 [四 lane](exp_full_gpu_v2_ablation/04-ladder4.csv) · [资源约束](exp_full_gpu_v2_ablation/06-residency.csv) · [规约](exp_full_gpu_v2_ablation/07-fold.csv) | 默认 `x25519_ladder4_fast` |
| 26/25-bit limb、双进位链和单 warp block | 26/25-bit 分支 0.937×。双链 p50 仅 1.004× 且 B=64 p99 0.941×。单 warp block 分支 0.982×。 [limb](exp_full_gpu_v2_ablation/05-compact.csv) · [双链](exp_full_gpu_v2_ablation/08-dual-chain.csv) · [block](exp_full_gpu_v2_ablation/09-warp-block.csv) | 回退 |
| 闭合三方与独立 Event | B=64 起 p50/吞吐区间下界均超过两条对照，正式分支 Event 322.9–392.2 µs。X25519 占双分支 Event 时长之和的 83.3%–86.2%。 [闭合 CSV](exp_full_gpu_v2_sm89_overlap.csv) · [Event CSV](exp_full_gpu_v2_sm89_branch_events.csv) | 达到更早交叉点，Mega-Kernel 暂缓 |
| 开放到达 | 648 轮，0 组最高可持续档位实际使用 GPU。Burst / 1 ms 仅全卸载策略三轮达标，发压为 12k/s，该档全部回退 CPU。 [开放 CSV](exp_full_gpu_v2_sm89_open_loop.csv) | 保留独立实验，主线推进 V4 |
