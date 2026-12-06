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

## 2026-12-05 · HyKEM V4 三组迁移

基线 `bb571ff`。源码与配置 SHA-256 `60fa6205088bdb3b93b4c5ef9054bbe6259b1c63760fa8d6c102e2a27877eb27`。RTX 4070 Ti SUPER / sm_89，驱动 621.01，WSL2，CUDA 12.6.20，四核 `0,2,4,6`。[完整报告](v4_sm89_report.md)

| 对照 | 证据 | 结论 |
|---|---|---|
| V3 A → V4 A/B/C 参数集及 Graph | 11/11 CTest。B/C 各 676 个字节级差分，冻结桶及 3/17/65 尾批、ML-KEM 模数拒收、清理和各 100 次新鲜重放均通过。rank 3/4 的寄存器为 38/36/35/40，栈与本地内存均为 0。C 的 NTT Shared 4,608 B，A/B 为 3,584 B。 [门禁](v4_sm89_ctest.log) · [cuobjdump](v4_sm89_cuda_resources.log) | 保留 rank 4 SoA 和 rank 3 原路径 |
| 冻结闭合批量 | B 首次在 128 同时超过 CPU p50 / 吞吐，1.034× / 1.044×。A 在 B=128 持平附近，C 的 Tx 27.21 ms 支配关键路径。 [闭合](v4_sm89_groups_overlap.csv) · [V3 同机控制](v4_sm89_group_a_v3_control.csv) | 保留拆分执行 |
| 复用 A 表 → 组内校准 | 同阈值与同到达轨迹。B 在 Burst / 5 ms 从 26.05k 升至 36.50k/s，在 Load-Shift / 2 ms 从 10.45k 升至 18.25k/s。C 的三轮达标档位均回退 CPU。 [开放到达](v4_sm89_groups_open_loop.csv) | 保留按组校准与 CPU 回退 |
| 原生 TLS → 实际异步 GPU TLS | 三组各 24 条并发回归通过。正式基准吞吐 A 9801 → 3198、B 9927 → 3160、C 1882 → 833 handshakes/s。每握手 CPU 核时下降约 5%、4%、11%。 [完整 TLS](v4_sm89_tls_handshake.csv) | 保留实验路径，当前吞吐基线采用原生 TLS |
| 迁移与 Profiling | `run_arch_suite.py` 在 sm_89 执行完整闭环，锁定 GPU UUID、真实目标架构和四核。NCU 权限受限，保留各组分段 CUDA Event。 [环境](v4_sm89_env.json) · [C 组 Event](v4_sm89_group_c_ncu_events.csv) | sm_120 待具备目标工具链与硬件时复验 |

## 2026-12-05 · HyKEM V5 主机侧调度

基线 `35459d3`，源码和配置 SHA-256 `76b8ce8fa9899a04317de06355621c76ef74d01ca57f4db5319cbb9ee9cb4032`。RTX 4070 Ti SUPER / sm_89，WSL2，CUDA 12.6.20，固定 `0,2,4,6`。使用 V4 代价表和到达网格做同口径复测。[完整报告](v5_sm89_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| 单 CPU flight → 允许独立工作块并行派发 | 专用回归在 V4 首轮报 `CPU fallback serialized independent jobs`，V5 通过。B Steady / 1 ms CPU 最高发压从 36.50k 升到 62.55k/s。仅做派发及预测改动时，Burst 和 Load-Shift 的混合路径在 1 ms 仍退回低档。[CPU 消融](v5_ablation/group_b_cpu_dispatch.csv) | 保留 CPU 快路径 |
| 依赖旧忙批延迟 → 考虑 CPU 服务波与明确 GPU 余量 | 配置余量 1,000 µs。A/B 六个 1 ms 场景中，SLA 最高达标发压均到达 CPU 档。同发压中位 p99 最大增幅 1.7%。B Burst / 2 ms 重新校准在 V5 仍将 26.05k 提到 36.50k/s。[开放到达](v5_sm89_open_loop.csv) | 保留公开状态驱动的余量 |
| TLS 单循环盲扫 → 4 个 BIO worker、就绪队列和协作执行 | A/B/C 固定批 64 并发吞吐 3,198/3,160/833 → 9,160/8,550/1,928 握手/s。每次挂起对应一次就绪恢复，CUDA 部分继续用原槽位与清理事件。TLS 工作池和计算工作池共用四核。[完整 TLS](v5_sm89_tls_handshake.csv) | 保留四核就绪驱动 |
| 提交与 GPU 规划分锁，固定批 100/250 µs | A/64 消融中独立提交锁保留更短的提交临界区。固定批 250 µs 在该场景比 100 µs 高 7.2% 吞吐、低 14.3% p99。[TLS 消融](v5_ablation/tls_host.csv) | 保留独立提交锁与 250 µs 上限 |
| 密码与迁移门禁 | 完整 11/11，调度器和 TLS 20 次通过。V4/V5 sm_89 SASS 完全一致，未变更 CUDA 算法。NCU 权限受限时已回退 CUDA Event，5090 尚待实机验证。[完整日志](v5_sm89_ctest.log) · [压力日志](v5_sm89_stress_ctest.log) | 保留原 GPU 内核与密码校验，实现 V5 架构复现 |

## 2026-12-06 · HyKEM V6 侧信道与复现

基线 `11e83a9`，RTX 4070 Ti SUPER / `sm_89`，CUDA 12.6.20。主矩阵固定四核 `0,2,4,6`，附 Group B `0,2` 两核消融。期望队列增长门槛和实际请求 SLA 沿用冻结的 V5 实验标准。[V6 报告](v6_sm89_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| V5 过窗退出 → GPU 空闲时接纳一个就绪满批 | V5 在回归中拒绝已满足剩余 SLA 的就绪批。不限量候选在 B Steady / 5 ms、62.55k/s 仅 1/3 达标。保留 GPU 空闲和满批限制。 [不限量消融](v6_ablation/b_unbounded_late_gpu.csv) | 仅在 P-256 启用有限接纳 |
| P-256 GPU 规划上限 2 / 2.5 ms | 聚焦消融两档均 3/3，2 ms 上限的 p99 更低。最终全网格 B 组 Steady / 5 ms、62.55k/s 为 **3/3**，中位 p99 **1255.5 µs**。 [2 ms 上限](v6_ablation/b_cap_2000.csv) · [2.5 ms 上限](v6_ablation/b_cap_2500.csv) · [最终全网格](v6_sm89_open_loop.csv) | 保留 P-256 的 2 ms 上限 |
| dudect 与 CUDA 静态检查 | 每面板 200,000 样本，12 面板最大绝对 t 为 2.263，正式门禁通过。目标 SASS 与 V5 相同，16 个变体的 LOCAL/STACK 和 LDL/STL 均为零。 [时序 JSON](v6_dudect_sm89.json) · [静态检查](v6_constant_time_audit.md) | 保留统计门禁，结论限于指定平台和样本 |
| 论文自动出图和预算消融 | 4 组矢量 PDF / PNG / LaTeX，12/12 CTest，调度器/TLS 20/20。NCU 权限受限时保留 CUDA Event。 [图表](figures_sm89/) · [预算 CSV](v6_sm89_core_budgets.csv) | 保留可复现脚本，5090 实机待测 |

## 2026-12-06 · HyKEM V7 NVIDIA cuPQC 与 SLA 边界

基线 `bd5fe67`。RTX 4070 Ti SUPER / `sm_89`，WSL2，驱动 621.01，CUDA 12.8.1，官方 cuPQC 0.6.0。主矩阵固定 `0,2,4,6`，两核消融固定 `0,2`。使用 V6 发压网格和同一口径门禁。[V7 报告](v7_sm89_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| cuPQC legacy buffer → 统一紧凑 Graph | 编译回归先在旧 transport 的静态断言失败，切换后 A/B/C 各 676 个逐字节用例和 100 次新鲜重放全部通过。设备链接采用独立 cuPQC LTO 编译目标。 [CTest](v7_sm89_ctest.log) | 保留统一传输、批量验证和擦除 |
| Group B 四核 1 ms CPU-only 派发 | V6 归档 62.55k/s 为 2/3。同机 V6 为 3/3、中位 p99 635 µs，同口径 V7 为 3/3、521 µs。配对全矩阵两 GPU 标签均为 3/3、实际 0% GPU。 [同机控制](v7_ablation/b_v6_4c.csv) · [V7](v7_ablation/b_v7_control_4c.csv) | 保留公开成本预判与按需截止扫描。历史波动无法单独归因给锁 |
| Group B 两核 2 ms 粒度和 GPU 余量 | 在 36.5k/s，粒度 2＋1,000 µs 初测 2/3，之后 9/9，36.67–36.75k/s，GPU 份额 3.5%–6.0%。800 µs 为 7/9，1,200 µs 为 9/12 且 0% GPU。 [采用值](v7_ablation/b_2c_q2_r1000_repeat2.csv) · [800 µs](v7_ablation/b_2c_q2_r800_repeat2.csv) · [1,200 µs](v7_ablation/b_2c_q2_r1200_repeat2.csv) | 保留粒度 2 与原 1,000 µs 默认，撤销默认 1,200 µs 候选 |
| Group B 四核 5 ms 规划上限 | 全网格 2,000 µs 在 62.55k/s 两 GPU 各 2/3，额外复测 `cuda_v2` 6/6、cuPQC 5/6。1,800 µs 初测均 3/3，额外复测分别 4/6、5/6。 [2,000 µs](v7_ablation/b_4c_cap2000_repeat2.csv) · [1,800 µs](v7_ablation/b_4c_cap1800_repeat2.csv) | 保留 V6 的 2,000 µs；全矩阵高档波动仍可见 |
| 自研 CUDA 与 cuPQC 同轮矩阵 | B=128 三组 cuPQC Event 区间下降 3.0% / 6.5% / 12.4%。每请求 global scratch 减少 32% / 32% / 28%，峰值寄存器 40→96。闭合、开放到达与 TLS 收益随实际卸载比例变化。 [Event](v7_sm89_cupqc_events.csv) · [闭合](v7_sm89_cupqc_overlap.csv) · [开放到达](v7_sm89_cupqc_open_loop.csv) · [TLS](v7_sm89_cupqc_tls.csv) | 保留 cuPQC 为同口径对照，主线默认 `cuda_v2` |
| CUDA、时序与论文交付 | 13/13 CTest，20/20 压力重测，12×200k dudect 样本的 Welch t 绝对峰值为 1.909。同 Toolkit 的 `sm_89` 指令一致，`89;120` 双架构编译和 `sm_120` 静态检查通过。NCU 当前无计数器权限，保留 Event。 [sm_89 审计](v7_sm89_constant_time_audit.md) · [sm_120 静态审计](v7_sm120_compile_audit.md) · [Fig 5](figures_sm89/fig5_cupqc_comparison.pdf) | 保留一键套件与 Fig 5，5090 实机待测 |

### 自研 CUDA 相对 cuPQC 的适用区间

- 网络上的 key share 与设备传输字节数在两个后端间相同。两者共享 TLS 编码与紧凑 slot 传输。以 Group A 为例，客户端和服务端 key share 分别为 1,216 B 和 1,120 B。[组参数](../src/spec/spec.cpp#L14) · [传输实现](../src/gpu/gpu_batch.cu)
- A/B 的 ML-KEM-768 在 B=1–64 的所有测试桶中，自研核的孤立 Event 中位数低约 6%–11%。B=16 时，A 是 51.20 / 57.34 µs，B 是 51.89 / 58.13 µs，均按自研 / cuPQC 排列。小批 GPU 核的收益有明确边界。Group B 单请求的混合协商 p50 分别为自研 87.6 µs、cuPQC 90.7 µs、纯 CPU 43.3 µs。[Event](v7_sm89_cupqc_events.csv) · [闭合批量](v7_sm89_cupqc_overlap.csv)
- Group A 在 Steady / 5 ms 中，自研组合的最高三轮达标发压为 88k/s，cuPQC 组合为 72k/s。同为 88k/s 发压时，两者分别达标 3/3 和 2/3。Burst / 5 ms 同为 72k/s 时，自研组合达标 3/3、p99 3.64 ms，cuPQC 组合达标 1/3、p99 3.77 ms。这是后端搭配各自校准代价表的整体表现，不能单独归因于核耗时。[开放到达](v7_sm89_cupqc_open_loop.csv)
- 自研峰值 40 寄存器/线程，cuPQC 为 96，自研各组的峰值 shared memory 也更低。实际 GPU 并发吞吐收益仍待实测。B=128 时，cuPQC 三组的孤立核更快，每请求全局工作区少约 28%–32%。保留 CPU 小批回退、自研 ML-KEM-768 中小批路径及 cuPQC 对照。大批量 ML-KEM-1024 已决定卸载到 GPU 时，当前核耗时和工作区数据支持优先评估 cuPQC。[资源与分场景报告](v7_sm89_report.md)
