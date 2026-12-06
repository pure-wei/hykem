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

## 2026-12-06 · HyKEM V8 工作区与系统栈消融

基线 `c1d72cd`。RTX 4070 Ti SUPER / `sm_89`，CUDA 12.8.1，cuPQC-PK 0.6.0，四核 `0,2,4,6`。保持 V7 传输 ABI、FIPS 203 校验、新鲜 32 B 随机输入与清零。工作区、多流和开放到达采用七轮交错配对，TLS 采用五轮交错配对。[V8 报告](v8_sm89_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| V7 SoA → 紧凑 SoA | 把 seed 复用到第零个 PRF 输出区，保留 4-bit CBD 输入并按需解码公钥。工作区 9,760→5,504 B、14,880→9,344 B。B=128 的配对核时间加速中位数 A/B/C 为 0.997×、1.002×、1.006×。紧凑生产路径峰值 40 REG，STACK/LOCAL 均 0。16 个 V7 对照变体与原归档的同 Toolkit SASS 逐字节一致。 [Event CSV](v8_sm89_cupqc_events.csv) · [SASS 审计](v8_sm89_constant_time_audit.md) | 保留工作区压缩和 V7 对照路径。收益主要来自分配量减少 |
| 40 REG → 96 REG 供应商路径，多流实测 | B=32、S=8，自研/cuPQC 的同轮吞吐比 A 0.764×、B 0.753×、C 0.967×，A/C 区间包含 1。B 为 0.753×，95% CI 0.729–0.926，p99 加速 0.763×，95% CI 0.672–0.886。边际中位数和同轮比值在部分配置方向相反。 [多流 CSV](v8_sm89_gpu_colocation.csv) | 保留共存基准。本次四阶段 Eager 端到端测量未证实更低 REG 能转化成并发优势 |
| 裸 cuPQC → HyKEM + 同一 cuPQC / 自研 CUDA | Steady / 5 ms，A 的最高七轮达标发压 12→56/56 k/s，B 10.45→36.5/46.9 k/s。固定裸路径达标发压时，A 的同轮 p99 加速 3.058×/3.171×，B 2.541×/3.414×。裸路径 GPU 份额为 100%，HyKEM 根据负载回退 CPU。 [系统开放到达](v8_sm89_system_open_loop.csv) | 保留同库受控基线并报告固定发压与可持续发压，纯 CPU 参照单列 |
| 128 并发完整 TLS | B 相对裸 cuPQC，HyKEM+cuPQC 同轮吞吐加速 1.260×（1.130–1.382），p99 加速 1.426×（1.116–1.783）。HyKEM+cuda_v2 对应 1.241× 和 1.371×。A 的同库吞吐加速为 1.063×（1.007–1.189）。 [系统 TLS](v8_sm89_system_tls.csv) | 系统收益可跨后端观察；端到端幅度随组与负载变化 |
| 模拟 RTT | 1 和 10 ms RTT 下三个握手飞行分别累计 1.5 和 15 ms 配置延迟。RTT=10 ms 时，A/B 两 HyKEM 路径服务器协商分别占端到端中位份额 3.56%–4.33%、3.85%–4.23%。 [RTT TLS](v8_sm89_tls_rtt.csv) | 保留独立连接定时投递与名义 RTT、实测 wall 的两个分母 |
| 正确性、移植与论文产物 | CTest 13/13，调度器/TLS 压力重跑 20/20，dudect 每面板 200,000 样本，Welch t 绝对峰值 2.938。CUDA `89;120` 双目标编译及 `sm_120` 静态门禁通过。NCU 因计数器权限回退 Event。 [CTest](v8_sm89_ctest.log) · [dudect](v8_dudect_sm89.json) · [sm_120 审计](v8_sm120_compile_audit.md) · [Fig 5](figures_sm89/fig5_cupqc_comparison.pdf) · [Fig 6](figures_sm89/fig6_system_stack_and_rtt.pdf) | 保留一键套件，RTX 5090 实机待测 |

### V8 收益的归因与适用边界

- 系统栈收益使用同库对照。Group B 在 128 并发 TLS 中，裸 cuPQC 到 HyKEM+cuPQC 的成功吞吐从 7,307 升至 9,514 握手/s，p99 从 19.08 降至 12.87 ms。五轮配对吞吐加速为 1.260×（95% CI 1.130–1.382）。两路径的 GPU 卸载份额分别为 100% 和 23.8%，实测收益涵盖 CPU 回退、组批、Graph 和流水的组合。[TLS 对照](v8_sm89_system_tls.csv)
- 相对纯 CPU，当前明确的收益区间之一是 Group A 的 Burst / 2 ms。HyKEM+cuPQC 的最高七轮达标发压由 24k/s 提升至 40k/s，成功吞吐由 23.53k/s 提升至 40.19k/s，p99 为 1.52 ms。相同组的 Steady / 5 ms 由纯 CPU 达到更高的 88k/s 档位，两条 HyKEM 路径达到 56k/s。[开放到达](v8_sm89_system_open_loop.csv)
- 自研内核的独立收益是每请求全局工作区比 cuPQC 少 17.3%（ML-KEM-768）和 13.1%（ML-KEM-1024），并在 Group A/B 的 B=1–64 保持更短的孤立核区间。B=128 的三组孤立核由 cuPQC 领先，八流 Eager 对照中自研的同轮聚合吞吐比也均低于 1。论文将同库系统栈收益、内核资源收益和多流实测分别报告。[CUDA Event](v8_sm89_cupqc_events.csv) · [多流 CSV](v8_sm89_gpu_colocation.csv)

## 2026-12-06 · RTX 5090 原生 sm_120 部署与门禁

归档基线 `422d8fd`（README 所述 V8 归档提交），工作分支 `rtx5090-native-sm120`。目标机为 AutoDL 容器内 RTX 5090，`compute_cap 12.0`，驱动 580.76.05，CUDA 13.0.88，主机 gcc 11.4 与 CMake 3.22.1。本条目只覆盖 sm_120 原生构建、正确性门禁与计数器权限；三组七轮配对矩阵、dudect、开放到达与 TLS 待特权模式重启后补测。

| 对照 | 证据 | 决策 |
|---|---|---|
| 归档只到 `sm_120` 静态审计 → 原生 sm_120 实机执行 | 45 个目标全部编译，`CMAKE_CUDA_ARCHITECTURES=120`。CUDA CTest **12/12** 通过，含 `gpu_mlkem_graph`、三组差分 `gpu_hybrid_overlap*`、`scheduler_and_pipeline` 与 `tls_handshake`。首次超出静态 PTX/SASS 范围，证明 V8 内核在 Blackwell 上可运行且结果正确。 [部署脚本](../scripts/setup_rtx5090.sh) | 保留原生 `sm_120` 构建，静态审计结论可升级为实测门禁通过 |
| 四核固定 `0,2,4,6` → 96 核双路主机的物理核核对 | 208 逻辑核、2×52 核、每核 2 线程。逻辑 CPU 0–103 映射物理核 0–103，`0,2,4,6` 为同 socket 0 的四个不同物理核，兄弟线程分别为 104/106/108/110，`taskset` 掩码互不重叠。归档口径可直接沿用。 | 保留 `0,2,4,6`，但记录该集合只占单 socket，跨 socket 口径未覆盖 |
| 依赖基线 `sm_89`（CUDA 12.8.1、cuPQC 0.6.0）→ 目标机 CUDA 13.0 | 固定 OpenSSL 4.1.0（源码 SHA-256 `50c17baf…cc2fd` 校验通过）与 liboqs 0.16.0 在 CUDA 13.0 工具链下重建成功。`CUPQC_ROOT` 为空时按 `HYKEM_HAVE_CUPQC=OFF` 构建，自研 `cuda_v2` 路径完整可用。cuPQC-PK 0.6.0 不支持 `sm_120`，Fig 5–6 的同库对照仍缺。 | 保留自研后端主线；cuPQC 对照标记为 `sm_120` 缺件 |
| 归档 NCU 一律回退 Event → 目标机计数器权限可诊断 | `RmProfilingAdminOnly: 1`，宿主机仅对具备 `CAP_SYS_ADMIN` 的进程放行。容器 `CapEff=0xa80425fb` 不含该位，`ncu` 返回 `ERR_NVGPUCTRPERM`。容器内 `setcap cap_sys_admin+ep` 无效，宿主机未启用 capabilities 模式（`/proc/driver/nvidia/capabilities/` 不存在）；改模块参数需宿主机 root 重载，容器内不可达。 | 保留 Event 回退，启用特权模式后重跑 `--require-ncu` |
| 套件未跑前的 GPU 路径连通性 | 单轮非配对探测（Group A、`cuda_v2`、B=1、四核）：`kernel_us` 中位 55.30 µs，`h2d` 5.50 µs，`d2h` 5.77 µs，`t_g_us` 66.57 µs。仅用于确认 Blackwell 上 Graph 回放与三阶段内核产出真实样本，不作为对照结论。 | 不作为证据引用，正式矩阵由套件重采 |

- 仓库在目标机由 tarball 解压，原无 `.git`；已从 `https://github.com/pure-wei/hykem` 取回历史并对齐 `422d8fd`，本分支提交自该基线起算。
- 目标机到 github.com 直连不可用（`git clone` 与 release 资产均超时/EOF）。可行路径是 AutoDL 学术加速 `/etc/network_turbo`，或 `codeload.github.com` 归档；pip 需从默认阿里云镜像切到清华镜像才能取得 CPython 3.12 的 `scipy`/`pandas`。以上均固化在 `scripts/setup_rtx5090.sh` 并以 `--check-only` 复验。
- 待补：`--require-ncu` 真实计数器（需特权容器）、三组七轮配对、20×200k dudect、开放到达、完整 TLS、Fig 1–6、`v8_sm120_report.md`、`PAPER_SUMMARY_SM120.md`。

## 2026-12-06 · RTX 5090 原生 sm_120 全量复现与跨代对照

工作分支 `rtx5090-native-sm120`，基线 `1b11754` 加本轮测量工作树。目标机为 AutoDL 共享容器内 RTX 5090，`compute_cap 12.0`，驱动 580.76.05，CUDA 13.0.88，gcc 11.4。主矩阵固定 `taskset -c 0,2,4,6`（Socket 0 四个不同物理核），预算消融 8 核集合 `0,1,2,3,4,5,6,7`。`HYKEM_HAVE_CUPQC=OFF`；NCU 计数器不可用，全部 timing 为 CUDA Event 加 SASS 审计。[完整报告](v8_sm120_report.md) · [数据总表](PAPER_SUMMARY_SM120.md) · [环境](v8_sm120_env.json)

| 对照 | 证据 | 决策 |
|---|---|---|
| 归档静态审计 → 原生 sm_120 全量实测 | CTest **12/12**，调度器/TLS 压力 **20/20**。三组七轮交错配对、开放到达九格、2/4/8 核预算、三组 64/128/256 并发 TLS、A/B 组 0/1/10 ms RTT 全部产出。 | 保留原生 `sm_120` 构建，静态结论升级为实测门禁 |
| CMake 默认架构 75（PTX JIT）→ 显式 120 | 未显式指定时 CMakeCache 落到 `75`，`cuobjdump` 只见 `sm_75` SASS，内核靠 PTX JIT 运行。钉住 `CMAKE_CUDA_ARCHITECTURES=120` 后为 `compute_120,sm_120`，SASS 10 处 `arch = sm_120`。运行器新增配置后校验，架构不符直接失败。 [审计](v8_sm120_constant_time_audit.md) | 保留显式架构与校验，禁止隐式 JIT 数据进论文 |
| 40 REG 门禁在 Blackwell 上被突破 → 固定上限 | ptxas 对紧凑 ML-KEM-768 `mlkem_ntt_fused` 默认分配 **44 REG**。加 `HYKEM_GPU_MAX_REGISTERS=40` 后回到 40 REG，STACK 0、LOCAL 0、`LDL/STL` 0，审计 **0 发现**。ML-KEM-1024 同核为 40 REG、shared 5632 B。 | 保留 40 REG 上限，跨架构资源包络一致 |
| dudect 原生 Linux 噪声 | 12 面板 × 200,000 样本，峰值 `\|t\| = 2.096`，发散面板 0，门槛 4.5。低于归档 sm_89 的 2.938。 [JSON](v8_dudect_sm120.json) | 保留正式时序门禁 |
| 闭合批量：B≤8 由 CPU 领先，B≥16 转 GPU | 同轮 p50 加速：A 组 B=1 0.676× → B=128 **1.394×**（交叉点 B=16）；B 组 B=4 起转正，B=64 **1.744×**；C 组 B=8 1.573×、B=128 1.008×。 [闭合 CSV](v8_sm120_groups_overlap.csv) | 保留小批 CPU 回退；大批走 Graph |
| B=256 扩展性（标准 7 桶外单独探测） | 固定 7 轮与 64 批/轮，仅把桶扩到 256：A CPU 20.23 / Graph 20.25 µs·req⁻¹，B 25.71/25.37，C 336.2/333.1。GPU 与 CPU 基本持平，未见新拐点。 [探测 CSV](v8_sm120_probe_batches.csv) | 记录为饱和证据，不并入标准口径 |
| 开放到达可持续吞吐 | Steady/5 ms：A 40 k/s（GPU 份额 50.8%）、B 20.9 k/s（2.6%）、C 0.2 k/s（0%）。Burst 与 Load-Shift 同网格产出。 [开放 CSV](v8_sm120_open_loop.csv) | 保留 SLA 门禁；GPU 收益集中在延迟敏感档 |
| 2/4/8 核预算 | A：2 核 24 k/s（5 ms）、4 核 40 k/s、8 核 40 k/s（p99 970 µs 最优）；B：15.65/20.9/20.9 k/s；C：0.2/0.2/0.1 k/s。8 核见饱和。 [预算 CSV](v8_sm120_core_budgets.csv) | 保留四核主口径，八核只作扩展性证据 |
| 完整 TLS 与 RTT | 64/128/256 并发下 HyKEM SLA、fixed 与 native 三路 p99 基本重合（128 并发 A 21.1/21.5/21.4 ms）。RTT 0→10 ms 时 A 组握手 p99 21.3→34.9 ms，服务端协商 p99 7.64→3.02 ms。 [TLS](v8_sm120_tls_handshake.csv) · [RTT](v8_sm120_tls_rtt.csv) | 保留三路对照与定时投递 RTT |
| 跨代：传输与核耗时显著改善，端到端受共享宿主限制 | 同测量路径 B=128：H2D 44.3→10.1 µs（A，−77%），D2H 41.1→7.7 µs（−81%），核耗时 A 97.9→54.1 µs（−45%）、C 1324→69.6 µs（−95%）。但 4 核 CPU 基线绝对吞吐仅约归档 WSL2 的 0.45 倍（A 组 Steady/5 ms 40 对 88 k/s）。 [跨代图](figures_sm120/fig7_arch_scaling_sm89_vs_sm120.pdf) · [RTT 图](figures_sm120/fig6_tls_rtt.pdf) | GPU 侧跨代收益成立；绝对端到端吞吐不可跨宿主直接比较 |
| 移植性：官方库与计数器权限 | cuPQC-PK 0.6.0 不支持 `sm_120`，`CUPQC_ROOT` 为空，Fig 5 同库对照与系统栈消融缺件。宿主机 `RmProfilingAdminOnly: 1` 且容器无 `CAP_SYS_ADMIN`，`ncu` 返回 `ERR_NVGPUCTRPERM`，按 `--ncu-fallback` 记录回退。 | 缺件如实标注；真实计数器需特权容器 |

### 本轮对运行器的改动

- `bench_hybrid_overlap` 新增 `--probe-batch N`：仅用于冻结矩阵外的探索性批量，标准路径与 `--batch` 校验保持不变。
- `bench_tls_handshake` 的 `--rtt-ms` 不再强制 `--cupqc-model`，无 SDK 时只比较 native 与 `cuda_v2` 三模式；`--system-stack` 仍要求厂商模型。
- `run_arch_suite.py`：`--ncu-fallback`、`--probe-batches`、无 SDK 时的 RTT 阶段、按组合并的 `stage_events`、CMake 架构校验。
- `generate_paper_figures.py`：`tls_rtt.csv` 单独存在时不再误判为部分系统栈数据。
- 新增 `scripts/generate_sm120_figures.py`（Fig 6 RTT、Fig 7 跨代）与 `scripts/summarize_sm120.py`（数据总表重算）。

## 2026-12-06 · sm_120 全卸载内核移植（部分交付）

基线 `5994e2e`。RTX 5090 / `sm_120`，CUDA 13.0.88，四核 `0,2,4,6`。本条目只覆盖内核层与门禁；图调度与开放到达未交付，详见 [移植报告](v8_sm120_full_offload_report.md)。

| 对照 | 证据 | 决策 |
|---|---|---|
| `exp/gpu-full-offload` 的 X25519 内核 → 当前 sm_120 基线 | 三个源文件原样落位并原生编译。新增 `gpu_x25519` 测试：RFC 7748 KAT、338 组 OpenSSL 差分、低阶点拒收、守卫字节、100 次新鲜重放，四个实现全部通过。CTest **13/13**。 | 保留内核移植与测试 |
| 特性分支“0 栈溢出”结论 | `ladder4_fast`/`ladder2`/`int32` 均 STACK 0、LOCAL 0；但参考实现 `x25519_v1` 为 **STACK 2304 B**。默认实现无溢出。 | 保留 `ladder4_fast` 为默认，禁止 v1 进生产路径 |
| 全卸载图与 `sla_full_gpu` | 三方合并在 `gpu_batch.cu` 有 14 处、调度器有 14 处语义冲突；V8 引擎与 V7 时代特性分支结构分叉。 | 未合并。不做无数据的加速比结论，不出 Fig 8 |

## 2026-12-06 · Group A 闭合批量三方口径修正

以 `b1684b2` 为基线，RTX 5090 / `sm_120`，CUDA 13.0.88，固定 `0,2,4,6`，八桶 7 轮 × 64 批交错。全卸载继续由独立 Graph 引擎完成两路设备计算，主线调度器与 GPU 算术内核保持原代码。 [完整修复报告](v8_sm120_full_offload_report.md)

| 对照 | 证据 | 决策 |
|---|---|---|
| Split KEM-only → 完整 Split | 旧计时路径漏掉 X25519 keygen/derive、秘密拼接和 HKDF。修复后 B=128/256 Split p50 **2,581.8/5,202.1 µs**。B=128 的 CPU Tx **2,178.4 µs** 与归档的 2,215.8 µs 同量级。 | 撤销旧三方比较，保留完整生产工作量 |
| Full GPU 结果回收 → 端到端协商 | 加入与 Split 相同的 FIPS 203 模数检查及收尾，Host/device/Scratch 清零计入批时延。旧轮次由各路分别执行，改为同轮轮换。 | 两条 GPU 路径均计至完成 HKDF、编码与清理 |
| 独立正确性 → 三方字节级门禁 | CTest **14/14**。固定种子三方的密文、服务端公钥、拼接秘密和 HKDF 对 **594 条**逐字节一致，客户端复算一致，非规范公钥和低阶点均拒收。 | `--verify` 加入 CTest |
| 修正后 Split / CPU | B=32 首个配对 p50/吞吐交叉，分别为 **1.209×/1.198×**，两项 95% CI 下界超过 1×。B≥64 的 p50 区间覆盖 1×。 | 保留同轮区间供闭合批量比较 |
| 修正后 Full / CPU 与 Full / Split | 5090 从 **B=8** 同时交叉且两项区间均确认，这一优势持续到 256。B=128 对 CPU / Split 的 p50 加速为 **5.598×/3.765×**，B=256 为 **4.797×/4.830×**。sm_89 独立归档的首个交叉仍为 **B=64**。 | 保留 Full 作为 Group A 闭合批量候选，等待开放到达与完整 TLS 证据 |

[配对 CSV](v8_sm120_split_vs_full.csv) · [Fig 8](figures_sm120/fig8_split_vs_full_sm89_vs_sm120.pdf)
