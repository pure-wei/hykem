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

## 2026-12-12 · Group A 标量与反向拆分支线

基于 `422d8fd`，RTX 4070 Ti SUPER / sm_89，CUDA 12.8.1，四物理核 `0,2,4,6`。保留 Tier 2/3 的 V3 归档与 Tier 5 的独立全卸载归档。新增标量四档、三路七轮闭合对照和按原判据采集的开放到达。 [完整报告](exp_reverse_split/report_sm89.md)

| 对照 | 实测 | 决策 |
|---|---|---|
| liboqs generic → AVX2 | B=128 的 CPU ML-KEM 由 846.8 降至 200.4 µs（4.23×），X25519 服务时间占比 55.7% → 81.3%。 [标量](exp_reverse_split/tier1_scalar_cpu.csv) · [同日 AVX2](exp_reverse_split/tier4_closed_overlap.csv) | 保留标量对照，报告阶段占比 |
| CPU / 正向 → 反向拆分 | 反向对 CPU 的双指标置信交叉为 B=64，p50/吞吐 1.507×/1.495×。相对正向首次在 B=32 交叉。B=128 反向 p50 931.8 µs，吞吐 132.85k req/s。内核 70 REG，STACK/LOCAL 和 LDL/STL 为 0。 [闭合](exp_reverse_split/tier4_closed_overlap.csv) | 保留独立分支及闭合证据 |
| 正向 SLA → 反向 SLA | Steady 2/5 ms 最高达标发压 72k/s，反向 GPU 成功份额 21.2%/22.6%。Burst 5 ms 反向 24k/s，CPU 和正向 72k/s。 [开放](exp_reverse_split/tier4_open_loop.csv) | 保留实验接入和原 SLA 判据，报告适用负载 |
| 正确性与回退 | 标量、AVX2 各通过 15/15 CTest，含双槽、毒化、差分、HKDF、清零和 100 次新鲜回放，验证 GPU 路由与 CPU 回退。 | 保留两个回归门禁 |

## 2026-12-12 · Group A 反向拆分二期

基于 `7030bc5`，RTX 4070 Ti SUPER / sm_89，CUDA 12.8.1，固定四物理核 `0,2,4,6`。各步骤 CTest 15/15。两种 X25519 布局均为 STACK/LOCAL 0，SASS 无 LDL/STL。 [二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

| 对照 | 实测 | 决策 |
|---|---|---|
| 旧反向准入 → 只提交已凑齐的大批 | 一期 Burst / 2 ms / 24k/s，GPU 提交约 9.9%、成功份额 0%。Load-Shift / 5 ms / 12k/s 在零 GPU 提交下的接入 p99 从旧档 1,937.3 µs 降到原代码复跑的 201.4 µs。 [原代码复跑](exp_reverse_split/step1_baseline_recheck.csv) · [快速修复](exp_reverse_split/step1_open_loop_fix.csv) | 队深不足、预算不足或槽位忙时立即尝试 CPU 派发 |
| packed → spread | B=128 隔离 kernel p50 同为 316.4 µs。packed 为 70 REG，spread 为 80 REG。 [隔离 Event](exp_reverse_split/step2_x25519_events.csv) | 正式路径保留 packed |
| 内联 → 四核收尾 | B=64 配对批 p50 增加 3.38%。B=128 的 p50 下降 4.44%，p99 增加 5.69%。 [HKDF 消融](exp_reverse_split/step3_hkdf_ablation.csv) | 保留内联 |
| 一期 → 二期闭合 | B=128 批 p50 931.8 → 587.9 µs，kernel 702.9 → 348.9 µs。跨测次 p50 加速区间包含 1×。二期同轮反向对 CPU/正向的双指标交叉分别为 B=64/B=32。 [闭合](exp_reverse_split/tier4_v2_closed_overlap.csv) | 保留同轮置信区间和独立轮次范围 |
| 反向预算预留与最小批量 | 使用 2,000 µs 预留、最小批量 48，逐场景/SLA 启动的九组正式测试中，5 ms 的 Steady、Burst、Load-Shift 达到 88、72、72k/s，四项绝对发压门槛均达到。严格同日 CPU 对照达 7/9；落后两组均为零 GPU，在重复中分别反转与持平。 [正式开放](exp_reverse_split/tier4_v2_open_loop.csv) · [回退复跑](exp_reverse_split/step4_cpu_fallback_recheck.csv) | 保留实验默认与全部门限消融，未确认逐组一致领先 CPU |

二期证据回填 V1–V8 的对应章节与论文总表。后续按 `hykem_agent_bootstrap.md` 中的归档规则追加有日期的数据和门禁来源。

## 2026-12-12 · Group A 反向拆分三期 TLS

基于 `801c6e4`，RTX 4070 Ti SUPER / sm_89，CUDA 12.8.1，OpenSSL 4.1.0，固定四物理核 `0,2,4,6`。正式四档各七轮交错配对，每路每轮 512 条。 [三期报告](exp_reverse_split/report_tls_sm89.md)

| 对照 | 实测 | 决策 |
|---|---|---|
| 反向 GPU → OpenSSL TLS | `tls_reverse_split` 的 64/128 并发握手分别在两槽成功 64/0 与 64/64 条，检查 WANT_ASYNC、证书与主机名、协商组、双方 exporter 与双向应用记录。全部 CTest 16/16，新增测试重复 20/20。 [16/16 CTest 与 20 轮 TLS 日志](exp_reverse_split/tier4_v3_tls_ctest.log) | 保留 Group A 的原始 TLS 秘密接口和双槽门禁 |
| 原生 / 正向 → 反向完整握手 | 反向四档 GPU 份额均 0.0%。128 并发 / 0、1 ms，反向相对原生配对吞吐为 1.013× [0.969, 1.044]、1.000× [0.924, 1.016]，p99 比为 0.942× [0.917, 0.987]、0.940× [0.881, 1.106]。 [正式逐轮 CSV](exp_reverse_split/tier4_v3_tls_handshake.csv) | 保留最小批量 48 与 2,000 µs 预留，完整 TLS 的反向 GPU 性能待实际命中验证 |
| 原型 HKDF → 直接交付原始秘密 | 128 并发 / 0 ms，配对吞吐和 p99 比为 0.996× / 0.977×。1 ms 首测为 0.882× / 1.151×，独立复测为 0.997× / 0.965×，复测区间均跨 1×。 [首测 CSV](exp_reverse_split/tier4_v3_tls_hkdf_ablation.csv) · [独立复测 CSV](exp_reverse_split/tier4_v3_tls_hkdf_recheck.csv) | 保留 TLS 原始秘密模式，报告实测波动及尚未确认的性能收益 |

## 2026-12-12 · V9 里程碑

主线合并提交 `500f241` 保留 `16bd3eb` 的三期实验历史与原始数据。V1–V8 主线报告和 CSV 保持归档原件，实验分支中的阶段补记可沿合并父提交追溯。V9 归档只复核 CSV、归并报告和执行回归门禁。 [V9 总报告](v9_sm89_report.md) · [论文数据总表](PAPER_SUMMARY_SM89.md)

- RTX 4070 Ti SUPER（sm_89）Release CUDA/cuPQC 构建完成，`taskset -c 0,2,4,6 ctest --test-dir build-v7-cupqc --output-on-failure` 通过 16/16，包含三组差分、cuPQC、反向闭合与反向 TLS。
- 保留 Group A 反向拆分、原有 CPU 快路径和正向批处理。V9 归档分别记录协商微基准加速、开放到达达标范围及完整 TLS 的零反向 GPU 命中。 [闭合样本](exp_reverse_split/tier4_v2_closed_overlap.csv) · [开放样本](exp_reverse_split/tier4_v2_open_loop.csv) · [TLS 样本](exp_reverse_split/tier4_v3_tls_handshake.csv)
- sm_89 阶段归档封板。下一里程碑为 RTX 5090（sm_120）上复验 V9 的反向路由、完整 TLS 实际 GPU 命中与架构交叉点。 [迁移手册](../docs/RTX5090_MIGRATION.md)

## 2026-12-12 · V9 论文图表归档（sm_89）

`--revision v9` 从反向拆分归档读取原始 CSV，生成两张矢量 PDF、360 DPI PNG 和一份 `booktabs` 数表。Fig 7 的 AVX2 阶段与标量取自同测次，五档闭合中的全卸载取自 `9b20f74` 的独立试验。其原始 CSV 逐字节保存在 V9 数据目录，离线生成无需额外分支。Fig 8 区分最高达标发压、成功 GPU 份额与完整 TLS 的原生协商占比。 [Fig 7](figures_sm89/fig7_v9_scalar_avx2_reverse_split.pdf) · [Fig 8](figures_sm89/fig8_v9_open_loop_5ms_and_tls.pdf) · [数表](tables/table_v9_ablation.tex) · [数据索引](v9_sm89_report.md#v9-论文图表)

在固定 Matplotlib 环境和 PDF 时间戳下重绘，Fig 1–6 的 18 个 PDF、PNG、TeX 输出逐字节一致。V9 图表通过 PDF 标签边界和版面检查，四项 Python 测试与固定四核 CTest 16/16 通过。

## 2026-12-15 · V10 强基线与拆分对照

主线基点 `cad6f68`，sm_89、WSL2、Ryzen 7 9700X，统一 0、2、4、6 四核。五组实验顺序执行。所有正式点轮转七轮。按轮配对 bootstrap，覆盖失败轮，不合并跨 worktree 测次。[完整报告](v10_sm89_report.md) · [控制组与复现](v10_sm89/README.md) · [统计表](v10_sm89/paired.csv)

| 实验 | 实测与判断 | 处理 |
|---|---|---|
| V10.1 八路 X25519 | B=64 正向 MB8 对 CPU MB8 的 p50 加速 1.117× [1.087, 1.133]。反向对普通 CPU 为 1.550×，对 CPU MB8 为 0.691×。B=128 核时初测异常漂移，复跑单列 | 增加可选 IFMA 闭合对照。只用初测校准 |
| V10.2 同后端消融 | Group B 128 并发 SLA 对串行 cuPQC 吞吐 1.076×，对原生 0.941×。Graph、双槽分别相对前一级的握手吞吐区间均包含 1 | 保留中间路径用于归因，不单独宣称两项增益 |
| V10.3 10 s × 7 | Steady 88k/s 反向 7/7，CPU 和正向均 0/7。Burst 72k/s 反向 p99 为 3.22 ms，6/7。Load-Shift 72k/s 三路 0/7 | 保留原门槛，短测与长测分列 |
| V10.4 完整 TLS | 0 ms、512 并发默认反向卸载 26.46%。128/512 并发回环的反向吞吐比均无稳定优势 | 保留最小批量 48，降低阈值和强制 GPU 仅作诊断 |
| V10.5 双向在线 | 稳态 92k/s 七轮短测通过。Load-Shift 44k/s 自动 6/7，固定反向 7/7。10 s 高峰单轮诊断显示自动路径已派发的中段请求中 99.73% 仅剩至多 1 ms | 只通过 `--adaptive` 显式启用，保留主线默认策略 |

[主构建](v10_sm89/gates4.log) 17/17，[默认构建](v10_sm89/default_check.log) 15/15，[两项各五轮复测](v10_sm89/repeat_check.log)全部通过。未改密码核。没有新增 NCU 和正式时序证据。正式统计共 3,535 行、505 个条件与路径组合，另有四条单轮分段诊断行。

### 2026-12-16 · V10 外部 TLS 对照，sm_89

在 cad6f68 的 V10 工作区补充两个独立静态链接的服务器，保留客户端、校验与四核预算。未改密码内核。CTest 17/17，六路 × 两档 × 七轮，86,016 条新连接。128 并发反向对 AWS-LC 吞吐比 1.068 [1.027, 1.089]，对 BoringSSL 为 0.974 [0.951, 1.050]。强制反向对原生为 0.954 [0.858, 0.975]。保留实测对照，不据此更改默认策略。[结果](v10_sm89_report.md#论文表-6-补测--更换-tls-服务端) · [复现](v10_sm89/README.md)

### 2026-12-16 · V11 调度、核预算与反向核诊断，sm_89

起点 `4212fcc`，Ryzen 7 9700X、RTX 4070 Ti SUPER、WSL2。Group A 同轮七次，按轮 bootstrap 20,000 次，95% 区间见 [V11 报告](v11_sm89_report.md) 和 [复现入口](v11_sm89/README.md)。

| 提交 | 对照与实测 | 取舍 |
|---|---|---|
| `ead0230` | [10 s Load-Shift](v11_sm89/hol_paired.csv) CPU 剪枝 / FIFO 2.709×，反向保护 / FIFO 4.153×，自适应保护 / FIFO 4.155× | 保留开关。该负载无人通过 99% 门槛。Steady 自适应通过轮次 7→6，默认 FIFO |
| `3415024` | [匹配吞吐](v11_sm89/budget_common.csv) Burst 反向对普通 CPU 核时节省 12.1%–17.8%，同档 MB8 节省更多。[完整 TLS](v11_sm89/tls_paired.csv) 四核 512 并发反向吞吐比 0.980 [0.918, 1.041] | 保留在线 MB8 作为可选强 CPU 对照。未证实普遍握手加速 |
| `de03a56` | 强制空闲后 [128 次预热](v11_sm89/jitter_paired.csv) 仍见毫秒慢批。[1,024 次](v11_sm89/warm1024/jitter_paired.csv) 核均值比为 0.317 [0.198, 0.374] | 稳态诊断推荐长预热。无历史时钟或 ETW，不能唯一归因 |
| `06f5837` | [复核 CPU 公开输出选择](v11_sm89/audit.md)，保留原快照告警。两类 GPU 算术源码未改。默认 15/15，完整 18/18 | 静态检查和短时序回归通过，未重新执行大样本时序实验 |
