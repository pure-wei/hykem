# HyKEM V8 论文数据总表 · RTX 4070 Ti SUPER（sm_89）

主线实验归档固定在 `d1d2dc2`，全卸载实验固定在 `9b20f74`。各表保留源版本与试验范围。本文以成功完成且通过验证的请求或握手计吞吐。p50 与 p99 的绝对值取各轮统计量的中位数。加速比先在同一轮内相除，再取中位数。闭合批量和多流通常为七轮，TLS 为五轮。开放到达最高档要求每轮均满足该次实验的 p99、超时、成功率和队列稳定门槛，V8 四方系统消融采用七轮，V4–V7 三轮。 [冻结闭合配置](../configs/bench_v1.conf) · [开放到达配置](../configs/bench_open_loop.conf) · [统计脚本](../scripts/analyze_stats.py) · [开发日志](kernel_ledger.md)

## 1. 实验环境与安全门禁

| 项目 | 归档值 | 可核验记录 |
|---|---|---|
| GPU 与平台 | NVIDIA GeForce RTX 4070 Ti SUPER，`sm_89`，驱动 621.01，AMD Ryzen 7 9700X，Linux `6.6.87.2-microsoft-standard-WSL2` | [V8 环境 JSON](v8_sm89_env.json) |
| 主机预算 | 主实验 `taskset -c 0,2,4,6`，两核消融 `0,2` | [闭合配置](../configs/bench_v1.conf) · [预算 CSV](v6_sm89_core_budgets.csv) |
| 软件栈 | OpenSSL 4.1.0，liboqs 0.16.0。V1–V6 的主要 CUDA 实验使用 12.6.20，V7/V8 cuPQC 对照使用 CUDA Toolkit 12.8.1（nvcc 12.8.93）及 cuPQC-PK 0.6.0 | [V1](v1_sm89_report.md) · [V6](v6_sm89_report.md) · [V8](v8_sm89_report.md) |
| V8 正确性 | CTest 13/13，调度器及异步 TLS 压力 20/20。覆盖 A/B/C 两参考库的字节级差分、七桶和尾批、非规范公钥、毒化、100 次新鲜 Graph 回放、generation 检查、秘密清零和三组 TLS 验证 | [CTest](v8_sm89_ctest.log) · [压力日志](v8_sm89_stress_ctest.log) |
| V8 静态审计 | 24 个目标变体 `STACK=0 / LOCAL=0`，无 LDL/STL。V8 紧凑实现峰值 40 REG/thread，16 个 V7 对照变体与同 Toolkit 归档 SASS 逐字节一致 | [sm_89 SASS 审计](v8_sm89_constant_time_audit.md) · [原生资源](v8_sm89_cuda_resources.log) · [cuPQC 资源](v8_sm89_cupqc_cuda_resources.log) |
| `sm_120` 已验证范围 | 原生 CUDA `89;120` 双目标编译、`sm_120` 静态审计，紧凑核峰值 40 REG/thread、零栈及本地溢出 | [双目标构建](v8_sm120_build.log) · [sm_120 审计](v8_sm120_compile_audit.md) |
| NCU | `ERR_NVGPUCTRPERM`，保存 CUDA Event 和 cuobjdump 数据作为阶段与资源证据 | [诊断日志](v8_sm89_ncu.md) |

V8 正式 dudect 每面板 200,000 样本，表中为跨裁剪与采样检查点的 Welch 绝对 t 峰值。12 个面板均小于门槛 4.5，均无持续发散。V6 和 V7 的同套正式检查峰值分别为 2.263 和 1.909。未检出统计显著时序差异不等于形式化侧信道证明。静态审阅的 cuPQC 范围为开源适配层。 [V6 JSON](v6_dudect_sm89.json) · [V7 JSON](v7_dudect_sm89.json) · [V8 JSON](v8_dudect_sm89.json) · [V8 CSV](v8_dudect_sm89.csv) · [静态审计范围](v8_sm89_constant_time_audit.md)

| 组 | 秘密拼接/HKDF | 标量公钥模数检查 | 批量公钥模数检查 | 公开状态 GPU 准入 |
|---|---:|---:|---:|---:|
| A | 2.381 | 2.390 | **2.938** | 1.625 |
| B | 1.208 | 2.351 | 2.377 | 1.374 |
| C | 1.954 | 1.506 | 0.977 | 1.169 |

## 2. 内核、工作区与阶段耗时

| 版本与处理 | 实测资源或主要变动 | 代表性数据 |
|---|---|---|
| V1 `cuda_baseline`，A/768 | 逐阶段串行 Keccak、SHAKE、采样、NTT 与编码 | B=128 的闭合 Graph kernel 为 834.1 µs。另行采样的 B=128 阶段中，SHA3/SHAKE 占 67.3%，传输、清理与 Graph 边界占 23.3%。 [V1 报告](v1_sm89_report.md) · [阶段 CSV](v1_sm89_ncu_events.csv) |
| V2 `cuda_v2`，A/768 | Warp Keccak、融合 XOF/采样、共享内存融合 NTT。AoS→SoA 工作区 19,040→9,760 B/请求 | A 的 B=64 闭合 kernel 从 V1 的 533.9 降到 60.5 µs。B=128 的 Wall p50 从 1,897.2 降到 1,592.3 µs，Tpre 从 170.8 降到 11.0 µs，Tpost 从 259.1 降到 29.7 µs。 [V2 报告](v2_sm89_report.md) · [逐项消融](kernel_ledger.md#2026-12-02--group-a-v2) |
| V3 主机与计时 | 三个常驻后台 worker 加参与计算的提交线程。Kernel Event 放入 Graph | A 的 B=128 Graph Tx wall 从 1,349.7 降到 1,163.5 µs。CPU/Graph 同口径 Tx service 为 1,062.8/1,069.4 µs。V2 闭合 kernel 343.7 µs 含 Graph 外侧间隙，V3 独立分段 Graph 内为 105.0 µs，两值属于不同采集口径。 [V3 报告](v3_sm89_report.md) |
| V4–V7 SoA，A/B/768 与 C/1024 | 按 rank 3/4 模板化，NTT shared 3,584/4,608 B/block。Hash/MatrixGen/Noise/NTT 峰值依次 38/36/35/40 REG/thread | V7 同 Toolkit 的 SoA 控制作为 V8 工作区消融基准。 [V4 资源](v4_sm89_cuda_resources.log) · [V7 报告](v7_sm89_report.md) · [V8 审计](v8_sm89_constant_time_audit.md) |

V8 压缩保持三组线格式与传输长度。显存列是设备全局 scratch，shared 列是内核每 block 峰值。B=128 核耗时取同一次 V8 七轮隔离 Event 实验的轮级中位数。 [V8 Event CSV](v8_sm89_cupqc_events.csv) · [原生资源](v8_sm89_cuda_resources.log) · [cuPQC 资源](v8_sm89_cupqc_cuda_resources.log)

| 实现 | 768 / 1024 scratch B/请求 | 峰值 REG/thread | 768 / 1024 shared B/block | STACK / LOCAL B | B=128 Event A / B / C（µs） |
|---|---:|---:|---:|---:|---:|
| V7 SoA 对照 | 9,760 / 14,880 | 40 | 3,584 / 4,608 | 0 / 0 | 81.23 / 80.43 / 105.63 |
| **V8 Compact SoA** | **5,504 / 9,344** | **40** | 3,584 / 4,608 | 0 / 0 | 80.53 / 80.13 / 104.59 |
| cuPQC-PK 0.6.0 | 6,656 / 10,752 | 96 | 5,152 / 6,688 | 0 / 0 | 79.68 / 76.34 / 94.61 |

- Compact SoA 的 768/1024 scratch 较 V7 减少 **43.6%/37.2%**，较 cuPQC 减少 **17.3%/13.1%**。B=128 相对 V7 的配对核时间加速为 **0.997× / 1.002× / 1.006×**（A/B/C），三个 95% 区间均接触或包含 1×。A/B 的 B=1–64 孤立核由 Compact SoA 领先，配对加速范围分别为 1.073–1.171× / 1.069–1.128×。 [全桶 Event 和区间](v8_sm89_report.md#scratch-allocation-and-isolated-cuda-events) · [Fig 5](figures_sm89/fig5_cupqc_comparison.pdf)
- B=32、S=8 共存时，自研/cuPQC 的同轮吞吐比为 A **0.764×**、B **0.753×**、C **0.967×**，B 的 95% CI 为 [0.729, 0.926]，A/C 的区间跨 1×。该结果包含 Eager 发射、传输和清理，现有结果未证实低寄存器占用形成更高的端到端共存吞吐。 [多流 CSV](v8_sm89_gpu_colocation.csv) · [Fig 6 数表](figures_sm89/fig6_system_stack_and_rtt.tex)

## 3. 闭合批量与架构边界

每格为 **p50 µs / p99 µs / 千请求/s**。主线 V8 和独立全卸载二期分别使用自己的三方同轮 CPU 基线。交叉点定义为配对 p50 加速和吞吐加速的中位数均超过 1×，更强的交叉证据要求两项 95% CI 下界均超过 1×。 [V8 逐轮闭合 CSV](v8_sm89_cupqc_overlap.csv) · [全卸载二期闭合 CSV](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_overlap.csv)

| 归档 | 组 | B | CPU-only | Split-Offload 自研 CUDA | 该轮第三路径 |
|---|---|---:|---|---|---|
| V8，第三路径为 Split cuPQC | A | 64 | 702.8 / 892.2 / 88.62 | 753.1 / 983.7 / 81.72 | 747.4 / 982.4 / 83.45 |
| V8 | A | 128 | 1,359.4 / 1,704.3 / 92.90 | 1,357.8 / 1,745.8 / 91.67 | 1,353.5 / 1,677.1 / 92.01 |
| V8 | B | 64 | 864.5 / 1,144.0 / 72.82 | 856.1 / 1,202.7 / 72.33 | 856.6 / 1,158.7 / 72.62 |
| V8 | B | 128 | 1,615.4 / 1,923.9 / 77.93 | 1,572.1 / 2,067.8 / 78.71 | 1,560.9 / 1,842.5 / 80.95 |
| V8 | C | 64 | 13,138.2 / 16,385.4 / 4.76 | 13,159.6 / 16,106.8 / 4.78 | 13,189.8 / 16,164.6 / 4.80 |
| V8 | C | 128 | 26,243.9 / 31,146.8 / 4.77 | 25,852.9 / 31,281.1 / 4.81 | 25,939.9 / 32,769.5 / 4.75 |
| 独立二期，第三路径为 Full | A | 1 | 40.7 / 68.3 / 22.78 | 98.1 / 365.5 / 8.41 | 456.5 / 860.3 / 1.92 |
| 独立二期 | A | 16 | 265.0 / 449.1 / 56.39 | 333.4 / 588.9 / 44.03 | 460.1 / 865.0 / 30.68 |
| 独立二期 | A | 32 | 439.2 / 740.8 / 67.93 | 501.0 / 878.8 / 59.70 | 601.1 / 1,158.2 / 48.55 |
| 独立二期 | A | **64** | 785.7 / 1,110.2 / 76.78 | 830.9 / 1,149.8 / 73.19 | **549.8 / 1,146.0 / 101.85** |
| 独立二期 | A | **128** | 1,532.4 / 1,983.4 / 80.98 | 1,544.4 / 1,983.5 / 80.81 | **977.5 / 1,781.4 / 112.09** |

- **主线 Split。** A 在 V3、V6 和 V8 冻结桶内无交叉点。B 在 V4、V6 自研首次于 B=128 两项配对区间均超过 1×。V8 B 的自研 B=128 配对 p50/吞吐为 1.034×/1.010×，两项区间均跨 1×。同轮 cuPQC 在 B=64 首次出现双指标点估计交叉，B=128 两项区间均超过 1×（p50 1.028× [1.019, 1.052]，吞吐 1.031× [1.017, 1.055]）。C 在 V7 的 B=128 有双指标配对优势，V8 的同档 cuPQC 吞吐约持平（1.001× [0.995, 1.009]），P-384 ECDHE 仍主导墙钟。 [V3](v3_sm89_report.md#闭合批量与-tx) · [V4](v4_sm89_report.md#closed-batches) · [V6](v6_sm89_report.md#closed-batches) · [V7](v7_sm89_report.md#closed-batches) · [V8 逐轮数据](v8_sm89_cupqc_overlap.csv)
- **独立 Full。** 一期 `6972ac5` 的 B=128 是候选点，p50 区间跨 1×。二期首个交叉前移到 **B=64**。B=64 相对 CPU 的配对 p50/吞吐为 1.428×/1.328×，相对 Split 为 1.504×/1.380×。B=128 对 CPU 为 1.576×/1.384×，对 Split 为 1.611×/1.370×。两桶四项区间下界均超过 1×，p99 区间仍跨 1×。二期 X25519 占双分支 Event 时长之和的 83.3%–86.2%，与 ML-KEM 分支几乎完全重叠。其九组开放到达最高达标档均走 CPU。 [一期报告](https://github.com/pure-wei/hykem/blob/6972ac5/results/exp_full_gpu_sm89_report.md) · [二期报告与消融](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_report.md)

## 4. 开放到达与系统栈增益

V8 四方对照每格为 **最高 7/7 达标发压 → 成功吞吐（千请求/s） / p99（ms）**。该表的各路径可处于不同发压档，固定发压的配对延迟另列。裸路径为单 Eager 槽和固定组批，HyKEM 路径统一使用调度器、双槽位、Graph、同批重叠及 CPU 回退。 [V8 四方 CSV](v8_sm89_system_open_loop.csv) · [实验边界与 GPU 份额](v8_sm89_report.md#four-way-open-loop-system-comparison)

| 组 / 场景 | SLA | CPU | 裸 cuPQC | HyKEM + cuPQC | HyKEM + cuda_v2 |
|---|---:|---|---|---|---|
| A Steady | 1 ms | 72→72.42 / 0.50 | — | 56→56.08 / 0.46 | 72→72.41 / 0.48 |
| A Steady | 2 ms | 56→56.08 / 0.42 | 12→11.79 / 1.07 | 56→55.93 / 0.92 | 40→39.53 / 0.66 |
| A Steady | 5 ms | 88→88.00 / 0.99 | 12→11.80 / 1.07 | 56→55.97 / 0.99 | 56→56.05 / 0.91 |
| A Burst | 1 ms | 24→23.54 / 0.58 | — | — | 12→11.81 / 0.45 |
| A Burst | 2 ms | 24→23.53 / 0.53 | — | 40→40.19 / 1.52 | 40→40.14 / 1.58 |
| A Burst | 5 ms | 56→55.72 / 2.50 | 12→11.74 / 3.50 | 56→55.73 / 2.56 | 40→40.19 / 1.62 |
| B Steady | 1 ms | 62.55→62.32 / 0.63 | — | 62.55→62.24 / 0.62 | 62.55→62.25 / 0.61 |
| B Steady | 2 ms | 62.55→62.27 / 0.68 | 10.45→10.28 / 1.79 | 26.05→25.80 / 0.84 | 26.05→25.82 / 0.79 |
| B Steady | 5 ms | 62.55→62.26 / 0.60 | 10.45→10.29 / 1.71 | 36.5→36.75 / 1.16 | 46.9→46.89 / 1.20 |
| B Burst | 1 ms | 18.25→18.03 / 0.52 | — | 26.05→25.88 / 0.85 | 18.25→18.00 / 0.55 |
| B Burst | 2 ms | 26.05→25.89 / 1.00 | — | 26.05→25.90 / 1.26 | 26.05→25.90 / 1.19 |
| B Burst | 5 ms | 46.9→46.64 / 2.53 | 10.45→10.57 / 2.94 | 46.9→46.64 / 2.67 | 46.9→46.65 / 2.61 |

- 在各自相同发压下对比裸 cuPQC，Steady / 5 ms 的 HyKEM + cuPQC p99 加速为 A **3.058×**（12k/s）、B **2.541×**（10.45k/s），自研对应为 **3.171× / 3.414×**。最高发压改善同时计入 CPU 回退。对纯 CPU，A Burst / 2 ms 是本次局部优势区间，A/B Steady / 5 ms 则由纯 CPU 达到更高档位。 [同发压配对区间](v8_sm89_report.md#changes-relative-to-raw-cupqc-at-the-same-offered-rate) · [Fig 6](figures_sm89/fig6_system_stack_and_rtt.pdf)
- Load-Shift 与 Group C 见三方矩阵。V7 的 Load-Shift / 5 ms，A 的 CPU/自研/cuPQC 成功吞吐为 40.17/40.19/40.17 k/s，B 为 26.11/26.10/36.26 k/s，C 为 1.60/1.60/1.60 k/s。Group C 的三方 1/2 ms 均无三轮达标档，5 ms 的达标档 GPU 份额为零。 [V7 三组开放对照](v7_sm89_report.md#open-loop-sla) · [V8 三组逐轮 CSV](v8_sm89_cupqc_open_loop.csv)

### Group B 校准与 CPU 核预算

| 归档与条件 | 对照 → 候选 | 结果 |
|---|---|---|
| V4 Burst / 5 ms，4 核 | 复用 A 表 → B 组重校准 | 最高发压 26.05→36.50 k/s，达到同轮 CPU 档 |
| V4 Load-Shift / 2 ms，4 核 | 复用 A 表 → B 组重校准 | 最高发压 10.45→18.25 k/s，达到同轮 CPU 档 |
| V4 Burst / 2 ms，18.25k/s，4 核 | 复用 A 表 → B 组重校准 | p99 1.620→1.543 ms，GPU 份额 7.9%→15.2% |
| V4 → V5 Steady / 1 ms，4 核 | A/B/C 共享 CPU 快路径调度修正 | B 的 SLA 成功吞吐 10.20→62.49 k/s，V5 CPU 为 62.51 k/s，V5 GPU 份额为零 |
| V5 → V6 Steady / 5 ms，4 核 | 对 P-256 限制过窗接纳及 2 ms 规划视野 | 62.55k/s 归档达标从 2/3 到 3/3。V5 同机复跑也为 3/3 |
| V6 两核 vs 四核 | 各预算自身闭合估计 | B 自研 Graph 的配对点交叉由四核 B=128 移至两核 B=64 |
| V6 → V7 Steady / 2 ms，2 核 | SLA 25.28 k/s → 粒度 2、GPU 余量 1,000 µs | V7 复测在 36.5k/s 发压通过 9/9，成功 36.67–36.75 k/s，p99 0.919–1.060 ms，GPU 3.5%–6.0%。V6 CPU 为 36.68 k/s |
| V6 → V7 → V8 Steady / 1 ms，4 核 | 按公开截止与代价使用 CPU 快路径 | V6 归档 62.55k/s 为 2/3，V6 同机复跑与 V7 均 3/3。V8 两后端 7/7，0% GPU |

V6 两核的 Steady / 1、2、5 ms，CPU/SLA 成功吞吐依次为 25.29/25.28、36.68/25.28、25.28/36.75 k/s。四核对应 62.27/47.27、62.38/62.48、62.44/62.43 k/s。V7 四核 5 ms 高档仍有队列波动。固定发压的复跑用于区分调度效果和运行波动。 [V4 校准](v4_sm89_report.md#open-loop-migration) · [V5 CPU 派发消融](v5_ablation/group_b_cpu_dispatch.csv) · [V6 预算 CSV](v6_sm89_core_budgets.csv) · [V7 边界复测](v7_sm89_report.md#group-b-调度边界) · [Fig 3](figures_sm89/fig3_open_loop.pdf)

## 5. 完整 TLS 1.3 握手与链路 RTT

四核实验使用相同证书、密码套件及客户端验证。完整握手吞吐计入 exporter 和双向应用记录校验。V4 单线程推进异步 BIO 时，64 并发的 A/B/C 吞吐为原生的 32.6%/31.8%/44.2%。V5 改为四 worker 事件驱动后，SLA 路径在 64 并发达到同轮原生的 96.6%/97.8%/99.5%，服务器协商 p50 从 6.77/6.89/34.27 ms 降至 0.77/1.14/6.37 ms。C 在 V5 的 SLA 档位均走 CPU。 [V4 TLS](v4_sm89_tls_handshake.csv) · [V5 报告与 TLS 数据](v5_sm89_report.md#complete-tls-13-handshake) · [V6 三组 64/128/256 并发](v6_sm89_tls_handshake.csv) · [Fig 4](figures_sm89/fig4_tls_handshakes.pdf)

每格为 **握手/s / p50 ms / p99 ms**。A/B 使用 V8 同一次零延迟四方消融，C 使用 V8 三方归档。 [V8 四方 TLS](v8_sm89_system_tls.csv) · [V8 三方 TLS](v8_sm89_cupqc_tls.csv)

| 组 | 并发 | 原生 OpenSSL | 裸 cuPQC | HyKEM + cuPQC | HyKEM + cuda_v2 |
|---|---:|---|---|---|---|
| A | 64 | 10,261 / 4.25 / 6.42 | 8,361 / 5.10 / 8.83 | 9,230 / 4.53 / 7.71 | 9,318 / 4.39 / 7.06 |
| A | 128 | 9,646 / 8.73 / 13.58 | 9,044 / 8.63 / 14.84 | 9,451 / 9.04 / 13.45 | 9,163 / 8.87 / 13.61 |
| B | 64 | 10,026 / 4.51 / 7.05 | 6,791 / 6.45 / 11.33 | 9,379 / 4.77 / 6.87 | 9,151 / 4.83 / 7.32 |
| B | 128 | 9,782 / 8.78 / 12.73 | 7,307 / 10.12 / 19.08 | 9,514 / 9.43 / 12.87 | 9,254 / 9.61 / 14.63 |
| C | 64 | 1,881 / 27.60 / 41.04 | — | 1,954 / 25.12 / 35.74 | 1,890 / 25.50 / 40.26 |
| C | 128 | 1,912 / 54.61 / 71.22 | — | 1,897 / 52.96 / 75.71 | 1,979 / 52.40 / 70.15 |

在 B/128，同一 cuPQC 后端加入 HyKEM 后，吞吐配对加速 **1.260× [1.130, 1.382]**，p99 加速 **1.426× [1.116, 1.783]**。自研系统对裸路径为 **1.241× [1.122, 1.324]** / **1.371× [1.098, 1.597]**。A/128 同库吞吐为 1.063× [1.007, 1.189]，p99 区间跨 1×。B/128 裸 cuPQC 的 GPU 份额为 100%，两条 HyKEM 路径分别为 23.8%/21.3%。C 两个后端标签所选实际 GPU 份额均为零。 [系统 TLS 效应量](v8_sm89_report.md#full-tls-with-raw-cupqc-control) · [完整三方 CSV](v8_sm89_cupqc_tls.csv)

下面为独立的 RTT 实验，128 并发，五轮交错。每格为 **握手/s / p50 ms / p99 ms / 服务器协商占实测端到端 / 进程 CPU µs/握手**。服务器阶段从收到 ClientHello 到发出 ServerHello，含排队与处理。每飞行送达延迟为 RTT/2，三个握手飞行在 1/10 ms RTT 下分别累计配置延迟 1.5/15 ms。RTT 模型使用按连接定时投递的内存 BIO。 [RTT 原始 CSV](v8_sm89_tls_rtt.csv) · [协商绝对耗时与名义 RTT 分母](v8_sm89_report.md#full-tls-with-per-connection-link-delay)

| 组 | 配置 RTT | 原生 OpenSSL | HyKEM + cuPQC | HyKEM + cuda_v2 |
|---|---:|---|---|---|
| A | 0 ms | 10,196 / 8.63 / 12.07 / 0.82% / 403 | 9,444 / 9.17 / 13.18 / 17.09% / 434 | 9,486 / 9.22 / 13.59 / 16.54% / 438 |
| A | 1 ms | 9,131 / 11.08 / 17.40 / 0.63% / 433 | 9,727 / 11.25 / 13.76 / 4.94% / 416 | 9,674 / 11.43 / 13.23 / 6.84% / 422 |
| A | 10 ms | 5,907 / 18.55 / 21.74 / 0.37% / 428 | 5,625 / 19.03 / 22.26 / 3.56% / 463 | 5,680 / 18.98 / 22.35 / 4.33% / 464 |
| B | 0 ms | 9,790 / 8.89 / 12.89 / 0.88% / 417 | 9,540 / 9.31 / 13.15 / 17.14% / 437 | 9,550 / 9.36 / 13.13 / 17.37% / 441 |
| B | 1 ms | 9,986 / 11.31 / 12.78 / 0.64% / 413 | 9,191 / 12.13 / 13.64 / 6.12% / 438 | 9,598 / 11.92 / 14.04 / 5.79% / 432 |
| B | 10 ms | 5,658 / 19.00 / 24.44 / 0.40% / 462 | 5,597 / 19.21 / 22.49 / 4.23% / 478 | 5,569 / 19.11 / 22.36 / 3.85% / 482 |

## 6. 待 RTX 5090 实机填入的两项

| 实验 | sm_89 归档证据 | sm_120 论文占位 |
|---|---|---|
| **原生 Linux RTX 5090 主结果表** | 上述 `sm_89` 实测与独立全卸载对照。目标架构目前有自研核编译/静态审计记录 | **待实测。** 固定物理核重校准三组代价表，采集资源、闭合、开放到达、TLS、共存及 RTT 的配对主表。Fig 5–6 依赖支持 `sm_120` 的 cuPQC-PK SDK 通过设备门禁。 |
| **真实 Nsight Compute 硬件计数器** | WSL2 记录 `ERR_NVGPUCTRPERM`，阶段来自 Event，资源来自 cuobjdump | **待实测。** 使用 `--require-ncu` 保存实际 SM/DRAM 吞吐、L2 命中率、每线程寄存器、占用率和主要 stall 计数。 |

复现环境、物理核选择和开启计数器的命令见迁移手册。归档保留 `sm_89` 主表，5090 的数据以新架构标签保存。 [迁移手册](../docs/RTX5090_MIGRATION.md) · [自动化套件](../scripts/run_arch_suite.py) · [Fig 1–6 文件与 CSV 索引](../README.md#论文图表与原始数据)

## 按版本追溯

| 版本 | 实验提交 | 报告及论文定位 |
|---|---|---|
| V1 | `2f836a8` | [异步基线、四路径与 Keccak 画像](v1_sm89_report.md) |
| V2 | `3f072e2` | [融合核、合并传输、SoA/AoSoA 消融](v2_sm89_report.md) |
| V3 | `bb571ff` | [Tx 归因、双槽 SLA 与开放到达](v3_sm89_report.md) |
| V4 | `35459d3` | [三组迁移、校准、完整异步 TLS](v4_sm89_report.md) |
| V5 | `11e83a9` | [四核事件循环及 CPU 快路径](v5_sm89_report.md) |
| V6 | `bd5fe67` | [统计时序、静态审计、2/4 核消融与 Fig 1–4](v6_sm89_report.md) |
| V7 | `c1d72cd` | [cuPQC 0.6.0 独立资源与同口径三方对照](v7_sm89_report.md) |
| V8 | `d1d2dc2` | [紧凑工作区、多流、裸 cuPQC、RTT 与 Fig 5–6](v8_sm89_report.md) |
| Full-Offload I / II | `6972ac5` / `9b20f74` | [一期](https://github.com/pure-wei/hykem/blob/6972ac5/results/exp_full_gpu_sm89_report.md) · [二期](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_report.md) |

[开发日志与保留/回退决定](kernel_ledger.md)

## V9 设计空间探索（标量 vs AVX2、反向拆分与 TLS Amdahl 边界）

| 论文章节 | 可引用结论 | 直接数据 |
|---|---|---|
| AVX2 与 CPU 服务时间 | B=128 的 ML-KEM-768 从 846.8 降到 200.4 µs（4.23×）。X25519 服务占比从 55.7% 升至 81.3%。 | [标量](exp_reverse_split/tier1_scalar_cpu.csv) · [同测次 AVX2](exp_reverse_split/tier4_closed_overlap.csv) |
| 闭合批量五档对照 | 反向拆分对 AVX2 CPU 的配对交叉点为 B=64，达到 501.4 µs 和 124.13k 请求/s，p50 加速 1.528×。B=128 为 587.9 µs 和 213.74k 请求/s，p50 加速 2.470× [1.812, 2.484]，X25519 kernel 为 348.9 µs。全卸载使用独立实验的绝对值。 | [二期逐轮](exp_reverse_split/tier4_v2_closed_overlap.csv) · [五档表](v9_sm89_report.md#2-五档闭合消融) |
| 开放到达与回退 | 5 ms 下反向的 Steady、Burst、Load-Shift 最高达标发压分别为 88、72、72k/s，均超过同次纯 CPU。Steady 与正向同为 88k/s，Burst、Load-Shift 的反向成功 GPU 份额为 58.7%、61.4%。反向在 1/2 ms 走 CPU，正式矩阵 7/9 个最高达标档达到或超过纯 CPU。 | [开放九组](exp_reverse_split/tier4_v2_open_loop.csv) · [零卸载复跑](exp_reverse_split/step4_cpu_fallback_recheck.csv) |
| 完整异步 TLS | 128 并发、0/1 ms 模拟 RTT 下，原生服务端协商占比为 0.818% / 0.597%。固定其他成本时，Amdahl 情景估算为 1.0049× / 1.0036×。反向相对原生的配对吞吐为 1.013× / 1.000×，配对 p99 比为 0.942× / 0.940×。正式四档均走反向 CPU 回退（GPU 份额 0.0%）。 | [TLS 逐轮](exp_reverse_split/tier4_v3_tls_handshake.csv) · [TLS 区间及方法](exp_reverse_split/report_tls_sm89.md) |

四核 Release CUDA/cuPQC 的主线回归为 16/16。早先在 GPU 正确性用例中，128 并发的两个槽位各完成 64 条握手。RTX 5090 的后续 V9 复验需单独校准和验证反向卸载边界。 [V9 完整报告](v9_sm89_report.md) · [三期门禁](exp_reverse_split/tier4_v3_tls_ctest.log) · [5090 迁移](../docs/RTX5090_MIGRATION.md)

V9 论文图表给出标量/AVX2 阶段画像、五档闭合对照、5 ms SLA 开放到达和完整 TLS 的 0/1 ms Amdahl 边界。 [Fig 7](figures_sm89/fig7_v9_scalar_avx2_reverse_split.pdf) · [Fig 8](figures_sm89/fig8_v9_open_loop_5ms_and_tls.pdf) · [LaTeX 数表](tables/table_v9_ablation.tex)

## 2026-12-15 · V10 追加对照与引用边界

[对照报告](v10_sm89_report.md) · [六面板图](v10_sm89/controls.pdf) · [对照总表](v10_sm89/controls.csv) · [配对区间](v10_sm89/paired.csv) · [发压逐档通过次数](v10_sm89/boundaries.csv)

| 论文问题 | 本机可引用证据 | 适用范围 |
|---|---|---|
| 更强 CPU 是否改变最优拆分 | B=64 的 CPU MB8、正向 MB8 和反向 p50 为 351.1、312.5 和 507.9 µs | AVX-512 IFMA 八路 CPU 仅在闭合中使用 |
| 系统层能否改善固定 GPU 调用 | B 组 128 并发，SLA 相对串行 cuPQC 握手吞吐 1.076× [1.011, 1.142]，相对原生为 0.941× [0.904, 0.959] | 同后端消融，不能代称外部论文实现 |
| 反向拆分何时有用 | A 组 5 ms、Steady 88k/s、10 s × 7，反向 7/7，成功吞吐 87.80k/s，CPU、正向均 0/7 | 原 OpenSSL X25519 基线。同一窗口长度 Load-Shift 72k/s 三路均 0/7 |
| TLS 实际是否卸载 | A 组 512 并发、0 ms 模拟 RTT，默认反向 GPU 请求占比中位数 26.46%，吞吐比原生 0.985× | TCP 回环与内存 BIO 分表，无稳定全面加速证据 |
| 动态双向是否适合默认开启 | 稳态 92k/s 七轮短测均通过，负载切换下仍弱于固定反向 | 仅为实验选项。不得引用 92k/s 为长时稳定容量 |

### 论文表 6 补测 · 六路 TCP 回环

同一 OpenSSL 4.1.0 客户端新增 BoringSSL 和 AWS-LC 服务端。表 6 使用[单独轮转的六路测量](v10_sm89_report.md#论文表-6-补测--更换-tls-服务端)，原四路结果仍在 tcp.csv。128 并发反向相对 AWS-LC 的配对吞吐比为 1.068 [1.027, 1.089]，但仅卸载 99/7,168 次，BoringSSL 的 p99 更低。512 并发对三套库均未观察到稳定吞吐优势。[原始记录](v10_sm89/tcp_external.csv) · [文献数据出处](../reports/hykem_external_comparisons.md)

## 2026-12-16 · V11 系统证据补充

[报告与置信区间](v11_sm89_report.md) · [方法和原始文件](v11_sm89/README.md)。Group A，WSL2，七轮同轨迹配对。原 V1–V10 表格保持原测次口径。

| 研究问题 | 可引用结果 | 适用范围 |
|---|---|---|
| 队头阻塞 | [Load-Shift 72k/s](v11_sm89/hol_Load-Shift_72000.csv) 自适应剪枝与余量保护相对 FIFO 有效吞吐 4.155× [4.137, 4.184] | 四核 10 s，按期率 97.33%，0/7 达标 |
| 核时节省 | [双核 Burst](v11_sm89/budget_Burst_2c.csv) 匹配吞吐时反向比普通 CPU 节省 16.8% [15.4%, 17.2%]，MB8 节省 57.7% | 28k/s 短窗口，线程核时，非硬件周期 |
| 完整握手 | [四核 512 并发](v11_sm89/tls_4c.csv) 反向卸载份额 24.22%，相对同 Provider 普通 CPU 吞吐比 0.980 [0.918, 1.041] | 含同机客户端，不能宣称 GPU 显著加速 |
| 计时控制 | [独立空闲对照](v11_sm89/warm1024/jitter_samples.csv) 预热 1,024 批后 B=128 反向核七轮均值 319.0–326.4 µs | 只描述热态，未锁频，不追溯断言历史根因 |

### 论文第 9 页数据对应关系

[论文 PDF](../面向高并发服务的TLS%201.3混合密钥协商异构加速.pdf#page=9) 的表 7 对应 [hol_summary.csv](v11_sm89/hol_summary.csv) 中 Load-Shift 六路全窗统计。正文的高峰段另取 [hol_peak.csv](v11_sm89/hol_peak.csv)。表 8 对应 [budget_common.csv](v11_sm89/budget_common.csv) 中 Burst 的共同发压点。第 4.9 节的握手比值在 [tls_paired.csv](v11_sm89/tls_paired.csv) 中以同一异步提供器的 `cpu_avx2_mt` 为参考。第 4.2 节的预热对照使用 [1,024 批独立实验](v11_sm89/warm1024/jitter_paired.csv)，保留表 2 原测次。
