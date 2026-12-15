# HyKEM V9 · Group A 设计空间归档（sm_89）

V9 将 [Group A 标量与反向拆分](exp_reverse_split/report_sm89.md) 和 [完整异步 TLS](exp_reverse_split/report_tls_sm89.md) 合入主线。标量、拆分与 TLS 测次归档于实验提交 `16bd3eb`，Tier 5 引用全卸载分支的独立测次。环境为 RTX 4070 Ti SUPER（sm_89）、Ryzen 7 9700X、WSL2、CUDA 12.8.1、OpenSSL 4.1.0、liboqs 0.16.0，固定四个物理核 `taskset -c 0,2,4,6`。合并后的 Release CUDA/cuPQC 构建通过，固定四核 CTest 16/16。性能数据沿用已归档的测次。

## 1. 标量与 AVX2 的瓶颈变化

B=128 时，liboqs ML-KEM-768 的 CPU 服务阶段从标量 **846.8 µs** 降至 AVX2 的 **200.4 µs（4.23×）**。X25519 在 CPU 分段服务时间之和中的中位占比由 **55.7%** 升至 **81.3%**。两条路径共用 OpenSSL X25519 和 HKDF。这组数据说明 AVX2 降低了 ML-KEM 的服务成本，并扩大了 X25519 在 CPU 路径中的相对占比。 [标量逐轮](exp_reverse_split/tier1_scalar_cpu.csv) · [同测次 AVX2 对照](exp_reverse_split/tier4_closed_overlap.csv)

## 2. 五档闭合消融

表内批 p50 为各档七轮中位数，单位 µs。Tier 2–4 来自二期同轮配对。标量和全卸载来自各自归档，其绝对值用于描述性比较。 [标量](exp_reverse_split/tier1_scalar_cpu.csv) · [二期闭合](exp_reverse_split/tier4_v2_closed_overlap.csv) · [独立全卸载逐轮](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_overlap.csv)

| Tier | X25519 / ML-KEM-768 | B=16 | B=32 | B=64 | B=128 | B=128 请求/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | CPU / 标量 CPU | 345.7 | 593.9 | 1119.8 | 2182.1 | 58,039 |
| 2 | CPU / AVX2 CPU | 261.3 | 425.9 | 766.2 | 1446.8 | 86,385 |
| 3 | CPU / GPU（正向） | 336.9 | 511.8 | 814.8 | 1454.4 | 85,500 |
| 4 | GPU / AVX2 CPU（反向） | 394.0 | 436.8 | 501.4 | 587.9 | 213,740 |
| 5 | GPU / GPU（全卸载） | 460.1 | 601.1 | 549.8 | 977.5 | 112,087 |

反向拆分对 AVX2 CPU 的配对交叉点为 **B=64**，批 p50 为 **501.4 µs**，吞吐为 **124.13k 请求/s**，p50 加速 **1.528× [1.496, 1.605]**。B=128 达 **587.9 µs / 213.74k 请求/s**，p50 加速 **2.470× [1.812, 2.484]**。反向对正向的交叉点为 **B=32**，两处交叉均要求 p50 与吞吐比的轮级 bootstrap 95% CI 下界大于 1×。 [闭合配对和置信区间](exp_reverse_split/report_sm89.md#3-hkdf-消融与闭合交叉点)

B=128 的反向 `kernel_us` 轮均值中位数从一期 **702.9 µs** 降到二期 **348.9 µs**。四核并行 HKDF 收尾在 B=64 使配对批 p50 增加 **3.38%**，在 B=128 使 p50 降低 **4.44%**、p99 增加 **5.69%**。闭合和开放到达保留内联收尾。 [一期闭合](exp_reverse_split/tier4_closed_overlap.csv) · [二期闭合](exp_reverse_split/tier4_v2_closed_overlap.csv) · [HKDF 配对消融](exp_reverse_split/step3_hkdf_ablation.csv)

## 3. 九组开放到达

每个单元格依次为 最高三轮均达标发压、成功吞吐（两者单位为千请求/s）、p99（ms）和成功 GPU 份额。各列在各自最高达标档取逐轮中位数。三路使用相同到达轨迹。反向最小批量为 48，GPU 预算预留 2,000 µs。 [逐轮 CSV](exp_reverse_split/tier4_v2_open_loop.csv) · [反向代价表](../configs/cost_model_sm89_reverse.yaml)

| 场景 | SLA | 纯 CPU | 正向拆分 | 反向拆分 |
|---|---:|---|---|---|
| Steady | 1 ms | 72 / 73.00 / 0.706 / 0.0% | 56 / 56.06 / 0.550 / 0.0% | 72 / 72.90 / 0.775 / 0.0% |
| Steady | 2 ms | 72 / 72.88 / 0.665 / 0.0% | 72 / 72.91 / 0.820 / 37.1% | 72 / 72.91 / 0.668 / 0.0% |
| Steady | 5 ms | 72 / 73.01 / 0.744 / 0.0% | 88 / 86.72 / 1.976 / 18.0% | 88 / 87.57 / 1.170 / 5.7% |
| Burst | 1 ms | 24 / 23.73 / 0.716 / 0.0% | 24 / 23.73 / 0.585 / 0.0% | 24 / 23.73 / 0.529 / 0.0% |
| Burst | 2 ms | 40 / 40.17 / 1.591 / 0.0% | 24 / 23.74 / 0.763 / 30.1% | 24 / 23.72 / 0.703 / 0.0% |
| Burst | 5 ms | 56 / 55.73 / 2.873 / 0.0% | 56 / 55.75 / 2.866 / 9.6% | 72 / 72.34 / 1.327 / 58.7% |
| Load-Shift | 1 ms | 24 / 23.85 / 0.577 / 0.0% | 24 / 23.84 / 0.584 / 0.0% | 12 / 11.82 / 0.497 / 0.0% |
| Load-Shift | 2 ms | 24 / 23.85 / 0.523 / 0.0% | 24 / 23.85 / 0.987 / 18.6% | 24 / 23.85 / 0.595 / 0.0% |
| Load-Shift | 5 ms | 40 / 40.18 / 1.763 / 0.0% | 40 / 40.17 / 1.878 / 5.4% | 72 / 72.23 / 1.754 / 61.4% |

5 ms 下三类负载均超过纯 CPU 的最高达标发压。Steady 与正向同为 **88k/s**，反向的成功吞吐更高、p99 更低。Burst 和 Load-Shift 的反向最高达标发压均为 **72k/s**，成功 GPU 份额分别为 **58.7%** 与 **61.4%**。1/2 ms 的反向采用 CPU 快路径，其中 Burst / 2 ms 和 Load-Shift / 1 ms 的正式最高达标档低于同日纯 CPU，独立复跑分别反转和持平。 [同发压数据](exp_reverse_split/tier4_v2_open_loop.csv) · [零卸载复跑](exp_reverse_split/step4_cpu_fallback_recheck.csv)

每个调度器实例配置一种 GPU 拆分方向，再按公开队列状态和剩余预算在该方向与 CPU 之间派发。短批量或紧 SLA 优先走 CPU。正向适用于预计能在预算内完成的 ML-KEM 批。反向适用于 X25519 占比较高、已凑齐的大批 Group A 请求。 [调度器](../src/scheduler/hybrid_scheduler.cpp)

## 4. 完整异步 TLS 1.3 与 Amdahl 边界

独立正确性用例在 128 并发中验证了两个反向 GPU 槽位各完成 64 条握手。正式 64/128 并发 × 0/1 ms 模拟 RTT 的反向请求全部走 CPU 回退，成功 GPU 份额为 **0.0%**。服务端 Provider 交付原始混合秘密，由 OpenSSL 执行 TLS 密钥派生。 [三期用例与压力回归](exp_reverse_split/tier4_v3_tls_ctest.log)

下表为正式 128 并发的结果。Amdahl 情景用原生每连接服务端协商墙时占比的中位数 `f`，假设整段协商取得闭合批的 2.470× 加速，且其他耗时和调度不变，计算 `1 / (1 − f + f / 2.470)`。这是该固定条件下的单连接时延估算。 [逐轮 TLS CSV](exp_reverse_split/tier4_v3_tls_handshake.csv) · [三期方法与四档对比](exp_reverse_split/report_tls_sm89.md)

| 模拟 RTT | 原生协商占比 | Amdahl 情景 | 正向 GPU 份额 | 反向 / 原生吞吐比 [95% CI] | 反向 / 原生 p99 比 [95% CI] |
|---:|---:|---:|---:|---|---|
| 0 ms | 0.818% | 1.0049× | 16.2% | 1.013× [0.969, 1.044] | 0.942× [0.917, 0.987] |
| 1 ms | 0.597% | 1.0036× | 8.8% | 1.000× [0.924, 1.016] | 0.940× [0.881, 1.106] |

两个吞吐区间均包含 1×。0 ms 的 p99 比区间低于 1×，1 ms 的点估计低于 1×且区间包含 1×。这些对比衡量 CPU 回退的完整握手表现，实际反向 GPU 命中时的 TLS 收益留待后续复验。

### 原始数据索引

| 数据 | 文件 |
|---|---|
| 标量 CPU 与同测次 AVX2 阶段 | [tier1_scalar_cpu.csv](exp_reverse_split/tier1_scalar_cpu.csv) · [tier4_closed_overlap.csv](exp_reverse_split/tier4_closed_overlap.csv) |
| 五档表的二期 CPU、正向及反向 | [tier4_v2_closed_overlap.csv](exp_reverse_split/tier4_v2_closed_overlap.csv) |
| 五档表的独立全卸载 | [exp_full_gpu_v2_sm89_overlap.csv（9b20f74）](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_overlap.csv) |
| 九组开放到达 | [tier4_v2_open_loop.csv](exp_reverse_split/tier4_v2_open_loop.csv) |
| 反向完整 TLS | [tier4_v3_tls_handshake.csv](exp_reverse_split/tier4_v3_tls_handshake.csv) |
| HKDF 消融 | [闭合](exp_reverse_split/step3_hkdf_ablation.csv) · [完整 TLS](exp_reverse_split/tier4_v3_tls_hkdf_ablation.csv) · [TLS 独立复跑](exp_reverse_split/tier4_v3_tls_hkdf_recheck.csv) |

### V9 论文图表

Fig 7 左侧用一期同测次 CPU 数据画标量与 AVX2 的阶段占比，右侧用二期同轮 CPU、正向和反向数据画闭合对照。Tier 5 使用独立分支 `9b20f74:results/exp_full_gpu_v2_sm89_overlap.csv` 的逐字节副本，便于离线重画。Fig 8 使用最高三轮均达标发压，并列展示 128 并发的完整 TLS 吞吐和 p99，Amdahl 注释使用原生服务端协商占比。 [Fig 7](figures_sm89/fig7_v9_scalar_avx2_reverse_split.pdf) · [Fig 8](figures_sm89/fig8_v9_open_loop_5ms_and_tls.pdf) · [LaTeX 数表](tables/table_v9_ablation.tex) · [Tier 5 原始 CSV 副本](exp_reverse_split/tier5_full_offload.csv)

## 2026-12-15 · 补充对照

补入 AVX-512 IFMA 强基线后，反向拆分对 CPU MB8 在七个桶的 p50 均落后。Load-Shift 72k/s 平均发压的中段为 165.6k/s，10 s 长测三条路径各 0/7 通过。本文的 2.470× 和三轮最高发压均限于原 CPU 实现与测量窗口。 [V10 方法与数据](v10_sm89_report.md)

### 2026-12-16 · V11 补充

反向拆分在双核突发下与 MB8 和普通 CPU 同轮比较。最高 7/7 格点为 64k/s，仅代表短窗。 [原始 CSV](v11_sm89/budget_Burst_2c.csv) · [V11 方法与区间](v11_sm89_report.md)
