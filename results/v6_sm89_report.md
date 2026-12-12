# HyKEM V6 · sm_89

GPU **NVIDIA GeForce RTX 4070 Ti SUPER**, driver 621.01, four physical CPU cores `0,2,4,6`. Source `11e83a9` and the measured working tree. Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.
Server certificate PEM SHA-256 `eb4ca8ce24f86b02ee02b8eb3496491d5058444362dbd8817a3dd44857a7b8a7`.
CTest and 20 repeated scheduler/TLS stress runs completed before timing.
[Environment](v6_sm89_env.json) · [CTest](v6_sm89_ctest.log) · [Stress CTest](v6_sm89_stress_ctest.log) · [Device resources](v6_sm89_cuda_resources.log)

## V6 本机验证结论

本机为 RTX 4070 Ti SUPER / `sm_89`，四核固定 `0,2,4,6`，CUDA 12.6。12 月 5 日执行整条实机流水线。12 月 6 日按最终策略复跑全部三组开放到达、三组 TLS、两核 B 组 Steady 和正式时序。闭合批量和 CUDA Event 保留 12 月 5 日的采集，因为闭合路径绕过调度器，GPU 实现未变。

- **时序**。12 个面板各采样 200,000 次，每类 100,000 次。原始样本及 pooled p99/p95/p90 上尾裁剪均在 50k、100k、150k、200k 样本点报告 Welch t。最大峰值为 **2.263**，正式门禁通过。趋势门槛要求四点同号、逐点增长至少 0.25 且末点绝对值至少 3。秘密拼接/HKDF 使用固定与随机秘密。公钥验证以固定和随机的合法公钥为输入。调度器测生产 GPU 准入计算，固定每对的公开状态并改变无关秘密，同时检查路由结果相同。未检出统计显著时序差异不等于形式化侧信道证明。[统计 JSON](v6_dudect_sm89.json) · [Reparaz 等人（2017）](https://past.date-conference.com/proceedings-archive/2017/pdf/0786.pdf)
- **静态门禁**。16 个 rank/布局/阶段变体未检出 LDL/STL 或 PTX 局部内存访问，栈和本地内存均为零。目标范围内的 V5/V6 原生 SASS 逐字节相同。公开拒绝采样、常量表索引和槽位退出路径的来源逐项列在审计报告中。设备或上下文不可恢复时的 host 清理和 device 清零分别记录。[CUDA 静态审计](v6_constant_time_audit.md)
- **正确性与计数器**。构建通过，CTest 12/12，调度器/TLS 压力测试 20/20。WSL 的 `ERR_NVGPUCTRPERM` 阻止实际 NCU 计数器采集，三组均保留 CUDA Event 数据。`sm_120` UUID 识别路径与 2/4/8 嵌套物理核选择已验证，5090 实机待验证。[CTest](v6_sm89_ctest.log) · [压力测试](v6_sm89_stress_ctest.log) · [NCU 记录](v6_sm89_group_b_ncu.md) · [迁移手册](../docs/RTX5090_MIGRATION.md)

### Group B Steady 固定四核队列消融

V5 用组批等待窗口同时判断已就绪批次能否派发。过窗后仍满足 SLA 的满批会落到 CPU。回归在 V5 失败，V6 允许空闲 GPU 处理一批已就绪请求，并继续执行原成本比较。取消过窗后的批量和 GPU 并发约束，使 5 ms 档的卸载率达到 67%–76%，但只通过一轮。P-256 的 `p256_planning_sla_us 2000` 限制 GPU 规划视野，并启用空闲 GPU 接纳一批已就绪请求。实际请求 SLA 仍为 1/2/5 ms，队列增长门槛仍为 12。

以下各轮使用相同的 62.55k/s 到达档和种子。V5 归档和同机复跑本身也有波动。原 V6 全矩阵中，纯 CPU 在此发压同样超时，因此该组数据无法只归因于 GPU 调度。

| 5 ms 变体 | 达标轮数 | p99（µs） | 队列增长 |
|---|---:|---:|---:|
| [V5 归档](v5_sm89_open_loop.csv) | 2/3 | 942.6 / 1547.6 / 1067.7 | -3.7 / 20.5 / 7.5 |
| [V5 同机复跑](v6_ablation/b_v5_same_host_steady.csv) | 3/3 | 1374.5 / 1481.4 / 1950.5 | -2.3 / -10.4 / -1.1 |
| [过窗不限量](v6_ablation/b_unbounded_late_gpu.csv) | 1/3 | 2718.8 / 3439.9 / 3336.9 | 11.7 / 25.1 / 63.4 |
| [V6 限量，无规划上限，全矩阵](v6_ablation/b_pre_cap_matrix.csv) | 0/3 | 5344.9 / 5388.4 / 5367.7 | -4.0 / -29.1 / 8.8 |
| [V6 限量，无规划上限，后续 Steady](v6_ablation/b_v6_followup.csv) | 2/3 | 4314.7 / 1031.6 / 4096.2 | 71.9 / -4.2 / -137.9 |
| [2 ms 规划上限，三档发压消融](v6_ablation/b_cap_2000.csv) | 3/3 | 1294.0 / 1278.0 / 1108.2 | 8.6 / 8.7 / 8.0 |
| [2.5 ms 规划上限，三档发压消融](v6_ablation/b_cap_2500.csv) | 3/3 | 1590.7 / 1962.7 / 1719.9 | -5.8 / -20.5 / -34.1 |
| [2 ms 规划上限，最终全网格](v6_sm89_open_loop.csv) | 3/3 | 1287.5 / 1094.0 / 1255.5 | -12.5 / 2.1 / -29.7 |

| 最终全网格 SLA | 62.55k/s 达标轮数 | 三轮 p99（µs） | 三轮队列增长 |
|---|---:|---:|---:|
| 1 ms | 2/3 | 1114.7 / 982.4 / 642.3 | 10.1 / -0.5 / 5.3 |
| 2 ms | 3/3 | 1049.4 / 1723.7 / 1110.7 | -1.3 / -22.1 / -10.7 |
| 5 ms | 3/3 | 1287.5 / 1094.0 / 1255.5 | -12.5 / 2.1 / -29.7 |

早期候选将过窗补救作用于 A/C，在同机对照里，A 组 Steady / 5 ms、88k/s 的 p99 中位数从 1.24 ms 升至 4.02 ms。该广泛接纳变体已回退。最终 A/C 保持 V5 的派发规则并重跑全网格。V5 归档与 V6 重跑间仍有运行波动，不能据此确认 A/C 所有历史档位的性能非回归。[未限定候选的同机对照](v6_ablation/ac_matched_steady_burst_shift.csv) · [未限定候选的全矩阵](v6_ablation/ac_before_scope_matrix.csv)

### Group B 两核与四核

闭合交叉点要求同轮配对 Graph p50 和吞吐的中位比值同时优于 CPU。开放到达统计同一发压网格中全部三轮达标的最高档。四核沿用冻结的参考代价表，两核以自己的闭合采样表校准。

| 核数 | SLA | 闭合交叉 Batch | 纯 CPU 成功吞吐（k/s） | SLA 成功吞吐（k/s） | SLA p99（µs） | GPU 份额 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 ms | 64 | 25.29 | 25.28 | 543.45 | 0.00% |
| 2 | 2 ms | 64 | 36.68 | 25.28 | 433.00 | 0.00% |
| 2 | 5 ms | 64 | 25.28 | 36.75 | 1051.39 | 6.79% |
| 4 | 1 ms | 128 | 62.27 | 47.27 | 714.95 | 0.00% |
| 4 | 2 ms | 128 | 62.38 | 62.48 | 1110.71 | 51.30% |
| 4 | 5 ms | 128 | 62.44 | 62.43 | 1255.48 | 45.13% |

[原始开放到达 CSV](v6_sm89_open_loop.csv) · [预算对比 CSV](v6_sm89_core_budgets.csv) · [两核原始数据](v6_sm89_cores2/b_open_loop.csv)

## Default CUDA kernels

| k | Kernel | Registers/thread | Stack B | Local B | Shared B/block |
|---:|---|---:|---:|---:|---:|
| 3 | Hash | 38 | 0 | 0 | 0 |
| 3 | MatrixGen | 36 | 0 | 0 | 0 |
| 3 | NoiseDecode | 35 | 0 | 0 | 0 |
| 3 | NTT-Fused | 40 | 0 | 0 | 3584 |
| 4 | Hash | 38 | 0 | 0 | 0 |
| 4 | MatrixGen | 36 | 0 | 0 | 0 |
| 4 | NoiseDecode | 35 | 0 | 0 | 0 |
| 4 | NTT-Fused | 40 | 0 | 0 | 4608 |

Group A/B use ML-KEM-768. Group C uses ML-KEM-1024.

## Closed batches

Seven paired rounds per bucket. End-to-end p50 and p99 cover CPU ECDHE, GPU transport, KEM and cleanup. Speedup is the median of same-round ratios. A crossover requires both p50 and throughput to improve.

| Group | B | CPU p50/p99 µs | Graph p50/p99 µs | CPU/Graph k req/s | Graph p50/throughput speedup | Graph Tx/Tg/kernel µs |
|---|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | 1 | 37.1/83.2 | 93.7/757.9 | 24.7/7.1 | 0.394×/0.279× | 34.5/85.6/54.3 |
| X25519MLKEM768 | 4 | 138.2/249.4 | 195.1/773.6 | 25.8/16.6 | 0.678×/0.594× | 127.8/83.8/49.5 |
| X25519MLKEM768 | 8 | 183.8/333.3 | 259.2/906.8 | 40.4/24.6 | 0.709×/0.594× | 174.6/105.9/53.9 |
| X25519MLKEM768 | 16 | 281.9/487.2 | 371.8/958.4 | 51.2/37.3 | 0.776×/0.702× | 258.7/90.3/52.1 |
| X25519MLKEM768 | 32 | 493.7/653.8 | 545.7/984.0 | 65.0/54.7 | 0.857×/0.827× | 429.7/106.2/59.8 |
| X25519MLKEM768 | 64 | 928.0/1256.8 | 978.8/1429.3 | 66.8/62.6 | 0.955×/0.936× | 791.5/101.4/58.6 |
| X25519MLKEM768 | 128 | 1581.4/2171.9 | 1595.4/2122.3 | 78.1/77.4 | 0.992×/0.989× | 1340.3/287.6/189.0 |
| SecP256r1MLKEM768 | 1 | 44.1/79.1 | 95.7/925.2 | 21.3/6.5 | 0.458×/0.320× | 44.6/77.0/49.7 |
| SecP256r1MLKEM768 | 4 | 168.3/336.3 | 266.0/1191.4 | 21.0/12.3 | 0.665×/0.607× | 171.8/90.4/49.7 |
| SecP256r1MLKEM768 | 8 | 224.4/413.2 | 337.2/929.6 | 33.5/18.8 | 0.697×/0.589× | 226.3/123.2/59.6 |
| SecP256r1MLKEM768 | 16 | 357.1/567.7 | 421.2/923.4 | 43.2/33.5 | 0.828×/0.755× | 298.6/108.2/51.6 |
| SecP256r1MLKEM768 | 32 | 567.9/850.0 | 627.3/978.9 | 55.2/47.6 | 0.905×/0.853× | 478.0/97.5/51.5 |
| SecP256r1MLKEM768 | 64 | 990.4/1329.9 | 999.3/1440.1 | 62.3/61.4 | 0.998×/0.975× | 840.2/85.2/54.6 |
| SecP256r1MLKEM768 | 128 | 1855.4/2388.3 | 1774.4/2345.3 | 67.2/69.4 | 1.044×/1.038× | 1527.1/286.4/192.7 |
| SecP384r1MLKEM1024 | 1 | 826.0/1066.9 | 855.1/1340.8 | 1.2/1.1 | 0.980×/0.914× | 838.1/97.0/66.5 |
| SecP384r1MLKEM1024 | 4 | 1884.8/2550.6 | 1861.9/2730.9 | 2.1/2.0 | 0.966×/0.939× | 1859.2/107.1/72.4 |
| SecP384r1MLKEM1024 | 8 | 2181.5/3190.0 | 2183.2/3235.2 | 3.5/3.5 | 0.982×/0.981× | 2105.4/122.6/101.1 |
| SecP384r1MLKEM1024 | 16 | 4374.4/6026.8 | 4385.7/6102.5 | 3.5/3.5 | 0.982×/0.991× | 4337.4/128.7/108.9 |
| SecP384r1MLKEM1024 | 32 | 8399.2/10339.5 | 8459.2/10380.2 | 3.7/3.8 | 0.992×/1.004× | 8258.8/153.0/127.3 |
| SecP384r1MLKEM1024 | 64 | 16381.6/19565.4 | 16410.2/19716.4 | 3.9/3.8 | 0.999×/1.001× | 16300.9/387.3/277.2 |
| SecP384r1MLKEM1024 | 128 | 32848.5/36738.2 | 31902.3/36406.1 | 3.9/4.0 | 1.006×/1.002× | 31664.9/429.5/315.8 |

Confidence bounds use 20,000 bootstrap resamples of the seven paired rounds.

- X25519MLKEM768 first point-estimate crossover outside the measured matrix. First bucket with both paired 95% lower bounds above 1× none.
- SecP256r1MLKEM768 first point-estimate crossover B=128. First bucket with both paired 95% lower bounds above 1× B=128.
- SecP384r1MLKEM1024 first point-estimate crossover B=128. First bucket with both paired 95% lower bounds above 1× none.

[Closed CSV](v6_sm89_groups_overlap.csv) · [Group A profile](v6_sm89_group_a_ncu.md) · [Group B profile](v6_sm89_group_b_ncu.md) · [Group C profile](v6_sm89_group_c_ncu.md)

## Open-loop migration

A sustainable test point passes the pre-set success, p99, timeout and queue growth gates in all three repetitions. Each cell shows the highest sustainable offered rate / goodput in k req/s, then p99 in ms and median successful GPU share. Policies share each offered trace and the configured thresholds. Group A uses its original load grid. V6 reuses the measured V4 cost tables and the exact V4 arrival grids. [B arrivals](v6_sm89_group_b_open.conf) · [C arrivals](v6_sm89_group_c_open.conf)

| Group | Scenario | SLA ms | CPU | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | 72/73.05 · 0.522 · 0.0% | — | 72/72.96 · 0.504 · 0.0% |
| X25519MLKEM768 | Steady | 2 | 72/73.02 · 0.613 · 0.0% | 24/23.46 · 1.496 · 100.0% | 56/55.91 · 1.019 · 31.9% |
| X25519MLKEM768 | Steady | 5 | 88/87.66 · 0.769 · 0.0% | 40/39.45 · 1.542 · 100.0% | 56/56.09 · 1.007 · 34.0% |
| X25519MLKEM768 | Burst | 1 | 24/23.74 · 0.549 · 0.0% | — | 24/23.73 · 0.620 · 0.0% |
| X25519MLKEM768 | Burst | 2 | 40/40.19 · 1.695 · 0.0% | 12/11.68 · 1.477 · 100.0% | 40/40.19 · 1.663 · 9.6% |
| X25519MLKEM768 | Burst | 5 | 56/55.72 · 2.758 · 0.0% | 24/23.69 · 3.625 · 100.0% | 56/55.72 · 2.617 · 6.9% |
| X25519MLKEM768 | Load-Shift | 1 | 24/23.85 · 0.402 · 0.0% | — | 24/23.85 · 0.403 · 0.0% |
| X25519MLKEM768 | Load-Shift | 2 | 40/40.19 · 0.678 · 0.0% | 12/11.81 · 1.321 · 100.0% | 24/23.85 · 0.980 · 24.4% |
| X25519MLKEM768 | Load-Shift | 5 | 40/40.19 · 0.773 · 0.0% | 24/23.77 · 2.203 · 100.0% | 40/40.17 · 1.574 · 8.6% |
| SecP256r1MLKEM768 | Steady | 1 | 62.55/62.27 · 0.894 · 0.0% | 62.55/62.56 · 0.788 · 0.0% | 46.9/47.27 · 0.715 · 0.0% |
| SecP256r1MLKEM768 | Steady | 2 | 62.55/62.38 · 0.850 · 0.0% | 62.55/62.44 · 0.955 · 43.4% | 62.55/62.48 · 1.111 · 51.3% |
| SecP256r1MLKEM768 | Steady | 5 | 62.55/62.44 · 0.631 · 0.0% | 62.55/62.22 · 1.290 · 40.5% | 62.55/62.43 · 1.255 · 45.1% |
| SecP256r1MLKEM768 | Burst | 1 | 18.25/17.89 · 0.749 · 0.0% | 18.25/17.89 · 0.543 · 0.0% | 18.25/17.87 · 0.503 · 0.0% |
| SecP256r1MLKEM768 | Burst | 2 | 36.5/36.18 · 1.724 · 0.0% | 36.5/36.19 · 1.872 · 8.1% | 26.05/25.93 · 1.860 · 18.7% |
| SecP256r1MLKEM768 | Burst | 5 | 46.9/46.88 · 2.911 · 0.0% | 46.9/46.74 · 3.442 · 6.1% | 46.9/46.92 · 3.332 · 6.4% |
| SecP256r1MLKEM768 | Load-Shift | 1 | 26.05/26.10 · 0.514 · 0.0% | 18.25/18.01 · 0.499 · 0.0% | 26.05/26.10 · 0.486 · 0.0% |
| SecP256r1MLKEM768 | Load-Shift | 2 | 26.05/26.11 · 0.637 · 0.0% | 26.05/26.11 · 1.636 · 13.4% | 26.05/26.10 · 1.507 · 27.5% |
| SecP256r1MLKEM768 | Load-Shift | 5 | 36.5/36.28 · 1.821 · 0.0% | 36.5/36.24 · 4.062 · 1.7% | 36.5/36.25 · 1.948 · 2.8% |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | 2.25/2.16 · 4.341 · 0.0% | 3.15/3.22 · 4.736 · 0.0% | 2.25/2.15 · 4.576 · 0.0% |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 1.55/1.53 · 4.038 · 0.0% | 0.9/0.89 · 3.757 · 0.0% | 1.55/1.54 · 4.082 · 0.0% |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | 1.55/1.60 · 4.625 · 0.0% | 0.9/0.91 · 3.592 · 0.0% | 0.9/0.91 · 4.598 · 0.0% |

Effective GPU offload points had positive successful GPU share in all three passing rounds.
Values are tested offered rates in k req/s.

| Group | Scenario | SLA ms | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | — | — |
| X25519MLKEM768 | Steady | 2 | 12, 24 | 24, 40, 56 |
| X25519MLKEM768 | Steady | 5 | 12, 24, 40 | 24, 40, 56 |
| X25519MLKEM768 | Burst | 1 | — | — |
| X25519MLKEM768 | Burst | 2 | 12 | 12, 24, 40 |
| X25519MLKEM768 | Burst | 5 | 12, 24 | 12, 24, 40, 56 |
| X25519MLKEM768 | Load-Shift | 1 | — | — |
| X25519MLKEM768 | Load-Shift | 2 | 12 | 12, 24 |
| X25519MLKEM768 | Load-Shift | 5 | 12, 24 | 12, 24, 40 |
| SecP256r1MLKEM768 | Steady | 1 | — | — |
| SecP256r1MLKEM768 | Steady | 2 | 18.25, 26.05, 36.5, 46.9, 62.55 | 18.25, 26.05, 36.5, 46.9, 62.55 |
| SecP256r1MLKEM768 | Steady | 5 | 10.45, 18.25, 26.05, 36.5, 62.55 | 18.25, 26.05, 36.5, 46.9, 62.55 |
| SecP256r1MLKEM768 | Burst | 1 | — | — |
| SecP256r1MLKEM768 | Burst | 2 | 5.2, 10.45, 18.25, 26.05, 36.5 | 5.2, 18.25, 26.05 |
| SecP256r1MLKEM768 | Burst | 5 | 5.2, 10.45, 18.25, 26.05, 36.5, 46.9 | 5.2, 10.45, 18.25, 26.05, 36.5, 46.9 |
| SecP256r1MLKEM768 | Load-Shift | 1 | — | — |
| SecP256r1MLKEM768 | Load-Shift | 2 | 10.45, 26.05 | 10.45, 18.25, 26.05 |
| SecP256r1MLKEM768 | Load-Shift | 5 | 10.45, 18.25, 26.05, 36.5 | 5.2, 10.45, 18.25, 26.05, 36.5 |
| SecP384r1MLKEM1024 | Steady | 1 | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | — | — |
| SecP384r1MLKEM1024 | Burst | 1 | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | — | — |

[Open-loop CSV](v6_sm89_open_loop.csv) · [Group A costs](../configs/cost_model_sm89_group_a.yaml) · [Group B costs](../configs/cost_model_sm89_group_b.yaml) · [Group C costs](../configs/cost_model_sm89_group_c.yaml)

### V5 / V6 matched arrival grids

Highest sustainable offered rate / successful throughput in k requests/s, and p99 in µs. A dash means all tested points missed a gate in at least one round.

| Group | Scenario | SLA ms | V5 CPU | V5 SLA | V6 CPU | V6 SLA |
|---|---|---:|---:|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | 72/73.00 · 543 | 72/73.10 · 511 | 72/73.05 · 522 | 72/72.96 · 504 |
| X25519MLKEM768 | Steady | 2 | 88/87.60 · 646 | 88/87.64 · 904 | 72/73.02 · 613 | 56/55.91 · 1019 |
| X25519MLKEM768 | Steady | 5 | 72/73.04 · 400 | 88/87.59 · 809 | 88/87.66 · 769 | 56/56.09 · 1007 |
| X25519MLKEM768 | Burst | 1 | 24/23.74 · 823 | 24/23.73 · 516 | 24/23.74 · 549 | 24/23.73 · 620 |
| X25519MLKEM768 | Burst | 2 | 40/40.20 · 1567 | 40/40.18 · 1732 | 40/40.19 · 1695 | 40/40.19 · 1663 |
| X25519MLKEM768 | Burst | 5 | 56/55.75 · 2603 | 56/55.72 · 2524 | 56/55.72 · 2758 | 56/55.72 · 2617 |
| X25519MLKEM768 | Load-Shift | 1 | 24/23.82 · 388 | 40/40.10 · 567 | 24/23.85 · 402 | 24/23.85 · 403 |
| X25519MLKEM768 | Load-Shift | 2 | 40/40.19 · 646 | 40/40.18 · 1008 | 40/40.19 · 678 | 24/23.85 · 980 |
| X25519MLKEM768 | Load-Shift | 5 | 40/40.19 · 629 | 40/40.18 · 1179 | 40/40.19 · 773 | 40/40.17 · 1574 |
| SecP256r1MLKEM768 | Steady | 1 | 62.55/62.51 · 585 | 62.55/62.48 · 544 | 62.55/62.27 · 894 | 46.9/47.27 · 715 |
| SecP256r1MLKEM768 | Steady | 2 | 62.55/62.50 · 551 | 62.55/62.26 · 840 | 62.55/62.38 · 850 | 62.55/62.48 · 1111 |
| SecP256r1MLKEM768 | Steady | 5 | 62.55/62.52 · 566 | 46.9/47.11 · 827 | 62.55/62.44 · 631 | 62.55/62.43 · 1255 |
| SecP256r1MLKEM768 | Burst | 1 | 18.25/17.89 · 503 | 26.05/25.91 · 935 | 18.25/17.89 · 749 | 18.25/17.87 · 503 |
| SecP256r1MLKEM768 | Burst | 2 | 36.5/36.36 · 1646 | 36.5/36.39 · 1951 | 36.5/36.18 · 1724 | 26.05/25.93 · 1860 |
| SecP256r1MLKEM768 | Burst | 5 | 46.9/46.91 · 2700 | 46.9/46.90 · 2899 | 46.9/46.88 · 2911 | 46.9/46.92 · 3332 |
| SecP256r1MLKEM768 | Load-Shift | 1 | 26.05/26.11 · 638 | 26.05/26.11 · 592 | 26.05/26.10 · 514 | 26.05/26.10 · 486 |
| SecP256r1MLKEM768 | Load-Shift | 2 | 26.05/26.11 · 578 | 26.05/26.10 · 1703 | 26.05/26.11 · 637 | 26.05/26.10 · 1507 |
| SecP256r1MLKEM768 | Load-Shift | 5 | 26.05/26.12 · 512 | 36.5/36.27 · 1463 | 36.5/36.28 · 1821 | 36.5/36.25 · 1948 |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | 2.25/2.15 · 4615 | 2.25/2.14 · 4750 | 2.25/2.16 · 4341 | 2.25/2.15 · 4576 |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 0.9/0.89 · 3475 | 1.55/1.54 · 4178 | 1.55/1.53 · 4038 | 1.55/1.54 · 4082 |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | 1.55/1.60 · 4611 | 0.9/0.91 · 4128 | 1.55/1.60 · 4625 | 0.9/0.91 · 4598 |

## Complete TLS 1.3 handshake

Medians across five interleaved rounds. Four pinned workers run the same original certificate validation, exporter and application-record checks on all paths. Each async worker owns its paused OpenSSL jobs. Negotiation spans ClientHello through ServerHello and the percentage divides phase p50 by verified session p50. TLS uses a 5 ms soft KEM routing target and an independent 10 s failure timeout.

| Group | Concurrent | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs | Negotiation p50 µs (% of wall) | Scheduler CPU µs/handshake | GPU share |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | 64 | V5 native_openssl_tls | 10026 | 4350/6498/7923 | 410.7 | 35.5 | 67.4 (1.5%) | 0.0 | 0.0% |
| X25519MLKEM768 | 64 | V5 hykem_async_tls_fixed | 9160 | 4640/6829/7780 | 426.5 | 36.2 | 1738.4 (37.5%) | 58.2 | 100.0% |
| X25519MLKEM768 | 64 | V5 hykem_async_tls_sla | 9685 | 4440/6352/7014 | 428.0 | 36.2 | 772.4 (17.4%) | 59.5 | 18.8% |
| X25519MLKEM768 | 64 | native_openssl_tls | 9824 | 4513/6418/8053 | 419.2 | 36.4 | 69.3 (1.5%) | 0.0 | 0.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_fixed | 9155 | 4604/6469/7398 | 427.0 | 37.1 | 1573.7 (34.2%) | 58.6 | 100.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_sla | 9510 | 4631/6314/6739 | 430.4 | 37.5 | 1098.7 (23.7%) | 60.2 | 22.1% |
| X25519MLKEM768 | 128 | native_openssl_tls | 9685 | 9086/13679/15500 | 427.5 | 36.2 | 70.2 (0.8%) | 0.0 | 0.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_fixed | 9185 | 9401/12768/13976 | 433.1 | 36.7 | 2203.4 (23.4%) | 58.1 | 100.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_sla | 9331 | 9582/12836/13511 | 439.5 | 36.8 | 1521.0 (15.9%) | 62.4 | 21.9% |
| X25519MLKEM768 | 256 | native_openssl_tls | 9753 | 17807/24644/25540 | 424.6 | 35.8 | 68.7 (0.4%) | 0.0 | 0.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_fixed | 9474 | 18671/24952/26612 | 432.7 | 36.2 | 2463.2 (13.2%) | 56.0 | 100.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_sla | 9253 | 18395/24528/26720 | 432.1 | 36.4 | 1853.7 (10.1%) | 56.6 | 10.7% |
| SecP256r1MLKEM768 | 64 | V5 native_openssl_tls | 9958 | 4538/6205/6735 | 432.7 | 35.6 | 73.2 (1.6%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 64 | V5 hykem_async_tls_fixed | 8550 | 4960/7182/8390 | 449.7 | 36.5 | 1823.8 (36.8%) | 71.2 | 100.0% |
| SecP256r1MLKEM768 | 64 | V5 hykem_async_tls_sla | 9739 | 4556/6124/6554 | 435.4 | 36.5 | 1137.4 (25.0%) | 68.5 | 22.9% |
| SecP256r1MLKEM768 | 64 | native_openssl_tls | 8677 | 4784/7960/8911 | 450.8 | 36.2 | 74.4 (1.6%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_fixed | 8095 | 5177/8229/8996 | 458.8 | 37.0 | 1876.6 (36.2%) | 73.1 | 100.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_sla | 9341 | 4593/6601/7366 | 443.5 | 37.0 | 970.7 (21.1%) | 67.6 | 15.6% |
| SecP256r1MLKEM768 | 128 | native_openssl_tls | 8986 | 9643/15795/17105 | 465.9 | 36.4 | 77.4 (0.8%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_fixed | 8744 | 10197/13651/14664 | 454.3 | 36.9 | 2286.6 (22.4%) | 71.0 | 100.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_sla | 9026 | 9512/12826/13731 | 449.6 | 37.1 | 1578.6 (16.6%) | 68.7 | 21.3% |
| SecP256r1MLKEM768 | 256 | native_openssl_tls | 8734 | 18821/28416/30510 | 452.8 | 36.1 | 76.0 (0.4%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_fixed | 8436 | 20923/27003/28851 | 463.5 | 36.9 | 2605.2 (12.5%) | 70.3 | 100.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_sla | 9491 | 18743/24716/26162 | 445.6 | 36.7 | 2187.1 (11.7%) | 64.8 | 13.1% |
| SecP384r1MLKEM1024 | 64 | V5 native_openssl_tls | 1950 | 27280/33584/37872 | 2224.7 | 47.6 | 828.6 (3.0%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 64 | V5 hykem_async_tls_fixed | 1928 | 26116/34016/38028 | 2243.6 | 48.2 | 9112.6 (34.9%) | 921.1 | 100.0% |
| SecP384r1MLKEM1024 | 64 | V5 hykem_async_tls_sla | 1939 | 25911/33378/37338 | 2265.0 | 48.2 | 6374.9 (24.6%) | 934.7 | 0.0% |
| SecP384r1MLKEM1024 | 64 | native_openssl_tls | 1702 | 31301/39016/41294 | 2317.6 | 53.0 | 926.6 (3.0%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_fixed | 1828 | 28346/34106/35674 | 2241.6 | 53.6 | 9757.0 (34.4%) | 917.9 | 100.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_sla | 1873 | 27109/35584/37485 | 2295.4 | 49.7 | 7512.1 (27.7%) | 938.5 | 0.0% |
| SecP384r1MLKEM1024 | 128 | native_openssl_tls | 1799 | 58953/73265/77904 | 2365.5 | 49.1 | 859.4 (1.5%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_fixed | 1897 | 55413/66137/70842 | 2255.1 | 49.2 | 11987.1 (21.6%) | 919.3 | 100.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_sla | 1885 | 56192/66644/69405 | 2283.3 | 48.9 | 10440.6 (18.6%) | 943.1 | 0.0% |
| SecP384r1MLKEM1024 | 256 | native_openssl_tls | 1835 | 112872/135100/142998 | 2275.2 | 48.6 | 856.5 (0.8%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_fixed | 1893 | 111504/131185/137638 | 2259.8 | 49.1 | 14458.4 (13.0%) | 939.7 | 100.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_sla | 1843 | 111649/132766/140838 | 2288.6 | 48.8 | 12578.7 (11.3%) | 944.5 | 0.0% |

[Full TLS CSV](v6_sm89_tls_handshake.csv)

## RTX 5090 reproduction

Use CUDA 12.8 or later on the sm_120 host. An optional cuPQC package must support the selected toolkit and device targets. [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)

```bash
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap
# Optional dual-architecture binary with the same sm_120 measurements
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --cuda-architectures '89;120'
```

## Timing and paper output

200,000 samples per timing panel. The formal timing gate passed. An absence of detected timing differences is not a formal side-channel proof.

| Group | Panel | Peak absolute t | Crop | Peak checkpoint | Diverging |
|---|---|---:|---|---:|---|
| X25519MLKEM768 | secret_concat_hkdf | 0.785 | p95 | 150,000 | False |
| X25519MLKEM768 | scalar_ek_modulus | 2.263 | raw | 50,000 | False |
| X25519MLKEM768 | batch_ek_modulus | 2.231 | p99 | 50,000 | False |
| X25519MLKEM768 | scheduler_gpu_admission | 0.902 | raw | 100,000 | False |
| SecP256r1MLKEM768 | secret_concat_hkdf | 2.186 | p95 | 50,000 | False |
| SecP256r1MLKEM768 | scalar_ek_modulus | 2.039 | raw | 100,000 | False |
| SecP256r1MLKEM768 | batch_ek_modulus | 1.386 | p95 | 200,000 | False |
| SecP256r1MLKEM768 | scheduler_gpu_admission | 1.003 | raw | 150,000 | False |
| SecP384r1MLKEM1024 | secret_concat_hkdf | 1.744 | p95 | 50,000 | False |
| SecP384r1MLKEM1024 | scalar_ek_modulus | 1.436 | raw | 100,000 | False |
| SecP384r1MLKEM1024 | batch_ek_modulus | 1.534 | raw | 150,000 | False |
| SecP384r1MLKEM1024 | scheduler_gpu_admission | 1.038 | raw | 150,000 | False |

[Timing JSON](v6_dudect_sm89.json) · [Timing CSV](v6_dudect_sm89.csv) · [CUDA audit](v6_constant_time_audit.md) · [Paper figures](figures_sm89/)

[Physical CPU budgets](v6_sm89_core_budgets.csv)

## 后续证据 · 2026-12-12 · 反向分支的独立门禁

两种 X25519 布局与 OpenSSL 做了字节级差分、毒化和清零检查。两布局的 STACK、LOCAL 与 LDL/STL 为零，packed 为 70 REG、spread 为 80 REG。二期闭合和调度器回归随全部 15 项 CTest 通过。 [反向拆分二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

## 后续证据 · 2026-12-12 · Group A 反向拆分三期 TLS

三期 Release 门禁通过 16/16 CTest（含 dudect 快跑、CUDA 差分、新鲜回放和清零），新的 `tls_reverse_split` 连续通过 20 轮。现有 SASS 审计仍对应各自内核测次，三期新增的是 TLS 双槽位正确性与完整握手性能证据。 [三期报告](exp_reverse_split/report_tls_sm89.md) · [16/16 CTest 与 20 轮 TLS 日志](exp_reverse_split/tier4_v3_tls_ctest.log)
