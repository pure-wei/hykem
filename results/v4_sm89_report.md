# HyKEM V4 · sm_89

GPU **NVIDIA GeForce RTX 4070 Ti SUPER**, driver 621.01, four physical CPU cores `0,2,4,6`. Source `bb571ff` and the measured working tree. Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.
Server certificate PEM SHA-256 `eb4ca8ce24f86b02ee02b8eb3496491d5058444362dbd8817a3dd44857a7b8a7`.
[Environment](v4_sm89_env.json) · [CTest](v4_sm89_ctest.log) · [Device resources](v4_sm89_cuda_resources.log)


## sm_89 实测结论

- V4 从 `bb571ff` 起步。2026-12-05（Asia/Shanghai）在 WSL2、CUDA 12.6.20、OpenSSL 4.1.0、liboqs 0.16.0 上执行。源码与测量配置 SHA-256 `60fa6205088bdb3b93b4c5ef9054bbe6259b1c63760fa8d6c102e2a27877eb27` 按排序的文件路径、NUL 和内容计算。最终参数模板化前后的 sm_89 CUDA SASS 一致，最终 CUDA CTest **11/11**。A/B/C 各 24 条真实 GPU 异步握手通过证书/主机名、exporter 和双向记录校验。三组均跑满冻结桶、尾批、毒化和 100 次新鲜重放。[门禁](v4_sm89_ctest.log)
- **闭合批量**。B 组首次在 `batch=128` 同时领先 p50 与吞吐，配对加速为 **1.034× / 1.044×**，95% 区间下界为 **1.021× / 1.020×**。A 组在 128 接近持平。C 组 128 的 P-384 ECDHE 为 **27.21 ms**，GPU ML-KEM-1024 路径约 **1.38 ms**，七个桶内没有交叉点。单独 CUDA Event 诊断与闭合重叠不同，分别归档。[闭合 CSV](v4_sm89_groups_overlap.csv)
- **开放到达**。B 组再校准把 Burst / 5 ms 的最大持续发压从 **26.05k 提到 36.50k/s**，把 Load-Shift / 2 ms 从 **10.45k 提到 18.25k/s**，两者都达到纯 CPU 的档位。在相同 18.25k/s 的 Burst / 2 ms 下，p99 从 **1.620 降至 1.543 ms**，成功 GPU 比例从 **7.9% 提到 15.2%**。C 组仅在 5 ms 有三轮达标档，两个混合策略在这些档均回退 CPU。5 ms 的最高发压在 Steady、Burst、Load-Shift 分别为 **2.25k、0.90k、0.90k/s**。[开放到达 CSV](v4_sm89_groups_open_loop.csv)
- **完整 TLS**。三组 CUDA 批处理均覆盖每轮全部 512 条会话。相对原生路径，异步完整验证吞吐分别为 **32.6%、31.8%、44.2%**，每握手 CPU 核时分别减少 **5.3%、3.9%、10.6%**。异步路径的 ClientHello 至 ServerHello 窗口明显增长。该窗口包括服务端排队和 ASYNC，证书指标只计 X.509 验证。两路的总时长均计入 exporter 和双向应用数据检查。[完整 TLS CSV](v4_sm89_tls_handshake.csv)
- NCU 返回 `ERR_NVGPUCTRPERM`，三组各保存 48 条 B=128 的 CUDA Event 样本。WSL2 的 CUDA Memcheck 未能初始化调试接口。本机没有 cuPQC SDK 或 CUDA 12.8+ 与 RTX 5090 组合，`sm_120` 编译、运行和可选 cuPQC 路线留待目标机器验证。[A 组 Profiling](v4_sm89_group_a_ncu.md) · [B 组 Profiling](v4_sm89_group_b_ncu.md) · [C 组 Profiling](v4_sm89_group_c_ncu.md)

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
| X25519MLKEM768 | 1 | 37.7/59.0 | 92.4/228.9 | 25.6/9.4 | 0.408×/0.370× | 33.2/70.9/50.4 |
| X25519MLKEM768 | 4 | 133.3/196.6 | 179.3/273.1 | 28.4/21.0 | 0.743×/0.747× | 120.0/75.2/51.0 |
| X25519MLKEM768 | 8 | 168.4/296.1 | 230.1/436.0 | 44.8/31.8 | 0.736×/0.719× | 166.0/77.7/51.2 |
| X25519MLKEM768 | 16 | 244.9/356.4 | 317.7/540.2 | 62.4/47.9 | 0.801×/0.773× | 235.3/80.1/52.4 |
| X25519MLKEM768 | 32 | 400.2/601.0 | 461.8/678.7 | 76.3/66.4 | 0.875×/0.875× | 356.0/103.0/60.9 |
| X25519MLKEM768 | 64 | 725.7/968.8 | 778.8/1017.0 | 85.2/80.1 | 0.932×/0.934× | 636.0/82.2/53.5 |
| X25519MLKEM768 | 128 | 1420.7/1713.8 | 1423.7/1717.3 | 88.7/88.5 | 0.999×/0.998× | 1194.8/350.6/255.0 |
| SecP256r1MLKEM768 | 1 | 44.6/80.4 | 100.3/285.9 | 21.2/8.7 | 0.444×/0.416× | 40.7/76.8/51.0 |
| SecP256r1MLKEM768 | 4 | 162.2/296.3 | 208.6/429.3 | 22.5/16.7 | 0.785×/0.740× | 150.8/76.5/51.1 |
| SecP256r1MLKEM768 | 8 | 197.7/345.8 | 251.0/411.7 | 38.5/30.2 | 0.787×/0.778× | 184.5/104.5/60.2 |
| SecP256r1MLKEM768 | 16 | 294.0/442.0 | 337.6/496.8 | 52.1/45.2 | 0.872×/0.873× | 262.0/106.1/60.2 |
| SecP256r1MLKEM768 | 32 | 485.5/707.9 | 533.4/771.3 | 63.1/57.8 | 0.913×/0.907× | 426.8/84.8/55.6 |
| SecP256r1MLKEM768 | 64 | 875.4/1132.2 | 889.3/1286.4 | 71.7/69.0 | 0.988×/0.966× | 749.7/93.4/55.6 |
| SecP256r1MLKEM768 | 128 | 1665.0/2156.6 | 1610.6/1958.1 | 75.4/78.0 | 1.034×/1.044× | 1375.8/374.9/284.2 |
| SecP384r1MLKEM1024 | 1 | 784.8/988.3 | 841.0/1160.6 | 1.3/1.1 | 0.942×/0.913× | 793.1/108.1/69.6 |
| SecP384r1MLKEM1024 | 4 | 1711.5/2148.8 | 1851.1/2413.5 | 2.3/2.1 | 0.913×/0.912× | 1744.8/125.4/73.4 |
| SecP384r1MLKEM1024 | 8 | 1751.7/2445.1 | 1896.4/2625.7 | 4.4/4.1 | 0.948×/0.942× | 1819.1/402.9/355.5 |
| SecP384r1MLKEM1024 | 16 | 3494.4/4856.2 | 3596.6/4715.3 | 4.5/4.4 | 0.967×/0.979× | 3487.3/650.0/622.8 |
| SecP384r1MLKEM1024 | 32 | 7091.4/8955.7 | 7101.0/8767.6 | 4.5/4.4 | 0.989×/0.985× | 7096.2/785.6/758.5 |
| SecP384r1MLKEM1024 | 64 | 13536.1/16776.2 | 13962.9/17005.9 | 4.6/4.5 | 1.000×/0.993× | 13944.8/1025.8/920.2 |
| SecP384r1MLKEM1024 | 128 | 26806.7/31763.8 | 26965.3/32734.1 | 4.7/4.7 | 0.992×/0.995× | 27211.3/1380.5/1261.4 |

Confidence bounds use 20,000 bootstrap resamples of the seven paired rounds.

- X25519MLKEM768 first point-estimate crossover outside the measured matrix. First bucket with both paired 95% lower bounds above 1× none.
- SecP256r1MLKEM768 first point-estimate crossover B=128. First bucket with both paired 95% lower bounds above 1× B=128.
- SecP384r1MLKEM1024 first point-estimate crossover outside the measured matrix. First bucket with both paired 95% lower bounds above 1× none.

[Closed CSV](v4_sm89_groups_overlap.csv) · [Group A profile](v4_sm89_group_a_ncu.md) · [Group B profile](v4_sm89_group_b_ncu.md) · [Group C profile](v4_sm89_group_c_ncu.md)

### Same-key-size Group A control

The Group A binary built from the pre-V4 revision and the V4 binary ran the same closed matrix sequentially. This check measures potential implementation regressions with identical parameters.

| B | V3/V4 Graph p50 µs | V3/V4 Graph kernel µs |
|---:|---:|---:|
| 1 | 110.0/92.4 | 51.1/50.4 |
| 4 | 183.5/179.3 | 58.5/51.0 |
| 8 | 229.3/230.1 | 63.4/51.2 |
| 16 | 322.0/317.7 | 52.5/52.4 |
| 32 | 469.4/461.8 | 59.2/60.9 |
| 64 | 749.0/778.8 | 57.4/53.5 |
| 128 | 1400.3/1423.7 | 251.6/255.0 |

[Group A implementation control](v4_sm89_group_a_v3_control.csv)

## Open-loop migration

A sustainable test point passes the pre-set success, p99, timeout and queue growth gates in all three repetitions. Each cell shows the highest sustainable offered rate / goodput in k req/s, then p99 in ms and median successful GPU share. The policies reuse each workload trace and scheduler thresholds. Reuse consumes the Group A table from the same suite. Group A uses the original load grid. Each B/C grid samples 5%, 10%, 20%, 35%, 50%, 70%, 90% and 120% of that group's measured B=16 CPU throughput, rounded to 50 req/s. This brackets the CPU capacity before open-loop timing. [B arrivals](v4_sm89_group_b_open.conf) · [C arrivals](v4_sm89_group_c_open.conf)

| Group | Scenario | SLA ms | CPU | Reuse A | Recalibrated |
|---|---|---:|---:|---:|---:|
| SecP256r1MLKEM768 | Steady | 1 | 36.5/36.61 · 0.797 · 0.0% | 10.45/10.14 · 0.537 · 0.0% | 10.45/10.20 · 0.541 · 0.0% |
| SecP256r1MLKEM768 | Steady | 2 | 36.5/36.73 · 0.782 · 0.0% | 36.5/36.62 · 0.987 · 21.5% | 36.5/36.74 · 1.004 · 28.9% |
| SecP256r1MLKEM768 | Steady | 5 | 36.5/36.72 · 0.806 · 0.0% | 36.5/36.69 · 1.111 · 20.3% | 36.5/36.72 · 1.036 · 28.5% |
| SecP256r1MLKEM768 | Burst | 1 | 10.45/10.43 · 0.816 · 0.0% | 2.6/2.67 · 0.430 · 0.0% | 2.6/2.67 · 0.485 · 0.0% |
| SecP256r1MLKEM768 | Burst | 2 | 18.25/17.89 · 1.531 · 0.0% | 18.25/17.88 · 1.620 · 7.9% | 18.25/17.88 · 1.543 · 15.2% |
| SecP256r1MLKEM768 | Burst | 5 | 36.5/36.38 · 3.879 · 0.0% | 26.05/25.91 · 2.355 · 7.7% | 36.5/36.37 · 3.606 · 9.0% |
| SecP256r1MLKEM768 | Load-Shift | 1 | 18.25/18.02 · 0.758 · 0.0% | 5.2/5.46 · 0.535 · 0.0% | 5.2/5.44 · 0.539 · 0.0% |
| SecP256r1MLKEM768 | Load-Shift | 2 | 18.25/18.01 · 0.831 · 0.0% | 10.45/10.41 · 1.330 · 6.4% | 18.25/18.01 · 1.540 · 21.1% |
| SecP256r1MLKEM768 | Load-Shift | 5 | 18.25/18.02 · 0.729 · 0.0% | 18.25/18.02 · 1.538 · 13.5% | 18.25/18.02 · 1.576 · 20.0% |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | 2.25/2.16 · 3.551 · 0.0% | 2.25/2.15 · 3.734 · 0.0% | 2.25/2.13 · 3.816 · 0.0% |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 0.9/0.89 · 3.426 · 0.0% | 0.9/0.89 · 3.573 · 0.0% | 0.9/0.89 · 3.489 · 0.0% |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | 0.9/0.91 · 3.540 · 0.0% | 0.9/0.91 · 3.324 · 0.0% | 0.9/0.91 · 3.452 · 0.0% |

Effective GPU offload points had positive successful GPU share in all three passing rounds.
Values are tested offered rates in k req/s.

| Group | Scenario | SLA ms | Reuse A | Recalibrated |
|---|---|---:|---:|---:|
| SecP256r1MLKEM768 | Steady | 1 | — | — |
| SecP256r1MLKEM768 | Steady | 2 | 18.25, 26.05, 36.5 | 18.25, 36.5 |
| SecP256r1MLKEM768 | Steady | 5 | 18.25, 26.05, 36.5 | 18.25, 26.05, 36.5 |
| SecP256r1MLKEM768 | Burst | 1 | — | — |
| SecP256r1MLKEM768 | Burst | 2 | 5.2, 10.45, 18.25 | 5.2, 10.45, 18.25 |
| SecP256r1MLKEM768 | Burst | 5 | 5.2, 10.45, 18.25, 26.05 | 5.2, 10.45, 18.25, 26.05, 36.5 |
| SecP256r1MLKEM768 | Load-Shift | 1 | — | — |
| SecP256r1MLKEM768 | Load-Shift | 2 | 10.45 | 10.45, 18.25 |
| SecP256r1MLKEM768 | Load-Shift | 5 | 10.45, 18.25 | 10.45, 18.25 |
| SecP384r1MLKEM1024 | Steady | 1 | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | — | — |
| SecP384r1MLKEM1024 | Burst | 1 | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | — | — |

[Open-loop CSV, including the Group A control](v4_sm89_groups_open_loop.csv) · [Group A costs](../configs/cost_model_sm89_group_a.yaml) · [Group B costs](../configs/cost_model_sm89_group_b.yaml) · [Group C costs](../configs/cost_model_sm89_group_c.yaml)

## Complete TLS 1.3 handshake

Medians across rounds. The certificate column is the client certificate verifier. Negotiation spans ClientHello emission through ServerHello emission, including state transitions and scheduling. Both paths charge exporter comparison and two post-handshake application record checks. Percentages divide phase p50 by the verified session p50. Round throughput charges one async provider context setup and shutdown. The fixed GPU batching policy is a controlled offload experiment.

| Group | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs (% of wall) | Negotiation p50 µs (% of wall) | GPU share |
|---|---|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | native_openssl_tls | 9801 | 4379/6154/6784 | 403.6 | 35.7 (0.8%) | 68.2 (1.6%) | 0.0% |
| X25519MLKEM768 | hykem_async_tls | 3198 | 12884/18938/21764 | 382.0 | 34.5 (0.3%) | 6766.1 (52.5%) | 100.0% |
| SecP256r1MLKEM768 | native_openssl_tls | 9927 | 4437/5971/6469 | 408.8 | 35.5 (0.8%) | 73.0 (1.6%) | 0.0% |
| SecP256r1MLKEM768 | hykem_async_tls | 3160 | 12872/19510/21052 | 393.0 | 34.4 (0.3%) | 6889.9 (53.5%) | 100.0% |
| SecP384r1MLKEM1024 | native_openssl_tls | 1882 | 28092/36014/38949 | 2270.9 | 48.0 (0.2%) | 841.0 (3.0%) | 0.0% |
| SecP384r1MLKEM1024 | hykem_async_tls | 833 | 58220/74423/77259 | 2030.9 | 41.7 (0.1%) | 34273.8 (58.9%) | 100.0% |

[Full TLS CSV](v4_sm89_tls_handshake.csv)

## RTX 5090 reproduction

Use CUDA 12.8 or later on the sm_120 host. An optional cuPQC package must support the selected toolkit and device targets. [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)

```bash
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap
# Optional dual-architecture binary with the same sm_120 measurements
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --cuda-architectures '89;120'
```

## 后续证据 · 2026-12-12 · 三组横向结果的适用范围

反向拆分二期的范围为 Group A，闭合、开放到达和字节级差分均保持该组协议口径。这里的 Group B/C 与 TLS 迁移保持原始测次。 [反向拆分二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

## 后续证据 · 2026-12-12 · Group A 反向拆分三期 TLS

Group A 的服务端异步 Provider 已可通过反向调度器执行 CPU ML-KEM 与 GPU X25519。该接口交给 OpenSSL 的是 RFC 10024 原始共享秘密与服务端份额，由 OpenSSL 完成 TLS key schedule。新增 64/128 路完整握手通过证书与主机名、协商组、双方 exporter 和双向应用记录校验。 [三期报告](exp_reverse_split/report_tls_sm89.md) · [16/16 CTest 与 20 轮 TLS 日志](exp_reverse_split/tier4_v3_tls_ctest.log)
