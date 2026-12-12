# HyKEM V5 · sm_89

GPU **NVIDIA GeForce RTX 4070 Ti SUPER**, driver 621.01, four physical CPU cores `0,2,4,6`. Source `35459d3` and the measured working tree. Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.
Server certificate PEM SHA-256 `eb4ca8ce24f86b02ee02b8eb3496491d5058444362dbd8817a3dd44857a7b8a7`.
CTest and 20 repeated scheduler/TLS stress runs completed before timing.
[Environment](v5_sm89_env.json) · [CTest](v5_sm89_ctest.log) · [Stress CTest](v5_sm89_stress_ctest.log) · [Device resources](v5_sm89_cuda_resources.log)

## sm_89 实测结论

基线 `35459d3`，RTX 4070 Ti SUPER，WSL2、CUDA 12.6.20、OpenSSL 4.1.0，固定四核 `0,2,4,6`。源码和配置 SHA-256 `76b8ce8fa9899a04317de06355621c76ef74d01ca57f4db5319cbb9ee9cb4032` 按排序后的文件路径、NUL 和内容计算。使用 `--freeze-v4-sm89` 复用 V4 的代价表、到达率网格、轨迹种子和门槛。异步 TLS 的两种策略与原生路径使用同一张证书、相同密码套件和四个应用 worker。每组每个并发档测 5 轮，每轮 512 条连接，保留证书、exporter 和双向应用数据验证。

- **完整 TLS**。64 并发时，V4 单 worker 固定批到 V5 四 worker 固定批的吞吐分别由 A 3,198 升至 **9,160**、B 3,160 升至 **8,550**、C 833 升至 **1,928 握手/s**。V5 的 SLA 路径分别达到同轮原生吞吐的 **96.6%、97.8%、99.5%**。对应 ClientHello → ServerHello p50 从 V4 固定批的 6.77 / 6.89 / 34.27 ms 降到 SLA 的 **0.77 / 1.14 / 6.37 ms**。该窗口包含排队和同一 worker 上的 ASYNC 恢复。C 组的 SLA 在 64/128/256 三档均走 CPU，固定批的每轮 512 条连接均走 GPU。[TLS 原始数据](v5_sm89_tls_handshake.csv)
- **CPU 核时**。下表的 worker 核时与 V4 口径一致。CSV 的 `process_cpu_us_per_handshake` 另计整个进程，包含 CUDA 通知线程。64 并发时原生 → 固定批的进程核时分别为 A 411 → 430、B 433 → 455、C 2,225 → 2,251 µs/握手。四个 BIO 循环在空档执行同一个池的 ECDHE/CPU KEM。CUDA stream 回调只发信号。每轮异步都记录了 512 次挂起和 512 次就绪恢复，较 V4 每轮中位数 2,080 / 2,112 / 2,672 次 WANT_ASYNC 观察显著减少。[TLS 原始数据](v5_sm89_tls_handshake.csv)
- **1 ms 开放到达**。A/B 六个场景的 SLA 路径均达到或超过同轮 V5 CPU 的最高达标发压，同发压点的中位 p99 增幅最多 **1.7%**。B 的 Steady 成功吞吐从 V4 的 10.20k 提升到 **62.49k/s**，V5 CPU 为 62.51k/s。三组 1 ms SLA 路径在全部已测档位的 GPU 提交均为零。三次重复存在轮间波动，例如 A Load-Shift 在共同 24k/s 发压的中位 p99 为 388.2 与 394.7 µs，逐轮比值的中位增幅为 4.2%。[开放到达原始数据](v5_sm89_open_loop.csv)
- **2 / 5 ms**。B 在 Burst / 2 ms 通过按组校准将最高达标发压从复用 A 的 26.05k 提升到 36.50k/s。B Steady / 2 ms 在相同 62.55k/s 下把成功 GPU 比例从 33.9% 提至 50.4%，p99 从 945 降至 840 µs。Steady / 5 ms 的 62.55k/s 校准档有一轮越过队列增长门槛，所以最高达标为 46.90k/s。C 在两档紧 SLA 均无三轮达标点，5 ms 的最高达标点均走 CPU。[开放到达原始数据](v5_sm89_open_loop.csv)
- **清理和验证**。11/11 CTest 通过。调度器与 TLS 压力用例 20/20，通过了三组各 24 路 GPU 握手和每组 256 次并发 CPU 提交，共 1,440 次 GPU TLS 握手及 15,360 次并发 CPU 提交。实跑未观察到死锁或结果错配。V4/V5 `bench_tls_handshake` 的 sm_89 SASS 字节相同，SHA-256 为 `707e92f0d222b68104a92d729fd8971c0553a9cba758b41ff0d55187c2bb005f`。NCU 返回 `ERR_NVGPUCTRPERM`，保留 CUDA Event 数据。`sm_120` 的本地实机验证尚未执行。[门禁](v5_sm89_ctest.log) · [压力日志](v5_sm89_stress_ctest.log) · [GPU Event](v5_sm89_group_a_ncu_events.csv)

### 主机退化归因

V4 由一个线程推进整个 TLS 窗口的 BIO 和 OpenSSL ASYNC 状态，每轮扫描仍挂起的连接。密钥交换未就绪时也会重新进入 OpenSSL。在 V5，四个固定物理核各自推进等量 BIO 窗口，异步结果通知写入会话所属 worker 的队列。TLS 只恢复有结果的连接。空闲 worker 可帮同一个调度器执行 CPU 工作，并按实际组批时限或完成通知唤醒。提交收件队列与规划锁分离，TLS worker 不必为其他 worker 的 CUDA 调用等待提交锁。

V4 每次只允许一个 CPU 批次，对同一批次按最慢任务整体回收。这个限制同时影响 CPU 对照和混合策略，并把忙批次的尾部估算引入 GPU 代价比较。V4 B 组 Steady / 1 ms 的 0.0% 成功 GPU 比例出现在 10.45k/s 档。在纯 CPU 达标的 36.50k/s，校准策略提交了 **25.8%–29.3%** 的请求到 GPU，有一轮 p99 为 **1,007 µs** 且超时率 **1.09%**，因此该档失败。V5 连续派发独立 CPU 工作块，使 CPU 工作者无须等待前一波全部结束。GPU 准入至少预留一个 CPU 服务波或配置的 `gpu_reserve_us`，取较大者。预留 1,000 µs 时，1 ms 两个混合策略直接使用与纯 CPU 相同的派发路径。[V4 开放到达](v4_sm89_groups_open_loop.csv) · [CPU 派发消融](v5_ablation/group_b_cpu_dispatch.csv)

A 组 64 并发固定批消融中，250 µs 组批上限的吞吐 / p99 为 9,327/s / 7.76 ms，100 µs 为 8,701/s / 9.06 ms，正式矩阵采用 250 µs。TLS 的 SLA 策略使用 5 ms **路由目标**，握手仍使用独立 10 s 测试超时，以完整执行验证。[TLS 主机消融](v5_ablation/tls_host.csv)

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
| X25519MLKEM768 | 1 | 37.8/65.5 | 93.7/223.3 | 25.2/9.7 | 0.403×/0.375× | 32.9/71.8/50.8 |
| X25519MLKEM768 | 4 | 133.5/221.8 | 177.7/290.9 | 28.1/21.1 | 0.751×/0.752× | 121.1/101.4/59.1 |
| X25519MLKEM768 | 8 | 167.2/310.7 | 224.6/473.5 | 44.4/31.4 | 0.745×/0.704× | 159.8/108.6/61.9 |
| X25519MLKEM768 | 16 | 243.3/359.8 | 300.9/535.8 | 62.1/48.3 | 0.809×/0.777× | 223.9/107.8/59.0 |
| X25519MLKEM768 | 32 | 400.3/543.2 | 451.8/673.2 | 76.5/67.9 | 0.892×/0.887× | 353.4/106.4/56.2 |
| X25519MLKEM768 | 64 | 724.4/900.4 | 767.8/1048.3 | 86.2/80.0 | 0.956×/0.937× | 622.6/94.8/55.8 |
| X25519MLKEM768 | 128 | 1385.4/1692.5 | 1379.9/1698.2 | 91.6/90.4 | 1.000×/0.987× | 1163.8/340.0/249.7 |
| SecP256r1MLKEM768 | 1 | 43.7/72.4 | 99.0/241.0 | 21.7/9.1 | 0.440×/0.423× | 42.9/72.4/50.3 |
| SecP256r1MLKEM768 | 4 | 158.1/269.5 | 223.7/509.6 | 23.5/15.6 | 0.710×/0.658× | 155.0/94.4/55.5 |
| SecP256r1MLKEM768 | 8 | 194.6/361.9 | 260.3/452.4 | 39.1/27.8 | 0.769×/0.764× | 194.6/79.9/52.0 |
| SecP256r1MLKEM768 | 16 | 286.8/472.9 | 336.7/541.7 | 53.4/45.2 | 0.856×/0.846× | 257.7/94.9/58.0 |
| SecP256r1MLKEM768 | 32 | 473.4/729.6 | 514.5/729.9 | 64.5/58.6 | 0.923×/0.934× | 414.5/85.3/54.9 |
| SecP256r1MLKEM768 | 64 | 873.6/1123.1 | 874.1/1181.7 | 71.9/70.8 | 0.995×/0.981× | 734.0/105.6/56.5 |
| SecP256r1MLKEM768 | 128 | 1633.5/2029.2 | 1602.3/1925.0 | 76.5/78.7 | 1.021×/1.031× | 1373.6/373.6/291.0 |
| SecP384r1MLKEM1024 | 1 | 761.8/866.4 | 796.9/933.1 | 1.3/1.2 | 0.947×/0.955× | 752.0/94.1/68.6 |
| SecP384r1MLKEM1024 | 4 | 1625.3/2123.6 | 1700.8/2282.0 | 2.4/2.3 | 0.953×/0.935× | 1649.8/104.7/74.5 |
| SecP384r1MLKEM1024 | 8 | 1738.7/2417.3 | 1815.0/2471.0 | 4.5/4.3 | 0.959×/0.946× | 1755.1/382.9/335.6 |
| SecP384r1MLKEM1024 | 16 | 3487.9/4716.3 | 3573.8/5041.1 | 4.5/4.4 | 0.962×/0.971× | 3496.4/684.9/643.2 |
| SecP384r1MLKEM1024 | 32 | 6942.9/8918.7 | 6922.7/8628.6 | 4.5/4.6 | 0.991×/1.003× | 6908.1/785.6/759.1 |
| SecP384r1MLKEM1024 | 64 | 13705.7/17096.6 | 13793.7/16491.9 | 4.6/4.6 | 0.994×/1.006× | 13774.4/1042.3/938.0 |
| SecP384r1MLKEM1024 | 128 | 27105.8/32010.2 | 26757.3/32019.9 | 4.6/4.7 | 1.012×/1.012× | 27144.6/1348.1/1237.0 |

Confidence bounds use 20,000 bootstrap resamples of the seven paired rounds.

- X25519MLKEM768 first point-estimate crossover outside the measured matrix. First bucket with both paired 95% lower bounds above 1× none.
- SecP256r1MLKEM768 first point-estimate crossover B=128. First bucket with both paired 95% lower bounds above 1× B=128.
- SecP384r1MLKEM1024 first point-estimate crossover B=128. First bucket with both paired 95% lower bounds above 1× none.

[Closed CSV](v5_sm89_groups_overlap.csv) · [Group A profile](v5_sm89_group_a_ncu.md) · [Group B profile](v5_sm89_group_b_ncu.md) · [Group C profile](v5_sm89_group_c_ncu.md)

## Open-loop migration

A sustainable test point passes the pre-set success, p99, timeout and queue growth gates in all three repetitions. Each cell shows the highest sustainable offered rate / goodput in k req/s, then p99 in ms and median successful GPU share. Policies share each offered trace and the configured thresholds. Group A uses its original load grid. V5 reuses the measured V4 cost tables and the exact V4 arrival grids. [B arrivals](v5_sm89_group_b_open.conf) · [C arrivals](v5_sm89_group_c_open.conf)

| Group | Scenario | SLA ms | CPU | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | 72/73.00 · 0.543 · 0.0% | — | 72/73.10 · 0.511 · 0.0% |
| X25519MLKEM768 | Steady | 2 | 88/87.60 · 0.646 · 0.0% | 40/39.56 · 1.241 · 100.0% | 88/87.64 · 0.904 · 28.2% |
| X25519MLKEM768 | Steady | 5 | 72/73.04 · 0.400 · 0.0% | 40/39.53 · 1.187 · 100.0% | 88/87.59 · 0.809 · 34.2% |
| X25519MLKEM768 | Burst | 1 | 24/23.74 · 0.823 · 0.0% | — | 24/23.73 · 0.516 · 0.0% |
| X25519MLKEM768 | Burst | 2 | 40/40.20 · 1.567 · 0.0% | 12/11.69 · 1.112 · 100.0% | 40/40.18 · 1.732 · 9.7% |
| X25519MLKEM768 | Burst | 5 | 56/55.75 · 2.603 · 0.0% | 24/23.74 · 3.046 · 100.0% | 56/55.72 · 2.524 · 9.5% |
| X25519MLKEM768 | Load-Shift | 1 | 24/23.82 · 0.388 · 0.0% | — | 40/40.10 · 0.567 · 0.0% |
| X25519MLKEM768 | Load-Shift | 2 | 40/40.19 · 0.646 · 0.0% | 12/11.81 · 1.444 · 100.0% | 40/40.18 · 1.008 · 14.5% |
| X25519MLKEM768 | Load-Shift | 5 | 40/40.19 · 0.629 · 0.0% | 24/23.77 · 2.966 · 100.0% | 40/40.18 · 1.179 · 18.1% |
| SecP256r1MLKEM768 | Steady | 1 | 62.55/62.51 · 0.585 · 0.0% | 62.55/62.47 · 0.619 · 0.0% | 62.55/62.48 · 0.544 · 0.0% |
| SecP256r1MLKEM768 | Steady | 2 | 62.55/62.50 · 0.551 · 0.0% | 62.55/62.22 · 0.945 · 33.9% | 62.55/62.26 · 0.840 · 50.4% |
| SecP256r1MLKEM768 | Steady | 5 | 62.55/62.52 · 0.566 · 0.0% | 46.9/47.18 · 0.875 · 35.1% | 46.9/47.11 · 0.827 · 41.3% |
| SecP256r1MLKEM768 | Burst | 1 | 18.25/17.89 · 0.503 · 0.0% | 18.25/17.88 · 0.523 · 0.0% | 26.05/25.91 · 0.935 · 0.0% |
| SecP256r1MLKEM768 | Burst | 2 | 36.5/36.36 · 1.646 · 0.0% | 26.05/25.93 · 1.217 · 6.7% | 36.5/36.39 · 1.951 · 8.7% |
| SecP256r1MLKEM768 | Burst | 5 | 46.9/46.91 · 2.700 · 0.0% | 46.9/46.95 · 2.900 · 7.5% | 46.9/46.90 · 2.899 · 8.9% |
| SecP256r1MLKEM768 | Load-Shift | 1 | 26.05/26.11 · 0.638 · 0.0% | 26.05/26.12 · 0.500 · 0.0% | 26.05/26.11 · 0.592 · 0.0% |
| SecP256r1MLKEM768 | Load-Shift | 2 | 26.05/26.11 · 0.578 · 0.0% | 26.05/26.11 · 1.564 · 12.8% | 26.05/26.10 · 1.703 · 22.2% |
| SecP256r1MLKEM768 | Load-Shift | 5 | 26.05/26.12 · 0.512 · 0.0% | 36.5/36.26 · 1.996 · 0.8% | 36.5/36.27 · 1.463 · 1.1% |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | 2.25/2.15 · 4.615 · 0.0% | 3.15/3.25 · 4.715 · 1.1% | 2.25/2.14 · 4.750 · 0.0% |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 0.9/0.89 · 3.475 · 0.0% | 0.9/0.89 · 3.887 · 0.0% | 1.55/1.54 · 4.178 · 0.0% |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | 1.55/1.60 · 4.611 · 0.0% | 1.55/1.60 · 4.867 · 0.0% | 0.9/0.91 · 4.128 · 0.0% |

Effective GPU offload points had positive successful GPU share in all three passing rounds.
Values are tested offered rates in k req/s.

| Group | Scenario | SLA ms | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | — | — |
| X25519MLKEM768 | Steady | 2 | 12, 24, 40 | 24, 40, 56, 72, 88 |
| X25519MLKEM768 | Steady | 5 | 12, 24, 40 | 24, 72, 88 |
| X25519MLKEM768 | Burst | 1 | — | — |
| X25519MLKEM768 | Burst | 2 | 12 | 12, 24, 40 |
| X25519MLKEM768 | Burst | 5 | 12, 24 | 12, 24, 40, 56 |
| X25519MLKEM768 | Load-Shift | 1 | — | — |
| X25519MLKEM768 | Load-Shift | 2 | 12 | 12, 24, 40 |
| X25519MLKEM768 | Load-Shift | 5 | 12, 24 | 12, 24, 40 |
| SecP256r1MLKEM768 | Steady | 1 | — | — |
| SecP256r1MLKEM768 | Steady | 2 | 10.45, 18.25, 26.05, 36.5, 46.9, 62.55 | 18.25, 26.05, 36.5, 46.9, 62.55 |
| SecP256r1MLKEM768 | Steady | 5 | 18.25, 26.05, 36.5, 46.9 | 18.25, 26.05, 36.5, 46.9 |
| SecP256r1MLKEM768 | Burst | 1 | — | — |
| SecP256r1MLKEM768 | Burst | 2 | 5.2, 10.45, 18.25, 26.05 | 5.2, 10.45, 18.25, 26.05, 36.5 |
| SecP256r1MLKEM768 | Burst | 5 | 5.2, 10.45, 18.25, 26.05, 36.5, 46.9 | 5.2, 10.45, 18.25, 26.05, 36.5, 46.9 |
| SecP256r1MLKEM768 | Load-Shift | 1 | — | — |
| SecP256r1MLKEM768 | Load-Shift | 2 | 10.45, 18.25, 26.05 | 10.45, 18.25, 26.05 |
| SecP256r1MLKEM768 | Load-Shift | 5 | 10.45, 18.25, 26.05, 36.5 | 10.45, 18.25, 26.05, 36.5 |
| SecP384r1MLKEM1024 | Steady | 1 | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | — | — |
| SecP384r1MLKEM1024 | Burst | 1 | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | — | — |

[Open-loop CSV](v5_sm89_open_loop.csv) · [Group A costs](../configs/cost_model_sm89_group_a.yaml) · [Group B costs](../configs/cost_model_sm89_group_b.yaml) · [Group C costs](../configs/cost_model_sm89_group_c.yaml)

### V4 / V5 matched arrival grids

Highest sustainable offered rate / successful throughput in k requests/s, and p99 in µs. A dash means all tested points missed a gate in at least one round.

| Group | Scenario | SLA ms | V4 CPU | V4 SLA | V5 CPU | V5 SLA |
|---|---|---:|---:|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | 40/39.55 · 642 | 40/39.61 · 834 | 72/73.00 · 543 | 72/73.10 · 511 |
| X25519MLKEM768 | Steady | 2 | 40/39.62 · 607 | 24/23.53 · 832 | 88/87.60 · 646 | 88/87.64 · 904 |
| X25519MLKEM768 | Steady | 5 | 40/39.62 · 662 | 56/55.39 · 1528 | 72/73.04 · 400 | 88/87.59 · 809 |
| X25519MLKEM768 | Burst | 1 | 12/11.73 · 727 | 12/11.73 · 695 | 24/23.74 · 823 | 24/23.73 · 516 |
| X25519MLKEM768 | Burst | 2 | 12/11.73 · 680 | 24/23.73 · 1334 | 40/40.20 · 1567 | 40/40.18 · 1732 |
| X25519MLKEM768 | Burst | 5 | 40/40.16 · 4231 | 40/40.15 · 3965 | 56/55.75 · 2603 | 56/55.72 · 2524 |
| X25519MLKEM768 | Load-Shift | 1 | 12/11.82 · 571 | 12/11.82 · 584 | 24/23.82 · 388 | 40/40.10 · 567 |
| X25519MLKEM768 | Load-Shift | 2 | 12/11.82 · 536 | 24/23.74 · 1181 | 40/40.19 · 646 | 40/40.18 · 1008 |
| X25519MLKEM768 | Load-Shift | 5 | 24/23.84 · 1330 | 24/23.85 · 1666 | 40/40.19 · 629 | 40/40.18 · 1179 |
| SecP256r1MLKEM768 | Steady | 1 | 36.5/36.61 · 797 | 10.45/10.20 · 541 | 62.55/62.51 · 585 | 62.55/62.48 · 544 |
| SecP256r1MLKEM768 | Steady | 2 | 36.5/36.73 · 782 | 36.5/36.74 · 1004 | 62.55/62.50 · 551 | 62.55/62.26 · 840 |
| SecP256r1MLKEM768 | Steady | 5 | 36.5/36.72 · 806 | 36.5/36.72 · 1036 | 62.55/62.52 · 566 | 46.9/47.11 · 827 |
| SecP256r1MLKEM768 | Burst | 1 | 10.45/10.43 · 816 | 2.6/2.67 · 485 | 18.25/17.89 · 503 | 26.05/25.91 · 935 |
| SecP256r1MLKEM768 | Burst | 2 | 18.25/17.89 · 1531 | 18.25/17.88 · 1543 | 36.5/36.36 · 1646 | 36.5/36.39 · 1951 |
| SecP256r1MLKEM768 | Burst | 5 | 36.5/36.38 · 3879 | 36.5/36.37 · 3606 | 46.9/46.91 · 2700 | 46.9/46.90 · 2899 |
| SecP256r1MLKEM768 | Load-Shift | 1 | 18.25/18.02 · 758 | 5.2/5.44 · 539 | 26.05/26.11 · 638 | 26.05/26.11 · 592 |
| SecP256r1MLKEM768 | Load-Shift | 2 | 18.25/18.01 · 831 | 18.25/18.01 · 1540 | 26.05/26.11 · 578 | 26.05/26.10 · 1703 |
| SecP256r1MLKEM768 | Load-Shift | 5 | 18.25/18.02 · 729 | 18.25/18.02 · 1576 | 26.05/26.12 · 512 | 36.5/36.27 · 1463 |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | 2.25/2.16 · 3551 | 2.25/2.13 · 3816 | 2.25/2.15 · 4615 | 2.25/2.14 · 4750 |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 0.9/0.89 · 3426 | 0.9/0.89 · 3489 | 0.9/0.89 · 3475 | 1.55/1.54 · 4178 |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | 0.9/0.91 · 3540 | 0.9/0.91 · 3452 | 1.55/1.60 · 4611 | 0.9/0.91 · 4128 |

## Complete TLS 1.3 handshake

Medians across five interleaved rounds. Four pinned workers run the same original certificate validation, exporter and application-record checks on all paths. Each async worker owns its paused OpenSSL jobs. Negotiation spans ClientHello through ServerHello and the percentage divides phase p50 by verified session p50. TLS uses a 5 ms soft KEM routing target and an independent 10 s failure timeout.

| Group | Concurrent | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs | Negotiation p50 µs (% of wall) | Scheduler CPU µs/handshake | GPU share |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | 64 | V4 native_openssl_tls | 9801 | 4379/6154/6784 | 403.6 | 35.7 | 68.2 (1.6%) | — | 0.0% |
| X25519MLKEM768 | 64 | V4 hykem_async_tls | 3198 | 12884/18938/21764 | 382.0 | 34.5 | 6766.1 (52.5%) | — | 100.0% |
| X25519MLKEM768 | 64 | native_openssl_tls | 10026 | 4350/6498/7923 | 410.7 | 35.5 | 67.4 (1.5%) | 0.0 | 0.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_fixed | 9160 | 4640/6829/7780 | 426.5 | 36.2 | 1738.4 (37.5%) | 58.2 | 100.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_sla | 9685 | 4440/6352/7014 | 428.0 | 36.2 | 772.4 (17.4%) | 59.5 | 18.8% |
| X25519MLKEM768 | 128 | native_openssl_tls | 9693 | 8910/12599/14212 | 431.8 | 35.5 | 67.1 (0.8%) | 0.0 | 0.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_fixed | 9566 | 9131/12186/12876 | 427.3 | 36.2 | 1974.8 (21.6%) | 57.5 | 100.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_sla | 9805 | 9045/12104/13108 | 430.2 | 36.0 | 1503.1 (16.6%) | 60.0 | 19.1% |
| X25519MLKEM768 | 256 | native_openssl_tls | 10526 | 16837/22217/23090 | 405.2 | 35.2 | 67.6 (0.4%) | 0.0 | 0.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_fixed | 9516 | 18447/24062/25139 | 432.3 | 35.9 | 3011.4 (16.3%) | 55.5 | 100.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_sla | 9919 | 17742/23668/24825 | 426.3 | 35.7 | 1933.8 (10.9%) | 55.1 | 10.5% |
| SecP256r1MLKEM768 | 64 | V4 native_openssl_tls | 9927 | 4437/5971/6469 | 408.8 | 35.5 | 73.0 (1.6%) | — | 0.0% |
| SecP256r1MLKEM768 | 64 | V4 hykem_async_tls | 3160 | 12872/19510/21052 | 393.0 | 34.4 | 6889.9 (53.5%) | — | 100.0% |
| SecP256r1MLKEM768 | 64 | native_openssl_tls | 9958 | 4538/6205/6735 | 432.7 | 35.6 | 73.2 (1.6%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_fixed | 8550 | 4960/7182/8390 | 449.7 | 36.5 | 1823.8 (36.8%) | 71.2 | 100.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_sla | 9739 | 4556/6124/6554 | 435.4 | 36.5 | 1137.4 (25.0%) | 68.5 | 22.9% |
| SecP256r1MLKEM768 | 128 | native_openssl_tls | 10580 | 8585/11442/12320 | 411.0 | 35.2 | 72.3 (0.8%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_fixed | 9495 | 9598/12691/13381 | 442.5 | 35.9 | 2311.7 (24.1%) | 67.0 | 100.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_sla | 9073 | 9416/13384/15026 | 456.3 | 36.5 | 1618.5 (17.2%) | 69.7 | 21.9% |
| SecP256r1MLKEM768 | 256 | native_openssl_tls | 9579 | 18470/24666/27004 | 441.7 | 35.7 | 74.1 (0.4%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_fixed | 9037 | 18910/25649/27790 | 453.0 | 35.7 | 2421.0 (12.8%) | 65.0 | 100.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_sla | 9150 | 18470/25044/27479 | 453.6 | 36.3 | 1959.3 (10.6%) | 64.0 | 12.1% |
| SecP384r1MLKEM1024 | 64 | V4 native_openssl_tls | 1882 | 28092/36014/38949 | 2270.9 | 48.0 | 841.0 (3.0%) | — | 0.0% |
| SecP384r1MLKEM1024 | 64 | V4 hykem_async_tls | 833 | 58220/74423/77259 | 2030.9 | 41.7 | 34273.8 (58.9%) | — | 100.0% |
| SecP384r1MLKEM1024 | 64 | native_openssl_tls | 1950 | 27280/33584/37872 | 2224.7 | 47.6 | 828.6 (3.0%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_fixed | 1928 | 26116/34016/38028 | 2243.6 | 48.2 | 9112.6 (34.9%) | 921.1 | 100.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_sla | 1939 | 25911/33378/37338 | 2265.0 | 48.2 | 6374.9 (24.6%) | 934.7 | 0.0% |
| SecP384r1MLKEM1024 | 128 | native_openssl_tls | 1908 | 55271/67618/74374 | 2285.6 | 47.6 | 832.5 (1.5%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_fixed | 1970 | 53308/62736/65516 | 2200.7 | 47.8 | 11616.7 (21.8%) | 923.6 | 100.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_sla | 1919 | 53946/65026/69722 | 2270.5 | 48.3 | 10352.7 (19.2%) | 928.3 | 0.0% |
| SecP384r1MLKEM1024 | 256 | native_openssl_tls | 1877 | 111060/131176/138227 | 2240.9 | 48.7 | 849.2 (0.8%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_fixed | 1885 | 113410/131870/136065 | 2270.8 | 48.8 | 15120.3 (13.3%) | 947.4 | 100.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_sla | 1862 | 113634/134520/139406 | 2281.9 | 48.9 | 14538.8 (12.8%) | 946.5 | 0.0% |

[Full TLS CSV](v5_sm89_tls_handshake.csv)

## RTX 5090 reproduction

Use CUDA 12.8 or later on the sm_120 host. An optional cuPQC package must support the selected toolkit and device targets. [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)

```bash
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap
# Optional dual-architecture binary with the same sm_120 measurements
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --cuda-architectures '89;120'
```

## 后续证据 · 2026-12-12 · 主机快路径和尾延迟

一期 Load-Shift / 5 ms / 12k/s 的反向请求不提交 GPU，但旧提交延迟 p99 已有 1,937.3 µs。原代码复跑为 201.4 µs。Burst / 2 ms 的失败档则确实提交 GPU 并超时，二期按这两种情况分别核对接入延迟和准入预算。最终零 GPU 快路径的 Burst / 2 ms 重复中，CPU/反向最高达标发压由 40/24k/s 变为 24/40k/s。 [反向拆分二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

## 后续证据 · 2026-12-12 · Group A 反向拆分三期 TLS

三期沿用四核事件驱动 BIO worker 与原有 CPU 回退。128 并发反向相对原生的配对吞吐为 1.013×（0 ms）与 1.000×（1 ms），两档区间都包含 1×。64 并发 / 1 ms 吞吐为 0.949× [0.885, 0.966]。上述反向轮次 GPU 份额均为 0.0%。 [三期报告](exp_reverse_split/report_tls_sm89.md) · [正式逐轮 CSV](exp_reverse_split/tier4_v3_tls_handshake.csv)
