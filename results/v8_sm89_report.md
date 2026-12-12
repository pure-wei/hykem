# HyKEM V8 · RTX 4070 Ti SUPER（sm_89）

基线 `c1d72cd`，RTX 4070 Ti SUPER，WSL2，NVIDIA 驱动 621.01，CUDA 12.8.1（nvcc 12.8.93），cuPQC-PK 0.6.0，OpenSSL 4.1.0 和 liboqs 0.16.0。所有实验在 `taskset -c 0,2,4,6` 下执行。SDK 与 CUDA Toolkit 位于仓库外。[实验命令](v8_sm89_runs.log) · [环境记录](v8_sm89_env.json)

## 实验边界

- **工作区**。保留全精度矩阵系数。Hash 的 PRF seed 放在第零个噪声多项式的输出区，各 Warp 完成读取后通过 block barrier 允许覆盖。Noise 存放 SHAKE 输出中的原始 4-bit CBD 输入，NTT 以固定位置取样并直接解码原始公钥。H2D/D2H、CT/SS 长度、随机币和清零边界沿用 V7。三路在同一进程交错执行七轮，每轮每桶暖机 12 次并采样 48 次。[紧凑布局](../src/gpu/mlkem_cuda_v2.cu) · [sm_89 审计](v8_sm89_constant_time_audit.md)
- **多流**。每条流独立拥有一个 Eager slot，由同一主机线程在一波中依次提交所有流，然后轮换收割顺序。聚合吞吐和 p99 含校验、随机输入、传输及清理。不同流可以在设备上并发；测量区间同时包含四核预算下的主机发射与收割成本。绝对值是各路径的七轮中位数，相对增益使用同轮比值及其 95% 区间。[共存基准](../benchmarks/bench_gpu_colocation.cu)
- **系统消融**。裸 cuPQC 使用相同输入校验和传输 ABI、单 Eager slot、固定 16 请求或 250 µs 等待、GPU 完成和擦除后执行 CPU ECDHE/HKDF。没有动态 CPU 回退。队列测试仍施加同一到达序列、SLA 与过载判据。TLS 共用固定证书、`TLS_AES_256_GCM_SHA384`、四个 BIO worker 和 OpenSSL Provider 适配，应用数据和 exporter 均被验证，因此裸路径是受控固定批基线。开放到达七轮，TLS 五轮。[调度器](../src/scheduler/hybrid_scheduler.cpp) · [TLS 基准](../benchmarks/bench_tls_handshake.cu)
- **模拟 RTT**。按连接在握手 BIO 记录飞行上注入 RTT/2。普通 TLS 1.3 握手的三个飞行在 1 和 10 ms RTT 时分别累计配置延迟 1.5 和 15 ms。应用数据经本地 BIO 验证。服务器协商段测量服务器接收 ClientHello 到发出 ServerHello，包含主机处理与排队，排除人工注入的链路延迟。同时报告其占实测端到端和占名义 RTT 的比例，并记录进程 CPU 核时。[BIO 实现](../src/tls/tls_bio.cpp)

## 实测结论

- **显存压缩达标。** ML-KEM-768 从 9,760 降至 5,504 B/请求，少 43.6%，比 cuPQC 少 17.3%。ML-KEM-1024 从 14,880 降至 9,344 B/请求，少 37.2%，比 cuPQC 少 13.1%。B=128 相对 V7 的配对核时间加速为 A 0.997×、B 1.002×、C 1.006×。三个置信区间均接触或包含 1×，保留压缩的依据是显存收益和阶段开销接近。cuPQC 仍领先三组 B=128 孤立核。
- **多流资源优势未转化成吞吐优势。** B=32、S=8 的自研/cuPQC 吞吐配对比为 A 0.764×、B 0.753×、C 0.967×。B 的 95% CI 为 0.729–0.926，A/C 的区间跨越 1×。其中 A 的 B=32、S=2 两路径绝对中位数方向与配对比值相反，应以按轮配对后的 0.848×（0.797–0.862）判断。
- **系统收益可跨后端观察。** A 在 Steady / 5 ms 的最大七轮达标发压从裸路径 12k/s 升到两条 HyKEM 的 56k/s。B 从 10.45k/s 升到 HyKEM+cuPQC 36.5k/s 和 HyKEM+cuda_v2 46.9k/s。在各自相同低发压上，HyKEM+cuPQC 的 p99 配对加速为 A 3.058×、B 2.541×。纯 CPU 在两组 Steady / 5 ms 的最高档仍更高。调度收益包含按负载回退 CPU，两条 HyKEM 路径相对裸路径改变的是整套双槽位、Graph、重叠和 SLA 策略。
- **完整握手收益取决于协商组。** B 在 128 并发时，同一 cuPQC 的系统路径相对裸固定批吞吐配对加速 1.260×（1.130–1.382）、p99 加速 1.426×（1.116–1.783）。A 的同库吞吐为 1.063×（1.007–1.189），p99 置信区间跨越 1×。Group A/B 的原生 TLS 在该零延迟系统对照中仍分别达到 9,646 和 9,782 handshakes/s。
- **链路延迟抬高端到端基数。** 10 ms RTT 下，HyKEM 服务器协商段占端到端约 3.56%–4.33%，占名义 RTT 约 6.60%–8.55%。0 ms 时同段占约 16.54%–17.37%。这组数据来自确定性 BIO 延迟模型，适用于本实验的握手记录边界。

## 安全与资源门禁

- CMake 构建通过。cuPQC 构建保持 CTest 13/13，含 Group A/B/C 逐字节差分、新鲜 Graph 重放、毒化、过期 token 和清理。裸固定批校验尾批、单槽、非规范输入及擦除。原生和 ASYNC 的 RTT 回归使用实际 OpenSSL Provider 和证书验证。[构建日志](v8_sm89_build.log) · [CTest 日志](v8_sm89_ctest.log)
- sm_89 的 24 个目标变体均通过静态检查。紧凑布局的 8 个变体峰值为 40 REG/thread，STACK/LOCAL 和 LDL/STL 均为 0。16 个 V7 对照变体的 SASS 与同 Toolkit 的原归档逐字节一致。[sm_89 审计](v8_sm89_constant_time_audit.md) · [原生资源](v8_sm89_cuda_resources.log) · [cuPQC 资源](v8_sm89_cupqc_cuda_resources.log)
- 正式 dudect 的 12 个面板各 200,000 样本，Welch t 绝对峰值 **2.938**，无持续发散。未检出统计显著时序差异不等于形式化侧信道证明。[dudect JSON](v8_dudect_sm89.json)
- 调度器及 TLS 路径压力回归连续通过 20 轮。CUDA 12.8 的原生 `89;120` 双目标构建通过，`sm_120` 紧凑布局静态审计的峰值同样为 40 REG、STACK/LOCAL 为 0。RTX 5090 的运行结果待实机采集。WSL2 上 NCU 返回 `ERR_NVGPUCTRPERM`，按计划采用同口径 CUDA Event。[压力测试](v8_sm89_stress_ctest.log) · [sm_120 构建](v8_sm120_build.log) · [sm_120 审计](v8_sm120_compile_audit.md) · [NCU 记录](v8_sm89_ncu.md)

## Scratch allocation and isolated CUDA events

Each kernel cell shows the median of seven round medians in µs, followed by global scratch bytes per request. Speedups divide the reference interval by the compact interval within each round.

| Group | Batch | V7 SoA | Compact SoA | cuPQC | Compact vs V7, 95% CI | Compact vs cuPQC, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 49.15 / 9760 | 49.15 / 5504 | 53.14 / 6656 | 1.000× [0.997, 1.002] | 1.073× [1.044, 1.082] |
| A | 4 | 47.10 / 9760 | 47.10 / 5504 | 50.90 / 6656 | 1.000× [0.999, 1.000] | 1.081× [1.079, 1.083] |
| A | 8 | 46.08 / 9760 | 46.08 / 5504 | 54.27 / 6656 | 1.000× [1.000, 1.000] | 1.171× [1.156, 1.178] |
| A | 16 | 46.08 / 9760 | 46.08 / 5504 | 53.47 / 6656 | 1.000× [1.000, 1.000] | 1.160× [1.156, 1.169] |
| A | 32 | 48.13 / 9760 | 48.13 / 5504 | 54.27 / 6656 | 1.000× [0.999, 1.000] | 1.128× [1.128, 1.128] |
| A | 64 | 47.86 / 9760 | 47.10 / 5504 | 53.25 / 6656 | 1.000× [1.000, 1.016] | 1.130× [1.127, 1.130] |
| A | 128 | 81.23 / 9760 | 80.53 / 5504 | 79.68 / 6656 | 0.997× [0.987, 1.005] | 0.965× [0.958, 0.975] |
| B | 1 | 45.90 / 9760 | 45.97 / 5504 | 49.15 / 6656 | 0.999× [0.998, 0.999] | 1.069× [1.067, 1.071] |
| B | 4 | 46.08 / 9760 | 46.08 / 5504 | 49.36 / 6656 | 1.000× [1.000, 1.000] | 1.071× [1.067, 1.079] |
| B | 8 | 46.08 / 9760 | 46.08 / 5504 | 49.23 / 6656 | 1.000× [1.000, 1.000] | 1.075× [1.067, 1.079] |
| B | 16 | 48.00 / 9760 | 48.13 / 5504 | 54.02 / 6656 | 1.000× [0.996, 1.000] | 1.126× [1.122, 1.128] |
| B | 32 | 48.13 / 9760 | 48.13 / 5504 | 54.27 / 6656 | 1.000× [0.999, 1.000] | 1.128× [1.128, 1.129] |
| B | 64 | 49.07 / 9760 | 48.48 / 5504 | 54.11 / 6656 | 1.000× [0.989, 1.012] | 1.106× [1.072, 1.119] |
| B | 128 | 80.43 / 9760 | 80.13 / 5504 | 76.34 / 6656 | 1.002× [0.999, 1.005] | 0.952× [0.949, 0.952] |
| C | 1 | 60.42 / 14880 | 60.42 / 9344 | 57.34 / 10752 | 1.000× [1.000, 1.001] | 0.949× [0.944, 0.949] |
| C | 4 | 61.25 / 14880 | 61.30 / 9344 | 57.34 / 10752 | 0.999× [0.997, 1.000] | 0.936× [0.933, 0.938] |
| C | 8 | 61.44 / 14880 | 61.44 / 9344 | 57.34 / 10752 | 1.000× [0.997, 1.000] | 0.939× [0.937, 0.940] |
| C | 16 | 62.46 / 14880 | 62.46 / 9344 | 61.44 / 10752 | 1.000× [0.995, 1.000] | 0.984× [0.983, 0.984] |
| C | 32 | 63.22 / 14880 | 63.36 / 9344 | 62.05 / 10752 | 1.000× [0.998, 1.010] | 0.984× [0.971, 0.992] |
| C | 64 | 86.83 / 14880 | 90.40 / 9344 | 85.04 / 10752 | 0.999× [0.991, 1.010] | 1.008× [0.991, 1.019] |
| C | 128 | 105.63 / 14880 | 104.59 / 9344 | 94.61 / 10752 | 1.006× [1.000, 1.012] | 0.904× [0.897, 0.904] |

## Stream co-location

Cells give successful throughput in k requests/s and p99 in ms. Batch latency starts before validation, RNG and Eager submission, and ends after host and device cleanup. Both routes enqueue all streams in a wave before waiting. The measured wall interval includes host service and stream competition.

| Group | Batch | Streams | cuda_v2 | cuPQC | CUDA / cuPQC rate, 95% CI | p99 speedup, 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| A | 16 | 1 | 54.75 / 0.40 | 80.37 / 0.33 | 0.696× [0.650, 0.891] | 0.821× [0.538, 0.936] |
| A | 16 | 2 | 196.47 / 0.33 | 108.16 / 0.45 | 0.825× [0.667, 1.350] | 0.727× [0.711, 1.234] |
| A | 16 | 4 | 204.95 / 0.42 | 271.54 / 0.30 | 0.780× [0.692, 0.801] | 0.709× [0.575, 0.837] |
| A | 16 | 8 | 118.31 / 2.29 | 197.78 / 1.76 | 0.742× [0.455, 0.923] | 0.742× [0.708, 0.925] |
| A | 32 | 1 | 301.62 / 0.33 | 296.72 / 0.23 | 1.017× [1.000, 1.060] | 0.702× [0.648, 0.871] |
| A | 32 | 2 | 392.91 / 0.29 | 183.43 / 0.58 | 0.848× [0.797, 0.862] | 0.896× [0.721, 1.029] |
| A | 32 | 4 | 353.51 / 0.55 | 566.90 / 0.31 | 0.730× [0.624, 0.781] | 0.671× [0.455, 0.802] |
| A | 32 | 8 | 455.17 / 0.56 | 603.41 / 0.44 | 0.764× [0.741, 1.734] | 0.782× [0.666, 0.982] |
| B | 16 | 1 | 163.47 / 0.32 | 169.28 / 0.24 | 0.988× [0.923, 1.012] | 0.812× [0.641, 1.180] |
| B | 16 | 2 | 198.72 / 0.32 | 224.03 / 0.24 | 0.887× [0.813, 1.022] | 0.792× [0.746, 0.834] |
| B | 16 | 4 | 215.68 / 0.42 | 286.52 / 0.30 | 0.748× [0.730, 0.793] | 0.690× [0.602, 0.950] |
| B | 16 | 8 | 227.68 / 0.58 | 285.47 / 0.67 | 0.737× [0.707, 0.831] | 0.703× [0.631, 0.837] |
| B | 32 | 1 | 207.22 / 0.43 | 272.07 / 0.28 | 0.759× [0.657, 0.867] | 0.778× [0.603, 0.967] |
| B | 32 | 2 | 399.35 / 0.32 | 484.62 / 0.22 | 0.825× [0.604, 0.856] | 0.681× [0.567, 0.813] |
| B | 32 | 4 | 350.18 / 0.61 | 520.90 / 0.35 | 0.612× [0.462, 0.717] | 0.583× [0.506, 0.652] |
| B | 32 | 8 | 460.12 / 0.60 | 612.53 / 0.44 | 0.753× [0.729, 0.926] | 0.763× [0.672, 0.886] |
| C | 16 | 1 | 44.60 / 0.58 | 58.90 / 0.48 | 0.705× [0.675, 0.869] | 0.809× [0.718, 0.858] |
| C | 16 | 2 | 73.60 / 0.69 | 69.86 / 0.57 | 0.739× [0.670, 0.870] | 0.777× [0.553, 0.831] |
| C | 16 | 4 | 193.01 / 0.43 | 95.51 / 0.99 | 0.787× [0.708, 2.161] | 0.776× [0.704, 2.089] |
| C | 16 | 8 | 88.96 / 2.44 | 167.69 / 1.61 | 0.752× [0.534, 0.880] | 0.751× [0.702, 0.818] |
| C | 32 | 1 | 101.30 / 0.52 | 253.44 / 0.22 | 0.744× [0.407, 0.877] | 0.693× [0.442, 0.774] |
| C | 32 | 2 | 137.21 / 0.69 | 160.53 / 0.49 | 0.758× [0.674, 0.837] | 0.745× [0.659, 0.789] |
| C | 32 | 4 | 297.35 / 0.58 | 385.33 / 0.47 | 0.761× [0.757, 0.850] | 0.816× [0.720, 0.877] |
| C | 32 | 8 | 280.92 / 1.95 | 290.47 / 1.48 | 0.967× [0.692, 1.080] | 0.787× [0.609, 1.420] |

## Four-way open-loop system comparison

Maximum tested rate requires all seven rounds to pass the frozen sustainability gate. Each cell gives offered k/s, then successful k/s / p99 ms / successful GPU share at that route's selected rate. A dash marks no qualifying rate.

| Group | Scenario | SLA ms | cpu_avx2_mt | raw_cupqc_fixed | hykem_sla_cupqc | hykem_sla_cuda_v2 |
|---|---|---:|---:|---:|---:|---:|
| A | Steady | 1 | 72 · 72.42 / 0.50 / 0.0% | — | 56 · 56.08 / 0.46 / 0.0% | 72 · 72.41 / 0.48 / 0.0% |
| A | Steady | 2 | 56 · 56.08 / 0.42 / 0.0% | 12 · 11.79 / 1.07 / 100.0% | 56 · 55.93 / 0.92 / 36.6% | 40 · 39.53 / 0.66 / 5.8% |
| A | Steady | 5 | 88 · 88.00 / 0.99 / 0.0% | 12 · 11.80 / 1.07 / 100.0% | 56 · 55.97 / 0.99 / 37.1% | 56 · 56.05 / 0.91 / 26.8% |
| A | Burst | 1 | 24 · 23.54 / 0.58 / 0.0% | — | — | 12 · 11.81 / 0.45 / 0.0% |
| A | Burst | 2 | 24 · 23.53 / 0.53 / 0.0% | — | 40 · 40.19 / 1.52 / 11.1% | 40 · 40.14 / 1.58 / 12.1% |
| A | Burst | 5 | 56 · 55.72 / 2.50 / 0.0% | 12 · 11.74 / 3.50 / 100.0% | 56 · 55.73 / 2.56 / 9.7% | 40 · 40.19 / 1.62 / 11.5% |
| B | Steady | 1 | 62.55 · 62.32 / 0.63 / 0.0% | — | 62.55 · 62.24 / 0.62 / 0.0% | 62.55 · 62.25 / 0.61 / 0.0% |
| B | Steady | 2 | 62.55 · 62.27 / 0.68 / 0.0% | 10.45 · 10.28 / 1.79 / 100.0% | 26.05 · 25.80 / 0.84 / 24.9% | 26.05 · 25.82 / 0.79 / 11.8% |
| B | Steady | 5 | 62.55 · 62.26 / 0.60 / 0.0% | 10.45 · 10.29 / 1.71 / 100.0% | 36.5 · 36.75 / 1.16 / 43.1% | 46.9 · 46.89 / 1.20 / 42.1% |
| B | Burst | 1 | 18.25 · 18.03 / 0.52 / 0.0% | — | 26.05 · 25.88 / 0.85 / 0.0% | 18.25 · 18.00 / 0.55 / 0.0% |
| B | Burst | 2 | 26.05 · 25.89 / 1.00 / 0.0% | — | 26.05 · 25.90 / 1.26 / 24.4% | 26.05 · 25.90 / 1.19 / 24.8% |
| B | Burst | 5 | 46.9 · 46.64 / 2.53 / 0.0% | 10.45 · 10.57 / 2.94 / 100.0% | 46.9 · 46.64 / 2.67 / 7.3% | 46.9 · 46.65 / 2.61 / 8.2% |

### Changes relative to raw cuPQC at the same offered rate

Each pair uses its highest shared all-pass rate. This comparison keeps offered load fixed.

| Group | Scenario | SLA ms | Treatment | Offered k/s | Goodput speedup, 95% CI | p99 speedup, 95% CI |
|---|---|---:|---|---:|---:|---:|
| A | Steady | 1 | hykem_sla_cupqc | — | — | — |
| A | Steady | 1 | hykem_sla_cuda_v2 | — | — | — |
| A | Steady | 2 | hykem_sla_cupqc | 12 | 1.003× [1.002, 1.005] | 2.978× [2.110, 3.197] |
| A | Steady | 2 | hykem_sla_cuda_v2 | 12 | 1.003× [1.002, 1.005] | 2.992× [2.767, 4.036] |
| A | Steady | 5 | hykem_sla_cupqc | 12 | 1.004× [1.003, 1.005] | 3.058× [2.843, 3.916] |
| A | Steady | 5 | hykem_sla_cuda_v2 | 12 | 1.004× [1.003, 1.005] | 3.171× [2.536, 3.515] |
| A | Burst | 1 | hykem_sla_cupqc | — | — | — |
| A | Burst | 1 | hykem_sla_cuda_v2 | — | — | — |
| A | Burst | 2 | hykem_sla_cupqc | — | — | — |
| A | Burst | 2 | hykem_sla_cuda_v2 | — | — | — |
| A | Burst | 5 | hykem_sla_cupqc | 12 | 1.004× [1.003, 1.006] | 4.325× [4.065, 4.667] |
| A | Burst | 5 | hykem_sla_cuda_v2 | 12 | 1.005× [1.003, 1.006] | 4.940× [4.332, 5.699] |
| B | Steady | 1 | hykem_sla_cupqc | — | — | — |
| B | Steady | 1 | hykem_sla_cuda_v2 | — | — | — |
| B | Steady | 2 | hykem_sla_cupqc | 10.45 | 1.007× [1.006, 1.012] | 2.490× [2.379, 2.850] |
| B | Steady | 2 | hykem_sla_cuda_v2 | 10.45 | 1.007× [1.006, 1.012] | 3.633× [3.389, 3.909] |
| B | Steady | 5 | hykem_sla_cupqc | 10.45 | 1.005× [1.004, 1.006] | 2.541× [2.333, 2.715] |
| B | Steady | 5 | hykem_sla_cuda_v2 | 10.45 | 1.006× [1.005, 1.007] | 3.414× [3.148, 4.210] |
| B | Burst | 1 | hykem_sla_cupqc | — | — | — |
| B | Burst | 1 | hykem_sla_cuda_v2 | — | — | — |
| B | Burst | 2 | hykem_sla_cupqc | — | — | — |
| B | Burst | 2 | hykem_sla_cuda_v2 | — | — | — |
| B | Burst | 5 | hykem_sla_cupqc | 10.45 | 1.004× [1.004, 1.005] | 2.953× [2.666, 3.560] |
| B | Burst | 5 | hykem_sla_cuda_v2 | 10.45 | 1.004× [1.004, 1.005] | 3.530× [3.280, 3.874] |

## Full TLS with raw cuPQC control

Five paired rounds use the same certificate, cipher suite, four-core budget, exporter and verified application records. The raw treatment uses a single fixed Eager flight with serial GPU then CPU key agreement.

| Group | Concurrency | Path | Handshakes/s | p50 / p99 ms | GPU share | Throughput vs raw, 95% CI | p99 speedup vs raw, 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|
| A | 64 | native_openssl_tls | 10261 | 4.25 / 6.42 | 0.0% | 1.241× [1.109, 1.254] | 1.442× [1.132, 1.518] |
| A | 64 | raw_cupqc_tls | 8361 | 5.10 / 8.83 | 100.0% | — | — |
| A | 64 | hykem_async_tls_sla_cupqc | 9230 | 4.53 / 7.71 | 20.5% | 1.117× [1.067, 1.183] | 1.144× [0.980, 1.364] |
| A | 64 | hykem_async_tls_sla_cuda_v2 | 9318 | 4.39 / 7.06 | 13.7% | 1.142× [1.035, 1.195] | 1.250× [1.088, 1.543] |
| A | 128 | native_openssl_tls | 9646 | 8.73 / 13.58 | 0.0% | 1.055× [0.970, 1.203] | 1.073× [0.923, 1.202] |
| A | 128 | raw_cupqc_tls | 9044 | 8.63 / 14.84 | 100.0% | — | — |
| A | 128 | hykem_async_tls_sla_cupqc | 9451 | 9.04 / 13.45 | 21.9% | 1.063× [1.007, 1.189] | 1.105× [0.968, 1.246] |
| A | 128 | hykem_async_tls_sla_cuda_v2 | 9163 | 8.87 / 13.61 | 16.8% | 1.046× [0.967, 1.136] | 1.055× [0.972, 1.129] |
| B | 64 | native_openssl_tls | 10026 | 4.51 / 7.05 | 0.0% | 1.393× [1.306, 1.593] | 1.740× [1.162, 2.098] |
| B | 64 | raw_cupqc_tls | 6791 | 6.45 / 11.33 | 100.0% | — | — |
| B | 64 | hykem_async_tls_sla_cupqc | 9379 | 4.77 / 6.87 | 28.3% | 1.367× [1.152, 1.444] | 1.581× [1.436, 1.963] |
| B | 64 | hykem_async_tls_sla_cuda_v2 | 9151 | 4.83 / 7.32 | 23.4% | 1.349× [1.154, 1.380] | 1.552× [1.352, 1.779] |
| B | 128 | native_openssl_tls | 9782 | 8.78 / 12.73 | 0.0% | 1.224× [1.175, 1.370] | 1.440× [1.129, 1.712] |
| B | 128 | raw_cupqc_tls | 7307 | 10.12 / 19.08 | 100.0% | — | — |
| B | 128 | hykem_async_tls_sla_cupqc | 9514 | 9.43 / 12.87 | 23.8% | 1.260× [1.130, 1.382] | 1.426× [1.116, 1.783] |
| B | 128 | hykem_async_tls_sla_cuda_v2 | 9254 | 9.61 / 14.63 | 21.3% | 1.241× [1.122, 1.324] | 1.371× [1.098, 1.597] |

## Full TLS with per-connection link delay

128 concurrent connections and five interleaved rounds per point. Each handshake BIO flight waits for RTT/2. The server phase spans receipt of ClientHello through emission of ServerHello and excludes artificial transit. Phase/wall is the median of per-connection shares. Phase/RTT uses nominal RTT, with no ratio at zero RTT.

| Group | RTT ms | Path | Handshakes/s | p50 / p99 ms | Server phase p50 µs | Phase / wall | Phase / RTT | Injected p50 ms | Process CPU µs/handshake |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0 | native_openssl_tls | 10196 | 8.63 / 12.07 | 64.9 | 0.82% | — | 0.00 | 403 |
| A | 0 | hykem_async_tls_sla_cupqc | 9444 | 9.17 / 13.18 | 1552.7 | 17.09% | — | 0.00 | 434 |
| A | 0 | hykem_async_tls_sla_cuda_v2 | 9486 | 9.22 / 13.59 | 1444.0 | 16.54% | — | 0.00 | 438 |
| A | 1 | native_openssl_tls | 9131 | 11.08 / 17.40 | 68.0 | 0.63% | 6.80% | 1.50 | 433 |
| A | 1 | hykem_async_tls_sla_cupqc | 9727 | 11.25 / 13.76 | 559.9 | 4.94% | 55.99% | 1.50 | 416 |
| A | 1 | hykem_async_tls_sla_cuda_v2 | 9674 | 11.43 / 13.23 | 781.1 | 6.84% | 78.11% | 1.50 | 422 |
| A | 10 | native_openssl_tls | 5907 | 18.55 / 21.74 | 65.8 | 0.37% | 0.66% | 15.00 | 428 |
| A | 10 | hykem_async_tls_sla_cupqc | 5625 | 19.03 / 22.26 | 659.9 | 3.56% | 6.60% | 15.00 | 463 |
| A | 10 | hykem_async_tls_sla_cuda_v2 | 5680 | 18.98 / 22.35 | 854.8 | 4.33% | 8.55% | 15.00 | 464 |
| B | 0 | native_openssl_tls | 9790 | 8.89 / 12.89 | 70.8 | 0.88% | — | 0.00 | 417 |
| B | 0 | hykem_async_tls_sla_cupqc | 9540 | 9.31 / 13.15 | 1511.8 | 17.14% | — | 0.00 | 437 |
| B | 0 | hykem_async_tls_sla_cuda_v2 | 9550 | 9.36 / 13.13 | 1593.0 | 17.37% | — | 0.00 | 441 |
| B | 1 | native_openssl_tls | 9986 | 11.31 / 12.78 | 71.6 | 0.64% | 7.16% | 1.50 | 413 |
| B | 1 | hykem_async_tls_sla_cupqc | 9191 | 12.13 / 13.64 | 729.6 | 6.12% | 72.96% | 1.50 | 438 |
| B | 1 | hykem_async_tls_sla_cuda_v2 | 9598 | 11.92 / 14.04 | 673.5 | 5.79% | 67.35% | 1.50 | 432 |
| B | 10 | native_openssl_tls | 5658 | 19.00 / 24.44 | 70.4 | 0.40% | 0.70% | 15.00 | 462 |
| B | 10 | hykem_async_tls_sla_cupqc | 5597 | 19.21 / 22.49 | 811.7 | 4.23% | 8.12% | 15.00 | 478 |
| B | 10 | hykem_async_tls_sla_cuda_v2 | 5569 | 19.11 / 22.36 | 710.5 | 3.85% | 7.11% | 15.00 | 482 |

[cupqc_events CSV](v8_sm89_cupqc_events.csv) · [gpu_colocation CSV](v8_sm89_gpu_colocation.csv) · [system_open_loop CSV](v8_sm89_system_open_loop.csv) · [system_tls CSV](v8_sm89_system_tls.csv) · [tls_rtt CSV](v8_sm89_tls_rtt.csv)

## 图表与复现

Fig 5 的四个端到端面板使用 V8 对应三方对照，Fig 6 的系统消融使用独立四方配对数据。已发布所有配对轮次和代价表。[闭合批量 CSV](v8_sm89_cupqc_overlap.csv) · [三方开放到达 CSV](v8_sm89_cupqc_open_loop.csv) · [三方 TLS CSV](v8_sm89_cupqc_tls.csv)

- Fig 5 为紧凑工作区和 CUDA Event 前后对照，含八流摘要。[PDF](figures_sm89/fig5_cupqc_comparison.pdf) · [PNG](figures_sm89/fig5_cupqc_comparison.png) · [LaTeX](figures_sm89/fig5_cupqc_comparison.tex)
- Fig 6 为四方系统消融、多流配对吞吐与 p99、RTT 完整握手。[PDF](figures_sm89/fig6_system_stack_and_rtt.pdf) · [PNG](figures_sm89/fig6_system_stack_and_rtt.png) · [LaTeX](figures_sm89/fig6_system_stack_and_rtt.tex)
- 目标机装有兼容 cuPQC SDK 后，一键套件会重校准并生成 Fig 1–6。[运行器](../scripts/run_arch_suite.py) · [RTX 5090 迁移手册](../docs/RTX5090_MIGRATION.md)

## 后续证据 · 2026-12-12 · 五档消融与开放到达

五档合表已纳入反向拆分二期。B=128 反向 p50 从一期 931.8 µs 降至 587.9 µs，两次采集的独立置信区间包含 1×。四核 HKDF 并行的 p99 回归使正式收尾继续采用内联。开放到达正式九组中，5 ms 的 Steady、Burst、Load-Shift 反向档分别到达 88、72、72k/s。严格逐组对比，7/9 组达到或超过同日 CPU。 [反向拆分二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

## 后续证据 · 2026-12-12 · Group A 反向拆分三期 TLS

三期复用 V8 的内存 BIO RTT 注入，在 64/128 并发与 0/1 ms 模拟 RTT 下补齐反向架构对照。128 并发反向的吞吐与 p99 为 8,921 hs/s 和 14.888 ms（0 ms）、9,025 hs/s 和 14.764 ms（1 ms），两档均为 CPU 回退。单独的原型 HKDF 消融未复现稳定端到端增益。 [三期报告](exp_reverse_split/report_tls_sm89.md) · [正式逐轮 CSV](exp_reverse_split/tier4_v3_tls_handshake.csv)
