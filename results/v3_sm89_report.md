# HyKEM V3 Group A · sm_89

本轮从 `3f072e2` 起步，在 2026-12-02（Asia/Shanghai）使用 RTX 4070 Ti SUPER、驱动 621.01、WSL2、CUDA 12.6.20、OpenSSL 4.1.0 和 liboqs 0.16.0。四物理核运行掩码为 `0,2,4,6`。原项目 CTest 全部通过，新增 双槽位资源验证和 TLS 路径后共 9/9。 V3 工作树及实测配置 SHA-256 为 `6cf1cdb693d94ef69edbee2041d92609bac1917e6c3e5d4dd5715b65594da834`。 [CTest 日志](v3_sm89_ctest.log)

## 闭合批量与 Tx

V2 CPU 的 Tx 是每请求 X25519 区间之和除以活跃 worker 数，GPU Tx 是整批墙钟，含唤醒、任务不均衡和汇合。两者均走 `ecdhe_keygen()` 和 `ecdhe_derive()`，每次新建相同的 EVP 上下文并生成新密钥。V2 的池在启动时已常驻四个后台 worker，协调线程只发起工作和等待。V3 将协调线程固定在第 4 核并参与每批首个工作块，只创建三个后台 worker。后台在线程间通过条件变量休眠，使用外置的块大小动态领取请求。Tx service 和 dispatch/imbalance 分列，后者等于 GPU 整批墙钟减去按活跃 worker 归一化的服务时间。 [V2 CSV](v2_sm89_overlap.csv) · [V3 CSV](v3_sm89_overlap.csv) · [固定分工消融](v3_ablation/overlap_caller_striped.csv)

V1 冻结配置保持原样。两侧均为七轮的中位数。阶段单位 µs/批，成功吞吐为请求/s。

| B | CPU Tx service V2→V3 | Graph Tx wall V2→V3 | V3 Graph Tx service / 调度剩余 | CPU p50 V2→V3 | Graph p50 V2→V3 | Graph p99 V2→V3 | Graph 吞吐 V2→V3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 141.0 → 137.9 | 329.3 → 227.9 | 141.5 / 86.8 | 320.7 → 243.6 | 411.1 → 301.4 | 731.4 → 535.2 | 35267.1 → 49495.2 |
| 32 | 275.9 → 277.2 | 467.6 → 368.0 | 272.9 / 91.3 | 495.5 → 407.4 | 576.2 → 473.9 | 983.8 → 748.4 | 51626.1 → 65455.9 |
| 64 | 534.0 → 540.6 | 748.0 → 627.8 | 537.5 / 88.7 | 811.8 → 738.0 | 902.8 → 773.8 | 1363.0 → 977.9 | 67330.6 → 80731.1 |
| 128 | 1067.6 → 1062.8 | 1349.7 → 1163.5 | 1069.4 / 92.7 | 1471.9 → 1377.2 | 1592.3 → 1404.3 | 2113.2 → 1707.1 | 79207.2 → 89251.0 |

| B | Graph/CPU 配对 p50 加速比 | Graph/CPU 配对吞吐比 |
|---:|---:|---:|
| 16 | 0.804× [0.777, 0.823] | 0.789× [0.776, 0.801] |
| 32 | 0.873× [0.846, 0.888] | 0.865× [0.842, 0.904] |
| 64 | 0.968× [0.907, 0.972] | 0.967× [0.932, 0.970] |
| 128 | 0.990× [0.978, 0.995] | 0.988× [0.975, 1.005] |

区间为对七轮进行 20,000 次配对 bootstrap 得到的 95% 区间。冻结矩阵内没有一个桶的配对 p50 与吞吐同时反超 CPU。

## B=128 Kernel Event

V2 的起止 Event 位于 Graph 两侧，跨度包括 Graph 节点开始前及结束后的边界间隔。V3 把 Kernel 起止 Event 放入每个槽位对应的 Graph，另外保留 outer、front 和 tail。H2D 和 D2H 照常计入 Tg。每个闭合批次在结束前检查 wipe completion，且两个 Kernel Event 都早于 D2H 和 cudaMemset；这一顺序与同槽位的 generation 检查排除了前批擦除和跨批计时。

| 同机 B=128 对照 | Kernel µs | 口径 |
|---|---:|---|
| V2 归档闭合 Graph | 343.7 | Graph 外部，轮均值的中位数 |
| V2 同机 B=128 复测 | 99.3 | Graph 外部，轮均值的中位数 |
| V3 完整闭合矩阵 Graph | 234.6 | Graph 内部，轮均值的中位数 |
| V3 B=128 分阶段 Graph | 105.0 | Graph 内部，轮均值的中位数 |
| V3 B=128 无 X25519 单独重放 | 138.2 | Graph 内部，48 次采样中位数 |

完整矩阵 B=128 的 Graph outer 中位数为 239.4 µs，front 和 tail 分别为 4.4、1.3 µs。独立重放单样本范围为 78.3–351.5 µs，完整矩阵 GPU 串行对照轮均值范围为 101.8–378.3 µs。事件边界存在偏差，主要跳变仍出现在 CUDA 设备区间，包括无 ECDHE 的对照。B=128 分阶段复测对应 Hash 53.5 µs、MatrixGen 29.2 µs、Noise 10.3 µs、NTT-Fused 8.7 µs。Nsight Compute 在本机返回 `ERR_NVGPUCTRPERM`。现有证据无法将剩余波动唯一归因于 WSL2 GPU 调度、设备共用负载或频率。 Nsight Systems 仅采得 CUDA 主机 API。GraphLaunch 和 MemsetAsync 的提交 p99 为 291.94 和 73.74 µs，导出的数据库缺少 GPU kernel activity。 [计数器探测](v3_sm89_ncu_permission.log) · [CUDA 主机时间线摘要](v3_sm89_b128_runtime_trace.md) [V2 B=128 复测](v3_sm89_b128_v2_control.csv) · [B=128 阶段复测](v3_sm89_b128_overlap_events.csv) · [独立 Event](v3_sm89_graph_events.csv)

## 开放到达下的可持续吞吐

同一个预生成泊松到达时刻序列供三种策略复用。Steady 是恒定强度，Burst 是周期性高峰，Load-Shift 是低→高→低。协调线程按计划时刻入队并记录实际提交偏差。迟到的请求仍进入样本，端到端时延从计划时刻算起，包含超时和拒收。四核预算下有三个常驻后台线程，协调线程执行实际工作并处理到达，未为发生器增加线程。每组有三个轮次、每轮 120 ms 到达窗口，吞吐分母还包含排空。队列后四分之一相比前一四分之一的平均未完成数增长超过 12，或成功率低于 99%，均判为 unstable。可持续配置要求三轮均稳定、p99 达标且超时率不超过 1%。下表使用满足这些条件的最高测试到达率。每格报告成功吞吐与端到端 p99 的三轮中位数，以及名义发压速率。Load-Shift 在 2 ms SLA 下，混合策略将通过的最高测试发压档位从 12k 提升至 24k 请求/s。Steady 在 1 ms SLA 下，CPU 的通过档位为 40k，混合策略为 24k。 [原始 CSV](v3_sm89_open_loop.csv) · [逐请求跟踪样本](v3_sm89_arrival_trace_sample.csv) · [压测配置](../configs/bench_open_loop.conf) · [sm_89 代价模型](../configs/cost_model_sm89.yaml)

| 负载 | p99 上限 µs | CPU 成功/s · p99 µs · 发压/s | 固定 GPU 成功/s · p99 µs · 发压/s | SLA 混合 成功/s · p99 µs · 发压/s |
|---|---:|---:|---:|---:|
| Steady | 1000 | 39,623 · 671 · 40,000 | — | 23,464 · 789 · 24,000 |
| Steady | 2000 | 39,644 · 649 · 40,000 | 23,452 · 1,512 · 24,000 | 39,607 · 971 · 40,000 |
| Steady | 5000 | 39,614 · 664 · 40,000 | 23,407 · 1,681 · 24,000 | 39,622 · 908 · 40,000 |
| Burst | 1000 | 11,729 · 645 · 12,000 | — | — |
| Burst | 2000 | 23,716 · 1,788 · 24,000 | 11,701 · 1,451 · 12,000 | 23,739 · 1,466 · 24,000 |
| Burst | 5000 | 40,180 · 3,721 · 40,000 | 40,081 · 4,345 · 40,000 | 40,151 · 3,459 · 40,000 |
| Load-Shift | 1000 | 11,819 · 559 · 12,000 | — | 11,819 · 714 · 12,000 |
| Load-Shift | 2000 | 11,822 · 577 · 12,000 | 11,808 · 1,027 · 12,000 | 23,853 · 923 · 24,000 |
| Load-Shift | 5000 | 23,847 · 1,431 · 24,000 | 11,800 · 1,050 · 12,000 | 23,846 · 1,130 · 24,000 |

横线表示当前测量网格内没有三轮同时满足条件的配置。代价模型使用七轮闭合数据的阶段中位数与 CPU/GPU p95，在线决策仅访问公开组、队列/等待、活跃槽和该代价表。调度策略支持低负载 CPU 回退与两个 GPU 槽位；实际卸载比例、排队时延、超时率、CPU 核时/请求均保留逐轮 CSV。

| 负载 | SLA µs | 策略 | GPU 卸载 | p50 / p95 / p99 µs | 超时率 | CPU core-µs/请求 |
|---|---:|---|---:|---:|---:|---:|
| Steady | 1000 | `cpu_avx2_mt` | 0.0% | 330 / 566 / 671 | 0.00% | 62.1 |
| Steady | 1000 | `sla_hybrid` | 10.5% | 281 / 542 / 789 | 0.27% | 73.4 |
| Steady | 2000 | `cpu_avx2_mt` | 0.0% | 324 / 536 / 649 | 0.00% | 62.5 |
| Steady | 2000 | `fixed_batch_gpu` | 100.0% | 937 / 1367 / 1512 | 0.00% | 79.1 |
| Steady | 2000 | `sla_hybrid` | 26.8% | 415 / 824 / 971 | 0.00% | 64.5 |
| Steady | 5000 | `cpu_avx2_mt` | 0.0% | 326 / 557 / 664 | 0.00% | 62.1 |
| Steady | 5000 | `fixed_batch_gpu` | 100.0% | 1030 / 1501 / 1681 | 0.00% | 77.8 |
| Steady | 5000 | `sla_hybrid` | 25.5% | 427 / 793 / 908 | 0.00% | 64.7 |
| Burst | 1000 | `cpu_avx2_mt` | 0.0% | 299 / 558 / 645 | 0.00% | 75.8 |
| Burst | 2000 | `cpu_avx2_mt` | 0.0% | 695 / 1514 / 1788 | 0.11% | 63.2 |
| Burst | 2000 | `fixed_batch_gpu` | 100.0% | 554 / 1209 / 1451 | 0.00% | 79.4 |
| Burst | 2000 | `sla_hybrid` | 17.1% | 490 / 1166 / 1466 | 0.00% | 62.8 |
| Burst | 5000 | `cpu_avx2_mt` | 0.0% | 1657 / 3368 / 3721 | 0.00% | 57.1 |
| Burst | 5000 | `fixed_batch_gpu` | 100.0% | 1179 / 3751 / 4345 | 0.00% | 55.9 |
| Burst | 5000 | `sla_hybrid` | 8.0% | 1214 / 2984 / 3459 | 0.00% | 56.9 |
| Load-Shift | 1000 | `cpu_avx2_mt` | 0.0% | 239 / 431 / 559 | 0.00% | 77.9 |
| Load-Shift | 1000 | `sla_hybrid` | 9.6% | 265 / 592 / 714 | 0.00% | 79.5 |
| Load-Shift | 2000 | `cpu_avx2_mt` | 0.0% | 245 / 467 / 577 | 0.00% | 77.3 |
| Load-Shift | 2000 | `fixed_batch_gpu` | 100.0% | 536 / 889 / 1027 | 0.00% | 79.4 |
| Load-Shift | 2000 | `sla_hybrid` | 23.1% | 424 / 809 / 923 | 0.00% | 64.0 |
| Load-Shift | 5000 | `cpu_avx2_mt` | 0.0% | 575 / 1253 / 1431 | 0.00% | 61.9 |
| Load-Shift | 5000 | `fixed_batch_gpu` | 100.0% | 616 / 953 / 1050 | 0.00% | 81.1 |
| Load-Shift | 5000 | `sla_hybrid` | 22.1% | 424 / 956 / 1130 | 0.00% | 63.5 |

## TLS 1.3 内存 BIO 与 V4 边界

OpenSSL 4.1 的 `ssl_encapsulate()` 通过 EVP 获取混合 KEM，两遍接口先查询输出长度再生成 ServerHello 密钥份额和原始 premaster secret。V3 在独立的服务端 `OSSL_LIB_CTX` 中用软属性首选注册 Group A 的自定义 KEYMGMT/KEM。客户端和证书、签名、TLS transcript、TLS key schedule、记录层仍使用 OpenSSL。尺寸查询即时返回，实际封装由 `SSL_MODE_ASYNC` 下的 `ASYNC_pause_job()` 挂起，协调线程轮询 HybridScheduler 后恢复。仅 TLS 所需的原始拼接秘密和份额返回 libssl；调度器附带的原型 HKDF 结果由 RAII 清理。 [OpenSSL 4.1 EVP 调用点](https://github.com/openssl/openssl/blob/openssl-4.1.0/ssl/s3_lib.c#L5607) · [OpenSSL ASYNC 模式文档](https://docs.openssl.org/master/man3/SSL_CTX_set_mode/)

CTest 验证 16 条原生并发 BIO 会话，以及 24 条调度器 GPU Provider 会话。24 条均实际提交并产生 WANT_ASYNC，双 GPU 槽均被占用，证书与主机名校验、协商组/套件、双方 exporter 和双向应用记录均通过。Provider 参数生成接受 OpenSSL 4.1 的空 internal group name；OpenSSL 要求封装和解封装 dispatch 项成对注册，此服务端 Provider 不导入私钥，解封装入口拒绝请求。两个 SSL 库上下文分别读取证书与私钥。初版共享 EVP_PKEY 导致跨库上下文 provider 导出缓存释放错误；修复后新增测试连续重复通过 20 次。 [验收日志](v3_sm89_ctest.log)

V4 的 Group B/C 迁移需要增加各自 KEYMGMT 组 ID/格式和 KEM 实现，按组提供 GPU 支持和代价表。当前 Group B/C 继续走原生 OpenSSL TLS，scheduler 的非 Group A 工作走 CPU。开放到达测试使用混合原语而非 TLS 握手，完整多连接握手吞吐与 5090 实机验证留给后续评测。

## 后续证据 · 2026-12-12 · 同批重叠与准入

Group A 的新档位把 ML-KEM 留在四核 CPU，把 X25519 放上 GPU。已到达的反向批量至少为 32，低深度、预算不足或槽位忙时直接尝试 CPU 派发。闭合双指标的 95% CI 交叉对 CPU 为 B=64、对正向拆分为 B=32。 [反向拆分二期报告](exp_reverse_split/report_sm89.md#二期实测--2026-12-12)

## 后续证据 · 2026-12-12 · Group A 反向拆分三期 TLS

反向 SLA 的最小批量 48、GPU 预留 2,000 µs 应用于完整 TLS。64/128 并发与 0/1 ms 模拟 RTT 的正式四档中，28 个反向轮次 GPU 提交均为零。GPU 端的双槽完成则由独立的正确性 fixture 验证，128 并发时两槽各完成 64 条握手。 [三期报告](exp_reverse_split/report_tls_sm89.md) · [16/16 CTest 与 20 轮 TLS 日志](exp_reverse_split/tier4_v3_tls_ctest.log)
