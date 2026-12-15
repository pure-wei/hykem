# HyKEM 论文外部对照的来源与边界

2026-12-15。范围为论文第 4.6、4.7 节的 TCP 同机实测、异构封装和混合握手。限于两项相关研究与两个可运行 TLS 库。

[同机对照](#同机对照) · [封装](#封装) · [握手](#握手) · [局限](#局限) · [判断](#判断) · [来源](#来源)

## 同机对照

两套库均完成了与 OpenSSL 4.1.0 客户端的 X25519MLKEM768 握手。每档各 7 轮，每轮 1,024 次。服务端实现是变量，保留同一客户端、协议、证书、并发、两端 CPU 预算与成功条件。AWS-LC 继承了 BoringSSL 和 OpenSSL 的部分代码，两套对照有共同来源。版本以测量用提交为准。[Google (2026/12)，源码](https://github.com/google/boringssl/tree/baf9b7195fd3dd7550003659fb036d5d56a16af7) · [AWS (2026/12)，项目说明](https://github.com/aws/aws-lc/tree/f99c2bf7b0e1367a76aabb60488e176df34826dc)

[原始记录](../results/v10_sm89/tcp_external.csv) · [同轮配对区间](../results/v10_sm89/tcp_external_paired.csv) · [复现实验](../results/v10_sm89/README.md)

## 封装

AsyncGBP+ 的 Kyber768 CCAKEM 封装在 RTX 3070 上同时呈现批时延和吞吐增长。表 IV 中 46 块 × 32 线程与 184 块 × 256 线程分别为 309.47 和 1,251.75 千次/s、4.76 和 37.63 ms。[Bian 等 (2025/02)，表 III、IV](https://zhengfangyu.github.io/assets/papers/TC2024.pdf#page=11)

```text
KERNEL THROUGHPUT AND LATENCY OF KYBER768
Kyber768 的核函数吞吐和时延
```

中国科学院大学等机构的研究给出了单原语基准。HyKEM 的 [A 组 CUDA Event 表](../results/v8_sm89_report.md#scratch-allocation-and-isolated-cuda-events) 取 7 轮中位数，批量从 1 增至 128 时，ML-KEM-768 的核时延从 49.15 增至 80.53 μs。文献与本机均可观察到扩大批量会增加一次发射的等待，但算法、批量、GPU 不同。本文固定批消融没有使用 AsyncGBP+ 代码。

## 握手

在标准 CCA 组中，Chen 等的 A/B/C 三组开销依次上升。选取表 2 的 Intel i7-1165G7 虚拟机，客户端每连接用户时间均值与 95% 区间半宽为 721.81 ± 15.74、953.15 ± 19.64、3,134.90 ± 40.47 μs。未使用其 CPA 改造组。[Chen 等 (2025/12)，第 4.2 节、表 2、附录 B](https://www.mdpi.com/1099-4300/27/12/1242#tbl2-entropy-27-01242)

```text
user time/connection
每条连接的用户态 CPU 时间
```

国防科技大学团队使用 OpenSSL 的 s_time 客户端。本文[历史内存 BIO 记录](../results/v5_sm89_tls_handshake.csv)筛选 `mode=hykem_async_tls_sla`、`concurrency=128`，每轮 512 条，取 5 轮 `process_cpu_us_per_handshake` 中位数为 431.85、458.16、2,270.70 μs。涵盖双端和进程内其他线程。C 组全部回退 CPU。此处仅比较排序。

## 局限

以上文献数值来自原表，均未复跑。未核实动态被引次数。两套同机外部库的比较限定在 A 组、WSL2 回环和固定客户端。不同密码实现、运行时及调度开销一同变化。每档 7 轮区间未校正多重比较，不能由一个区间推论在所有负载下领先。

## 判断

建议将论文表 6 作为不同服务端之间的直接对照，表 5 作为同一后端的机制消融。4.7 节说明相近工作的测量尺度，不能据此计算跨论文加速比。

核查记录为 Codex，execution_location=Unknown，capabilities=web、仓库文件及本机实验，audit_mode=parallel-subagents。分别核查异构封装和混合握手来源，再逐项复核原表与本机记录。

## 来源

- [AsyncGBP+, 2025/02] Yi Bian, Fangyu Zheng, Yuewu Wang et al. “AsyncGBP+: Bridging SSL/TLS and Heterogeneous Computing Power With GPU-Based Providers.” IEEE Transactions on Computers 74(2), 356–370. [DOI](https://doi.org/10.1109/TC.2024.3477987)
- [Chen, 2025/12] Jinrong Chen, Wei Peng, Yi Wang, Yutong Bian. “On the Security and Efficiency of TLS 1.3 Handshake with Hybrid Key Exchange from CPA-Secure KEMs.” Entropy 27(12), 1242. [DOI](https://doi.org/10.3390/e27121242)
- [BoringSSL, 2026/12] Google. “BoringSSL.” [Commit baf9b7195fd3](https://github.com/google/boringssl/commit/baf9b7195fd3dd7550003659fb036d5d56a16af7)
- [AWS-LC, 2026/12] Amazon Web Services. “AWS-LC.” [Commit f99c2bf7b0e1](https://github.com/aws/aws-lc/commit/f99c2bf7b0e1367a76aabb60488e176df34826dc)
