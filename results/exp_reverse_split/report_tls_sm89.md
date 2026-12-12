# Group A 反向拆分三期 · 完整 TLS 1.3

2026-12-12，实验分支 `exp/reverse-split-x25519-gpu`，基于二期 `801c6e4`。在 RTX 4070 Ti SUPER（sm_89）上，反向拆分通过了 GPU 完整握手和双槽门禁。正式四档共 28 个反向轮次，GPU 提交与成功卸载均为 **0.0%**。128 并发的反向路径相对原生 OpenSSL 的配对吞吐比为 **1.013×**（0 ms）和 **1.000×**（1 ms），两档区间均包含 1×。这些数据衡量 CPU 回退的完整握手开销，GPU 反向拆分的端到端收益仍待有实际卸载的 TLS 负载验证。 [正式逐轮 CSV](tier4_v3_tls_handshake.csv)

## 接口与验证

三方运行相同的 Group A、`TLS_AES_256_GCM_SHA384`、服务端证书与主机名检查、双方 exporter 校验及双向应用记录校验。异步路径的服务端 `OSSL_LIB_CTX` 注册自定义 KEYMGMT/KEM Provider。待处理的 `SSL_MODE_ASYNC` 作业通过 `ASYNC_pause_job()` 挂起，由所属 BIO worker 的就绪队列恢复。正向 GPU 路由执行 CPU X25519 与 GPU ML-KEM，反向 GPU 路由执行 GPU X25519 与 CPU liboqs AVX2 ML-KEM。TLS 模式返回 `ML-KEM ct || X25519 pub` 与原始 `ML-KEM ss || X25519 ss`，跳过原型 HKDF。OpenSSL 4.1 继续执行 TLS key schedule、transcript、证书签名与验证以及记录层。现有公钥模数检查、新鲜随机数、槽位 generation 校验及 RAII/设备清零沿用原路径。

Release 构建无告警。固定四物理核的 CTest **16/16**，`tls_reverse_split` 连续 **20/20**。测试单独积齐一个并发窗口，使用最大桶 64 的正确性 fixture，经 SLA 调度器提交。64 并发的两个槽位分别完成 64/0 条握手，128 并发完成 **64/64**，实际触发 `SSL_ERROR_WANT_ASYNC`。客户端证书和主机名校验、双方协商组与 exporter、双向应用记录均通过。 [验收日志](tier4_v3_tls_ctest.log)

## 四档正式配对

环境为 AMD Ryzen 7 9700X、WSL2 6.6.87.2、NVIDIA 驱动 621.01、CUDA 12.8.1、OpenSSL 4.1.0、liboqs 0.16.0，`taskset -c 0,2,4,6` 固定 4 核和 4 个 BIO worker。四档各启动独立进程，每档按 7 轮轮换顺序，每路每轮 512 条已校验连接，合计 **43,008** 条，无超时或进程异常。0/1 ms 是每连接独立注入的内存 BIO 模拟 RTT。每个握手 flight 注入 RTT/2，完整握手计时从连接窗口接入至应用记录校验。异步路径共用事件驱动线程池，沿用 5 ms 调度规划预算。反向默认最小批量 48、GPU 预留 2,000 µs，正式测试照常执行 CPU 回退。并发窗口统计活跃连接，GPU 准入统计已到达且可调度的服务端请求。 [反向代价表](../../configs/cost_model_sm89_reverse.yaml) · [正式逐轮 CSV](tier4_v3_tls_handshake.csv)

各格为 **握手/秒 / p50 / p95 / p99（ms）/ 成功 GPU 份额**，采用逐轮中位数。

| 并发 | RTT ms | 原生 OpenSSL | 正向拆分 TLS | 反向拆分 TLS |
|---:|---:|---|---|---|
| 64 | 0 | 9,650 / 4.823 / 6.775 / 7.253 / 0.0% | 8,900 / 4.876 / 6.948 / 7.808 / 10.2% | 9,055 / 4.814 / 6.776 / 7.658 / 0.0% |
| 128 | 0 | 9,027 / 9.699 / 14.020 / 15.578 / 0.0% | 8,870 / 9.837 / 13.370 / 14.433 / 16.2% | 8,921 / 9.553 / 13.221 / 14.888 / 0.0% |
| 64 | 1 | 9,312 / 6.027 / 7.328 / 7.553 / 0.0% | 8,549 / 6.231 / 7.783 / 8.243 / 2.7% | 8,774 / 6.072 / 7.795 / 8.045 / 0.0% |
| 128 | 1 | 9,075 / 12.366 / 15.386 / 15.706 / 0.0% | 8,550 / 12.552 / 15.649 / 16.320 / 8.8% | 9,025 / 12.273 / 14.224 / 14.764 / 0.0% |

比值为同轮反向值除以对照值，吞吐越大越好，延迟越小越好。点估计为 7 个同轮比值的中位数。95% CI 对这 7 个比值按轮有放回重采样，每次抽取 7 项并取中位数，使用 NumPy `default_rng(203)` 每项重置种子、20,000 次重采样及 2.5%/97.5% 分位。该方法保留轮内配对。

| 并发 | RTT ms | 对照 | 吞吐比 [95% CI] | p50 比 [95% CI] | p99 比 [95% CI] |
|---:|---:|---|---|---|---|
| 64 | 0 | 原生 | 0.952× [0.919, 1.003] | 0.998× [0.974, 1.042] | 1.010× [0.816, 1.123] |
| 64 | 0 | 正向 | 1.008× [0.979, 1.022] | 0.977× [0.974, 1.016] | 0.914× [0.890, 1.150] |
| 128 | 0 | 原生 | 1.013× [0.969, 1.044] | 1.002× [0.968, 1.026] | 0.942× [0.917, 0.987] |
| 128 | 0 | 正向 | 1.006× [0.963, 1.061] | 0.980× [0.961, 1.007] | 1.025× [1.017, 1.082] |
| 64 | 1 | 原生 | 0.949× [0.885, 0.966] | 1.023× [0.980, 1.076] | 1.152× [0.982, 1.192] |
| 64 | 1 | 正向 | 0.995× [0.972, 1.044] | 0.982× [0.946, 1.024] | 1.019× [0.966, 1.039] |
| 128 | 1 | 原生 | 1.000× [0.924, 1.016] | 0.986× [0.969, 1.015] | 0.940× [0.881, 1.106] |
| 128 | 1 | 正向 | 1.053× [0.993, 1.075] | 0.974× [0.953, 1.019] | 0.955× [0.869, 1.059] |

64 并发 / 1 ms 下，反向回退的吞吐显著低于原生。128 并发 / 0 ms 下，反向回退的 p99 低于原生、高于正向。四档均未确认反向路径吞吐领先正向或原生。

## 协商窗口与 Amdahl 估算

下表为 128 并发，单位依次为 **服务端协商 p50 µs / 每连接协商占墙时比例中位数 / 证书验证 p50 µs / 每次握手 worker CPU µs**。服务端协商从收到 ClientHello 到发出 ServerHello，异步两路还计入其中的排队和恢复。该区间之外还包括证书处理、其余握手 flight、记录层、BIO 调度与记录校验。

| RTT ms | 原生 | 正向 | 反向 | 原生时延的 Amdahl 情景 |
|---:|---|---|---|---:|
| 0 | 70.5 / 0.818% / 38.2 / 440.6 | 1539.5 / 16.926% / 38.7 / 443.7 | 1284.7 / 13.841% / 39.0 / 449.1 | 1.0049× |
| 1 | 71.4 / 0.597% / 37.9 / 432.9 | 570.1 / 4.466% / 38.5 / 446.4 | 561.4 / 4.491% / 38.6 / 430.9 | 1.0036× |

二期 B=128 的同轮协商批 p50 加速为 2.470×。用原生 TLS 中整段服务端协商占比 `f` 代入 `1 / (1 − f + f / 2.470)`，并假设其他耗时和调度不变，得到上表的单连接时延估算。整段协商比可卸载计算的范围更广，该估算显示相同加速如何被完整握手稀释。实际四档反向 GPU 份额为零，测到的比值由主机路径和排队决定。吞吐还取决于四核利用率及不同连接之间的重叠。 [二期闭合批量](report_sm89.md#二期实测--2026-12-12)

## 原型 HKDF 消融

独立于正式三方测试，在 128 并发下按同一轮换方式比较反向路径是否额外执行原型 HKDF。两路均把相同语义的原始秘密交给 TLS，均保持相同反向准入与 0.0% GPU 份额。下表绝对值为 **握手/秒 / p99 ms**，配对比使用省略 HKDF 的值除以执行 HKDF 对照的值。

| RTT ms | 测次 | 额外执行 HKDF | 省略 HKDF | 吞吐比 [95% CI] | p99 比 [95% CI] |
|---:|---|---|---|---|---|
| 0 | 首测 | 9,186 / 14.251 | 8,798 / 14.168 | 0.996× [0.930, 1.059] | 0.977× [0.924, 1.112] |
| 1 | 首测 | 8,989 / 15.777 | 7,958 / 17.177 | 0.882× [0.850, 0.956] | 1.151× [1.027, 1.211] |
| 1 | 独立复测 | 9,176 / 14.571 | 9,084 / 15.759 | 0.997× [0.929, 1.025] | 0.965× [0.924, 1.165] |

0 ms 的两个区间均包含 1×。1 ms 首测出现吞吐与 p99 回退，独立复测的两个区间均包含 1×，当前数据未确认省略原型 HKDF 带来可复现的端到端收益。TLS 接口保留原始秘密模式，让 OpenSSL 独占 TLS 密钥派生。 [首测 CSV](tier4_v3_tls_hkdf_ablation.csv) · [独立复测 CSV](tier4_v3_tls_hkdf_recheck.csv)

## 复现

使用已配置的 Release CUDA 构建，启用 `HYKEM_TEST_CUDA=ON`，复用仓库的固定证书。正向代价表从同一二期闭合 CSV 校准。

```bash
cmake --build build-reverse --parallel
taskset -c 0,2,4,6 ctest --test-dir build-reverse --output-on-failure
taskset -c 0,2,4,6 ctest --test-dir build-reverse -R '^tls_reverse_split$' \
  --repeat until-fail:20 --output-on-failure

tmp=$(mktemp -d)
data=results/exp_reverse_split
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend cuda_v2 \
  --input "$data/tier4_v2_closed_overlap.csv" --output "$tmp/forward.yaml"
bench=(build-reverse/bench_tls_handshake --group X25519MLKEM768 \
  --model "$tmp/forward.yaml" --reverse-model configs/cost_model_sm89_reverse.yaml \
  --connections 512 --rounds 7)
for rtt in 0 1; do
  for concurrency in 64 128; do
    taskset -c 0,2,4,6 "${bench[@]}" --concurrency "$concurrency" --rtt-ms "$rtt" \
      --output "$tmp/tls-$rtt-$concurrency.csv"
  done
done
for rtt in 0 1; do
  taskset -c 0,2,4,6 "${bench[@]}" --concurrency 128 --rtt-ms "$rtt" \
    --prototype-hkdf-control --output "$tmp/hkdf-$rtt.csv"
done
awk 'FNR != 1 || NR == 1' "$tmp"/tls-*.csv > "$data/tier4_v3_tls_handshake.csv"
awk 'FNR != 1 || NR == 1' "$tmp"/hkdf-*.csv > "$data/tier4_v3_tls_hkdf_ablation.csv"
taskset -c 0,2,4,6 "${bench[@]}" --concurrency 128 --rtt-ms 1 \
  --prototype-hkdf-control --output "$data/tier4_v3_tls_hkdf_recheck.csv"
```
