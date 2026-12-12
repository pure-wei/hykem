# Group A 隔离实验 · 标量与反向拆分

基于 `main@422d8fd`，在 RTX 4070 Ti SUPER（sm_89）、Ryzen 7 9700X、WSL2、驱动 621.01、CUDA 12.8.1、OpenSSL 4.1.0、liboqs 0.16.0 上运行。实验进程固定 `taskset -c 0,2,4,6`，四个编号均对应不同物理核。

反向拆分每请求只向 GPU 上传 32 B 对端公钥和 32 B 新鲜私钥随机输入，下载 32 B 服务端公钥和 32 B X25519 秘密，另有每批 4 B 元数据。双 pinned 槽位保留 generation 检查，CPU 四核同时执行 ML-KEM 封装和 FIPS 203 公钥检查，汇合后完成秘密拼接、HKDF 和份额编码。墙钟计入主机与设备清零。 [执行路径](../../benchmarks/bench_hybrid_overlap.cu) · [GPU 封装](../../src/gpu/reverse_split.cu) · [调度器](../../src/scheduler/hybrid_scheduler.cpp)

## 五档证据

p50 和吞吐为七轮的中位数。各列对应明确的批量档。Tier 1 和 Tier 4 为本轮实测，Tier 2、3、5 用指定归档。下面另给同日配对控制和置信区间。

| Tier | X25519 / ML-KEM-768 | B=16 p50 µs | B=32 p50 µs | B=64 p50 µs | B=128 p50 µs | B=128 req/s | B=128 相对 CPU p50 | 开放到达 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | CPU X25519 / 标量 ML-KEM | 345.7 | 593.9 | 1119.8 | 2182.1 | 58,039 | 0.676×（描述性） | 只测闭合批量 |
| 2 | CPU X25519 / AVX2 ML-KEM | 243.6 | 407.4 | 738.0 | 1377.2 | 91,387 | 1.000× | 下表有同日 CPU 基线 |
| 3 | CPU X25519 / GPU ML-KEM | 301.4 | 473.9 | 773.8 | 1404.3 | 89,251 | 0.990× | 下表有同日正向拆分复测 |
| 4 | GPU X25519 / AVX2 ML-KEM | 434.5 | 426.3 | 519.1 | 931.8 | 132,848 | 1.584× | Steady/5 ms 发压 72k/s，GPU 成功份额 22.6% |
| 5 | GPU X25519 / GPU ML-KEM | 460.1 | 601.1 | 549.8 | 977.5 | 112,087 | 1.576× | 独立归档的九个最高达标档均走 CPU |

Tier 1 的描述性比值用同日 CPU p50 除以标量 p50。Tier 3 用 V3 同轮 CPU，Tier 4 用本轮同轮 CPU，Tier 5 用独立全卸载分支的同轮 CPU。全卸载与反向拆分之间只有跨轮组描述性对照。 [Tier 1 CSV](tier1_scalar_cpu.csv) · [Tier 2/3 V3 CSV](../v3_sm89_overlap.csv) · [Tier 4 CSV](tier4_closed_overlap.csv) · [Tier 5 闭合与开放报告](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_report.md)

## 标量与 AVX2

标量版独立构建，使用 `OQS_DIST_BUILD=OFF`、`OQS_OPT_TARGET=generic` 与 `OQS_USE_AVX2_INSTRUCTIONS=OFF`。generic 目标决定关闭 AVX2。安装的标量 `oqsconfig.h` 未定义 `OQS_USE_AVX2_INSTRUCTIONS` 和 `OQS_ENABLE_KEM_ml_kem_768_x86_64`。两个构建共用 OpenSSL X25519 和 HKDF。表中占比的分母为 CPU 分段服务时间之和。

| B | CPU ML-KEM 标量 µs | CPU ML-KEM AVX2 µs | ML-KEM 加速 | X25519 标量路径占比 | X25519 AVX2 路径占比 |
|---:|---:|---:|---:|---:|---:|
| 16 | 110.9 | 29.2 | 3.79× | 55.1% | 78.6% |
| 32 | 211.8 | 53.5 | 3.96× | 55.5% | 80.0% |
| 64 | 417.3 | 101.0 | 4.13× | 55.7% | 80.9% |
| 128 | 846.8 | 200.4 | 4.23× | 55.7% | 81.3% |

标量下 X25519 已是最大的单个阶段，启用 AVX2 后它的占比进一步扩大。V3 的 B=128 CPU ML-KEM 归档为 185.6 µs。 [标量逐轮](tier1_scalar_cpu.csv) · [同日 AVX2 逐轮](tier4_closed_overlap.csv)

## 七轮闭合配对

每桶每路预热 12 批，每轮 64 批，同轮共享客户端输入并轮换执行顺序。B=1、4、8 额外用于代价表的实测校准。下表每个绝对值单元格为 p50 µs / p99 µs / 千请求每秒。加速用同轮对照 p50 除以候选 p50，或候选吞吐除以对照吞吐。95% CI 采用轮级 bootstrap（20,000 次，seed 203）。

| B | CPU | 正向拆分 | 反向拆分 | 反向/CPU p50 加速 | 反向/CPU 吞吐加速 |
|---:|---|---|---|---|---|
| 16 | 266.4 / 456.8 / 55.39 | 338.9 / 663.0 / 44.33 | 434.5 / 681.6 / 35.38 | 0.623× [0.552, 0.627] | 0.618× [0.597, 0.643] |
| 32 | 430.9 / 727.2 / 68.22 | 524.6 / 956.9 / 56.72 | 426.3 / 598.2 / 71.05 | 1.006× [0.970, 1.037] | 1.016× [0.991, 1.041] |
| 64 | 785.0 / 1039.4 / 79.66 | 814.1 / 1209.6 / 73.80 | 519.1 / 744.1 / 119.15 | 1.507× [1.455, 1.566] | 1.495× [1.441, 1.566] |
| 128 | 1475.8 / 1867.4 / 84.45 | 1496.4 / 1999.6 / 81.52 | 931.8 / 1125.0 / 132.85 | 1.584× [1.351, 2.479] | 1.561× [1.331, 2.441] |

以 p50 和吞吐的 95% CI 下界均大于 1× 为交叉条件，反向拆分对 CPU 首次在 **B=64** 交叉，对正向拆分首次在 **B=32** 交叉。B=32 反向对 CPU 的点估计已超过 1×，区间仍包含 1×。B=64/128 的反向拆分 p50 分别为 519.1/931.8 µs，同机全卸载旧归档对应 549.8/977.5 µs，两个实验的 CPU 对照各自独立。 [闭合逐轮 CSV](tier4_closed_overlap.csv)

反向阶段为七个轮均值的中位数，单位 µs。CPU service 按活跃 worker 数归一化，dispatch 为 CPU 批墙时减去该 service。GPU 阶段包含 Graph 内部 Event，D2H 区间从 kernel 结束至下载结束。阶段存在重叠。

| B | CPU KEM service / dispatch | H2D / kernel / D2H | Tg / GPU 等待 | Tk / Tpost |
|---:|---|---|---|---|
| 16 | 32.7 / 64.9 | 33.1 / 322.5 / 3.7 | 367.0 / 245.0 | 22.1 / 5.8 |
| 32 | 57.3 / 63.8 | 20.3 / 319.2 / 3.9 | 346.0 / 213.8 | 37.8 / 7.4 |
| 64 | 106.7 / 62.9 | 36.3 / 346.2 / 4.2 | 395.6 / 196.5 | 71.2 / 10.9 |
| 128 | 205.8 / 70.1 | 19.7 / 702.9 / 4.5 | 727.9 / 452.8 | 139.8 / 18.7 |

## 开放到达

沿用现有三种负载、八档发压、三档 SLA、每档三轮及原可持续判据，保持 GPU 准入预留 1,000 µs。正向和反向模型均由本次相同的闭合采样校准，反向模型的 Tx 字段承载 CPU ML-KEM 批墙时。每个单元格为最高三轮达标发压 / 成功吞吐（均为千请求/s） / p99（ms） / 成功请求 GPU 份额。横向各路径可能在不同发压档。

| 场景 | SLA | CPU | 正向 SLA | 反向 SLA |
|---|---:|---|---|---|
| Steady | 1 ms | 72 / 72.38 / 0.854 / 0.0% | 72 / 73.00 / 0.654 / 0.0% | 56 / 56.09 / 0.581 / 0.0% |
| Steady | 2 ms | 72 / 72.96 / 0.677 / 0.0% | 72 / 72.66 / 1.229 / 30.1% | 72 / 73.05 / 1.031 / 21.2% |
| Steady | 5 ms | 72 / 72.98 / 0.682 / 0.0% | 72 / 72.90 / 1.141 / 36.2% | 72 / 73.00 / 0.955 / 22.6% |
| Burst | 1 ms | 12 / 11.73 / 0.581 / 0.0% | 24 / 23.74 / 0.544 / 0.0% | 24 / 23.73 / 0.784 / 0.0% |
| Burst | 2 ms | 24 / 23.74 / 0.765 / 0.0% | 24 / 23.74 / 1.521 / 15.5% | — |
| Burst | 5 ms | 72 / 72.12 / 4.331 / 0.0% | 72 / 72.14 / 4.709 / 7.2% | 24 / 23.72 / 4.175 / 11.9% |
| Load-Shift | 1 ms | 24 / 23.82 / 0.625 / 0.0% | — | 24 / 23.84 / 0.468 / 0.0% |
| Load-Shift | 2 ms | 24 / 23.85 / 0.561 / 0.0% | 12 / 11.82 / 1.046 / 5.9% | 12 / 11.82 / 0.440 / 0.0% |
| Load-Shift | 5 ms | 24 / 23.84 / 0.467 / 0.0% | 40 / 40.17 / 2.828 / 1.0% | 12 / 11.57 / 2.281 / 0.0% |

反向拆分在 **3/9** 个最高三轮达标档均有实际 GPU 成功请求（Steady/2 ms、Steady/5 ms、Burst/5 ms）。各个 1 ms 档均走 CPU，路由参数给 GPU 预留了 1,000 µs。Steady / 2 ms 和 5 ms 在同为 72k/s 发压时，反向拆分的 p99 分别为 1.031 和 0.955 ms，低于正向的 1.229 和 1.141 ms。同期纯 CPU 也到达 72k/s 档，p99 为 0.677 和 0.682 ms。反向拆分的 Burst / 2 ms 没有三轮均达标的档位，Burst / 5 ms 最高达标发压为 24k/s，低于另两路的 72k/s。两组开放到达归档使用各自的代价表，GPU 份额差异只作描述性对照。 [开放逐轮 CSV](tier4_open_loop.csv) · [反向代价表](../../configs/cost_model_sm89_reverse.yaml) · [可持续判据配置](../../configs/bench_open_loop.conf)

## 门禁和复现

两个构建各通过 **15/15 CTest**。新增门禁覆盖全部七桶与 3/17/65 尾批、OpenSSL X25519 差分、OpenSSL/liboqs 密文与秘密差分、客户端 HKDF、输出毒化、主机与设备清零、双槽乱序消费、过期 token、100 次新鲜回放、低阶点及调度器 GPU / CPU 回退。独立的闭合验证走同一计时实现，回传结果由 OpenSSL 客户端验证。`cuobjdump` 对 `x25519_ladder4_fast` 报告 **70 REG，STACK/LOCAL/SHARED 0 B**，对应 SASS 无 LDL/STL。 [门禁源码](../../tests/test_reverse_split.cpp)

用 CUDA 12.8、`-DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON` 构建两份 Release。标量构建的 `liboqs_DIR` 指向单独安装的 generic liboqs，其余 SDK、OpenSSL 和测试证书使用同一配置。下列命令假设两份构建目录为 `build-reverse` 和 `build-scalar`。

```bash
set -e
data=results/exp_reverse_split
tmp=$(mktemp -d)
mkdir -p "$data"
taskset -c 0,2,4,6 ctest --test-dir build-reverse --output-on-failure
taskset -c 0,2,4,6 ctest --test-dir build-scalar --output-on-failure
for b in 16 32 64 128; do
  taskset -c 0,2,4,6 build-scalar/bench_hybrid_overlap --cpu-only --batch "$b" --output "$tmp/scalar-$b.csv"
done
awk 'FNR!=1 || NR==1' "$tmp"/scalar-{16,32,64,128}.csv > "$data/tier1_scalar_cpu.csv"
taskset -c 0,2,4,6 build-reverse/bench_hybrid_overlap --backend cuda_v2 --reverse-split \
  --output "$data/tier4_closed_overlap.csv"
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend reverse_split \
  --input "$data/tier4_closed_overlap.csv" --output configs/cost_model_sm89_reverse.yaml
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend cuda_v2 \
  --input "$data/tier4_closed_overlap.csv" --output "$tmp/forward.yaml"
taskset -c 0,2,4,6 build-reverse/bench_open_loop --group X25519MLKEM768 --model "$tmp/forward.yaml" \
  --reverse-model configs/cost_model_sm89_reverse.yaml --output "$data/tier4_open_loop.csv"
```
