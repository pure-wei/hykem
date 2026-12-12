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

一期代码使用 `7030bc5`。用 CUDA 12.8、`-DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON` 构建两份 Release。标量构建的 `liboqs_DIR` 指向单独安装的 generic liboqs，其余 SDK、OpenSSL 和测试证书使用同一配置。下列命令假设两份构建目录为 `build-reverse` 和 `build-scalar`。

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
  --input "$data/tier4_closed_overlap.csv" --output "$tmp/reverse-i.yaml"
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend cuda_v2 \
  --input "$data/tier4_closed_overlap.csv" --output "$tmp/forward.yaml"
taskset -c 0,2,4,6 build-reverse/bench_open_loop --group X25519MLKEM768 --model "$tmp/forward.yaml" \
  --reverse-model "$tmp/reverse-i.yaml" --output "$data/tier4_open_loop.csv"
```

## 二期实测 · 2026-12-12

继续使用 RTX 4070 Ti SUPER、固定 `0,2,4,6`、相同的七轮闭合与三轮开放到达判据。二期基于 `7030bc5`。上面的表格保留一期实测。二期只测 Group A。

### 1. 到达延迟与准入修复

原 SLA 调度已有直接 CPU 回退。旧 Load-Shift / 5 ms / 12k/s 的实际 GPU **提交份额和成功份额均为 0%**，但上报前的 `submit_lag_p99_us` 已达 1,937.3 µs，构成 2,281.2 µs 的端到端尾部主要区间。用原代码原配置重跑时，该提交延迟为 201.4 µs，端到端 502.4 µs。这两组数据支持主机接入波动，未复现固定凑批等待。另一方面，旧 Burst / 2 ms / 24k/s 的 GPU 提交份额中位数为 9.9%，成功份额 0%，超时份额 9.9%，存在实际卸载超时。 [一期开放](tier4_open_loop.csv) · [原代码复跑](step1_baseline_recheck.csv)

第一步的反向路径只检查已到达、可立即提交的 ≥32 条请求。队列不足、预算不足或双槽位忙时立即尝试 CPU 派发。已经凑齐的队首在度过分组窗口后也可用尚余的 SLA 预算提交。快速复测沿用一期代价表和 1,000 µs 预留，结果如下。每格为通过轮数 / p99 µs / 成功 GPU 份额。

| 场景 | 发压 | 一期归档反向 | 一期同日复跑反向 | 改准入后反向 |
|---|---:|---|---|---|
| Burst / 2 ms | 24k/s | 0/3 / 4516.2 / 0.0% | 3/3 / 813.6 / 20.6% | 3/3 / 791.9 / 2.2% |
| Burst / 5 ms | 72k/s | 2/3 / 3627.8 / 8.1% | 3/3 / 3916.9 / 9.3% | 3/3 / 3785.5 / 50.1% |
| Load-Shift / 1 ms | 24k/s | 3/3 / 468.4 / 0.0% | 3/3 / 487.8 / 0.0% | 3/3 / 516.8 / 0.0% |
| Load-Shift / 2 ms | 24k/s | 0/3 / 4576.4 / 0.0% | 3/3 / 756.6 / 9.5% | 3/3 / 448.6 / 0.0% |
| Load-Shift / 5 ms | 24k/s | 2/3 / 4185.2 / 3.8% | 3/3 / 748.2 / 9.1% | 3/3 / 568.4 / 0.0% |

快速复测覆盖 Burst 和 Load-Shift、12/24/72k/s、全部三档 SLA。全量重校后，1,000 µs 预留仍在 Burst / 2 ms / 24k/s 产生 GPU 超时，因此保留失败测次，反向路径的默认预留提高到 2,000 µs。1 ms 与 2 ms 直接采用 CPU 快路径。正向路径沿用原预留。 [快速修复复测](step1_open_loop_fix.csv) · [1,000 µs 全量对照](step4_reserve1000_open_loop.csv)

### 2. X25519 隔离 Event

原布局同时发射每请求的两次标量乘，每次四 lane。B=128、64 线程的 packed 布局发射 16 个 block。spread 布局每个 block 只负责一条请求，B=128 发射 128 个 block，两次标量乘仍并行。隔离 Event 每档每布局采集 448 次，顺序交错。

| B | packed kernel p50 / p99 µs | spread kernel p50 / p99 µs | packed Tg p50 µs | spread Tg p50 µs |
|---:|---:|---:|---:|---:|
| 16 | 338.9 / 378.2 | 337.9 / 403.1 | 356.1 | 355.0 |
| 32 | 317.4 / 358.8 | 316.4 / 363.4 | 352.3 | 350.2 |
| 64 | 317.4 / 379.8 | 316.4 / 369.6 | 362.4 | 357.2 |
| 128 | 316.4 / 361.5 | 316.4 / 356.2 | 350.9 | 352.3 |

继续使用 packed。一次完整闭合运行中，B=128 的 kernel 轮均值中位数由一期 702.9 降至 **348.9 µs**。一期七轮的前三轮为 344–353 µs，后四轮为 703–983 µs。隔离采样与一期较快轮次同量级，原实现的两次标量乘分配也相同。现有证据能排除串行梯子这一解释，未识别后四轮 GPU Event 抬升的具体来源。两布局 `STACK=0`、`LOCAL=0`，SASS 无 `LDL/STL`，packed 70 REG，spread 80 REG。 [隔离逐样本](step2_x25519_events.csv) · [一期闭合](tier4_closed_overlap.csv)

### 3. HKDF 消融与闭合交叉点

在相同的四核常驻池中比较内联收尾与四核并行收尾。并行版本包括任务分发、拼接、HKDF 和编码。保留条件为配对 p50 净降幅大于 3%，且配对 p99 不增大。

| B | 内联 / 并行收尾墙时 µs | 内联 / 并行批 p50 µs | 配对 p50 降幅 | 配对 p99 降幅 |
|---:|---:|---:|---:|---:|
| 64 | 77.7 / 83.7 | 458.3 / 473.0 | -3.38% | -1.67% |
| 128 | 145.9 / 107.9 | 554.4 / 529.8 | +4.44% | -5.69% |

B=64 的并行收尾墙时增加，B=128 的并行版本改善 p50 但 p99 增加。正式闭合和开放到达继续使用内联收尾。 [HKDF 配对消融](step3_hkdf_ablation.csv)

正式闭合以同轮 p50 比与吞吐比为效应量，用 20,000 次轮级 bootstrap（种子 203）。下表的绝对值顺序为批 p50 µs / p99 µs / 千请求每秒。

| B | CPU | 正向拆分 | 反向二期 | 反向 / CPU p50 加速 | 反向 / CPU 吞吐加速 |
|---:|---|---|---|---|---|
| 16 | 261.3 / 418.9 / 57.53 | 336.9 / 631.9 / 44.26 | 394.0 / 540.3 / 37.96 | 0.660× [0.605, 0.664] | 0.660× [0.625, 0.682] |
| 32 | 425.9 / 650.6 / 71.23 | 511.8 / 740.5 / 59.03 | 436.8 / 584.7 / 71.21 | 0.965× [0.961, 1.015] | 0.993× [0.984, 1.000] |
| 64 | 766.2 / 1010.4 / 81.06 | 814.8 / 1129.3 / 74.81 | 501.4 / 644.2 / 124.13 | 1.528× [1.496, 1.605] | 1.521× [1.506, 1.612] |
| 128 | 1446.8 / 1785.8 / 86.38 | 1454.4 / 1884.2 / 85.50 | 587.9 / 822.0 / 213.74 | 2.470× [1.812, 2.484] | 2.460× [1.787, 2.507] |

要求两项 95% CI 的下界均大于 1×，反向相对纯 CPU 的交叉点仍为 **B=64**，相对正向仍为 **B=32**。B=128 的反向 p50 从一期 931.8 降至 587.9 µs，绝对中位数下降 36.9%。一期和二期为独立测次，轮级 bootstrap 的 p50 加速区间为 1.585× [0.751, 1.860]，包含 1×。 [二期闭合逐轮](tier4_v2_closed_overlap.csv)

### 4. 九组开放到达

在 2,000 µs 预留下，32 条门槛的全量对照在 Burst 和 Load-Shift 的 5 ms 档仍只能三轮达标到 12k/s。随后用 12/24/40/56/72k/s、5 ms 复测 48 条与 64 条，两者均在两个场景的 72k/s 三轮达标。48 与 64 条均在跨 SLA 共用进程的完整矩阵中未复现 Burst / 5 ms 的 72k/s。保留两次完整运行。正式表再以 48 条对九组分进程复跑，验证重启进程后每个场景/SLA 的结果。72k/s 的定点结果如下，每格为通过轮数 / p99 µs / 成功 GPU 份额。 [32 条全量对照](step4_min32_open_loop.csv) · [48 条全量对照](step4_min48_full_open_loop.csv) · [64 条全量对照](step4_min64_full_open_loop.csv) · [48 条定点](step4_min48_open_loop.csv) · [64 条定点](step4_min64_open_loop.csv)

| 5 ms 场景 | 48 条 | 64 条 |
|---|---|---|
| Burst | 3/3 / 1594.8 / 60.4% | 3/3 / 1406.6 / 55.8% |
| Load-Shift | 3/3 / 1475.7 / 57.4% | 3/3 / 1436.1 / 57.6% |

正式九组表的每格为最高三轮均达标发压 / 成功吞吐（千请求/s） / p99（ms） / 成功请求的 GPU 份额。二期 CPU、正向和反向共享到达轨迹，正向与反向代价表均来自本轮闭合配对。二期默认最小批量 48、反向预算预留 2,000 µs。每个场景和 SLA 独立运行一个进程，每次完整覆盖八档发压，保留原组内轮换和 SLA 判据。该表按统一流程采集全部九组。

| 场景 | SLA | 二期 CPU | 二期正向 | 一期反向 | 二期反向 |
|---|---:|---|---|---|---|
| Steady | 1 ms | 72 / 73.00 / 0.706 / 0.0% | 56 / 56.06 / 0.550 / 0.0% | 56 / 56.09 / 0.581 / 0.0% | 72 / 72.90 / 0.775 / 0.0% |
| Steady | 2 ms | 72 / 72.88 / 0.665 / 0.0% | 72 / 72.91 / 0.820 / 37.1% | 72 / 73.05 / 1.031 / 21.2% | 72 / 72.91 / 0.668 / 0.0% |
| Steady | 5 ms | 72 / 73.01 / 0.744 / 0.0% | 88 / 86.72 / 1.976 / 18.0% | 72 / 73.00 / 0.955 / 22.6% | 88 / 87.57 / 1.170 / 5.7% |
| Burst | 1 ms | 24 / 23.73 / 0.716 / 0.0% | 24 / 23.73 / 0.585 / 0.0% | 24 / 23.73 / 0.784 / 0.0% | 24 / 23.73 / 0.529 / 0.0% |
| Burst | 2 ms | 40 / 40.17 / 1.591 / 0.0% | 24 / 23.74 / 0.763 / 30.1% | — | 24 / 23.72 / 0.703 / 0.0% |
| Burst | 5 ms | 56 / 55.73 / 2.873 / 0.0% | 56 / 55.75 / 2.866 / 9.6% | 24 / 23.72 / 4.175 / 11.9% | 72 / 72.34 / 1.327 / 58.7% |
| Load-Shift | 1 ms | 24 / 23.85 / 0.577 / 0.0% | 24 / 23.84 / 0.584 / 0.0% | 24 / 23.84 / 0.468 / 0.0% | 12 / 11.82 / 0.497 / 0.0% |
| Load-Shift | 2 ms | 24 / 23.85 / 0.523 / 0.0% | 24 / 23.85 / 0.987 / 18.6% | 12 / 11.82 / 0.440 / 0.0% | 24 / 23.85 / 0.595 / 0.0% |
| Load-Shift | 5 ms | 40 / 40.18 / 1.763 / 0.0% | 40 / 40.17 / 1.878 / 5.4% | 12 / 11.57 / 2.281 / 0.0% | 72 / 72.23 / 1.754 / 61.4% |

反向二期有 **7/9** 组最高达标档达到或超过同日 CPU，差距在 Burst / 2 ms（24 对 40 k/s）、Load-Shift / 1 ms（12 对 24 k/s）。有 **3/9** 个最高达标档的三轮均有成功 GPU 请求。下列绝对验收按原发压门槛逐项核对。 [二期开放逐轮](tier4_v2_open_loop.csv) · [二期反向代价表](../../configs/cost_model_sm89_reverse.yaml)

| 场景 | 目标 k/s | 达标档 k/s | 结果 |
|---|---:|---:|---|
| Burst / 2 ms | 24 | 24 | 达到 |
| Burst / 5 ms | 72 | 72 | 达到 |
| Load-Shift / 2 ms | 24 | 24 | 达到 |
| Load-Shift / 5 ms | 24 | 72 | 达到 |

对正式表中落后的两组做了独立重复。CPU 与反向在两组的各档均无 GPU 提交，均走调度器的 CPU-only 派发。Burst / 2 ms 的最高达标发压从正式测次的 CPU/反向 40/24k/s 变为复跑的 24/40k/s，Load-Shift / 1 ms 则从 24/12k/s 变为 24/24k/s。该重复保留为主机侧波动证据，正式表仍使用统一采集的九组数据。 [零卸载复跑](step4_cpu_fallback_recheck.csv)

### 5. 最终五档数据与路由边界

Tier 1 沿用一期标量实验。Tier 2–4 使用二期同轮闭合数据。Tier 5 沿用独立全卸载归档，使用其自己的 CPU 对照。下表批延迟单位 µs，吞吐单位请求/s。各档跨批比较使用各自七轮绝对中位数。

| Tier | X25519 / ML-KEM-768 | B=16 p50 | B=32 p50 | B=64 p50 | B=128 p50 | B=128 吞吐 |
|---|---|---:|---:|---:|---:|---:|
| 1 | CPU / 标量 CPU | 345.7 | 593.9 | 1119.8 | 2182.1 | 58,039 |
| 2 | CPU / AVX2 CPU | 261.3 | 425.9 | 766.2 | 1446.8 | 86,385 |
| 3 | CPU / GPU | 336.9 | 511.8 | 814.8 | 1454.4 | 85,500 |
| 4 | GPU / AVX2 CPU | 394.0 | 436.8 | 501.4 | 587.9 | 213,740 |
| 5 | GPU / GPU | 460.1 | 601.1 | 549.8 | 977.5 | 112,087 |

本机 B≤16 的闭合批量和 1/2 ms 的开放到达使用 CPU 快路径。正向拆分作为 ML-KEM Graph 的现有对照，在反向 GPU 阶段成本较高的短批量和部分开放到达条件下仍有价值。反向拆分适用于本机已凑齐、deadline 有余量的 Group A 大批，对 CPU 的配对优势从 B=64 得到确认。分支实验当前与三组 TLS 和 cuPQC 旧归档保持各自口径。 [五档数据来源](#五档证据)

二期每步均通过 **15/15 CTest**。覆盖两种 X25519 布局的字节级差分、毒化、尾批、清零，反向调度器的 B=31 CPU 回退、已过分组窗口的大批 GPU 路由以及预算不足回退。两种 HKDF 收尾均与 OpenSSL 客户端验证。静态审计检查两种布局的栈、本地内存和 LDL/STL。

### 二期复现

以下命令使用一期相同的 CUDA 12.8、OpenSSL、liboqs、测试证书和 Release 构建。步骤一的临时配置仅缩小诊断发压网格，正式配置保持原始矩阵。要复现 1,000 µs 全量对照，将 `reverse_gpu_reserve_us 1000` 与 `reverse_min_gpu_batch 32` 加入临时配置并传给 `--config`。要复现 48/64 消融，在临时配置中将 SLA 设为 5,000 µs、发压设为 12/24/40/56/72k/s，再分别设置 `reverse_min_gpu_batch`。

```bash
set -e
data=results/exp_reverse_split
tmp=$(mktemp -d)
cmake --build build-reverse --parallel
taskset -c 0,2,4,6 ctest --test-dir build-reverse --output-on-failure
taskset -c 0,2,4,6 build-reverse/bench_hybrid_overlap --reverse-events --output "$data/step2_x25519_events.csv"
taskset -c 0,2,4,6 build-reverse/bench_hybrid_overlap --backend cuda_v2 --reverse-split \
  --compare-reverse-hkdf --output "$data/step3_hkdf_ablation.csv"
taskset -c 0,2,4,6 build-reverse/bench_hybrid_overlap --backend cuda_v2 --reverse-split \
  --output "$data/tier4_v2_closed_overlap.csv"
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend reverse_split \
  --input "$data/tier4_v2_closed_overlap.csv" --output configs/cost_model_sm89_reverse.yaml
python3 scripts/calibrate_v3_costs.py --arch sm_89 --backend cuda_v2 \
  --input "$data/tier4_v2_closed_overlap.csv" --output "$tmp/forward.yaml"
outputs=()
for scenario in Steady Burst Load-Shift; do
  for sla in 1000 2000 5000; do
    conf="$tmp/sla-$sla.conf"
    sed -E "s/^sla_us .*/sla_us $sla/" configs/bench_open_loop.conf > "$conf"
    output="$tmp/$scenario-$sla.csv"
    taskset -c 0,2,4,6 build-reverse/bench_open_loop --group X25519MLKEM768 \
      --scenario "$scenario" --config "$conf" --model "$tmp/forward.yaml" \
      --reverse-model configs/cost_model_sm89_reverse.yaml --output "$output"
    outputs+=("$output")
  done
done
awk 'FNR!=1 || NR==1' "${outputs[@]}" > "$data/tier4_v2_open_loop.csv"
```

## 后续证据 · 2026-12-12 · 三期完整握手

Group A 反向拆分接入 OpenSSL 4.1 异步 TLS 1.3，64/128 并发通过 GPU 双槽正确性门禁。正式四档使用二期反向准入，成功 GPU 份额均为 0.0%。独立配对结果、Amdahl 估算与 HKDF 消融也一并归档。 [三期报告](report_tls_sm89.md)
