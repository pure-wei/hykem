# HyKEM Group A 全卸载实验 · RTX 4070 Ti SUPER / sm_89

`exp/gpu-full-offload` 基于 `bb571ff4783198876025bf17d67f755f74d3292d`。2026-12-02（Asia/Shanghai）用 RTX 4070 Ti SUPER、驱动 621.01、CUDA 12.6.20、WSL2、Ryzen 7 9700X、OpenSSL 4.1.0 和 liboqs 0.16.0 实测。通过 `taskset -c 0,2,4,6` 固定四个物理核，使用原闭合及开放到达配置。改动源码与测量配置 SHA-256 为 `70b5ba9a849ce128583ceec06d74df6677642de2c983bbb3fc071f60c833928c`，按文件路径排序后串接 `路径 + NUL + 内容 + NUL` 计算。[闭合配置](../configs/bench_v1.conf) · [开放配置](../configs/bench_open_loop.conf)

## 实现与正确性

- 全卸载 Graph 对每条请求并行执行两条 X25519 ladder，一条使用 basepoint 9 生成服务端 ECDHE 公钥，另一条计算共享秘密。radix-51 模域算术、固定 255 步 ladder 和固定求逆链采用掩码 cswap。scalars 按 RFC 7748 clamping，公钥解码接收非规范域表示并忽略最高位。全零共享秘密由核函数生成标志，主机在 HKDF 前拒绝该请求。[RFC 7748](https://www.rfc-editor.org/rfc/rfc7748.html) · [TLS 1.3](https://www.rfc-editor.org/info/rfc9846/)
- 每槽位使用固定的输入和输出记录。一个 `RAND_priv_bytes` 调用产生每请求 32 B ML-KEM coins 和 32 B X25519 scalar，FIPS 203 AVX2 模数检查覆盖每个 ML-KEM 公钥。单次 H2D 上传计数及活动记录，Graph fork/join 后单次 D2H 取回活动结果。设备清理按流排序，在 D2H 后覆盖整个槽位和 ML-KEM 工作区。主机在读出后清理 pinned slot，消费端清理返回的秘密，清理完成前保留该槽位的 generation。[FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) · [CUDA Graph 跨流捕获](https://docs.nvidia.com/cuda/archive/13.3.1/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- CUDA CTest **11/11**。独立 X25519 测试覆盖 RFC 7748 KAT、非规范公钥、四个低阶输入、全部七个桶和三种尾批的 338 次 OpenSSL 比对。全卸载 Graph 对同一矩阵再逐字节核对 X25519 与 OpenSSL、ML-KEM 与 OpenSSL/liboqs，覆盖 `0xA5` 毒值、乱序消费、过期令牌与 100 次新鲜重放的密文、公钥唯一性和解封装。调度测试覆盖两槽位、CPU 回退、非法公钥批次 FIFO、低阶拒绝和取消后清理，原 V3 TLS Provider 回归测试也通过。[CTest 日志](exp_full_gpu_sm89_ctest.log)
- CUDA Memcheck 在当前 WSL2 环境无法初始化 WDDM debugger，报告 `Device not supported`。越界与漏写证据来自毒值保护、尾批和差分测试。CUDA 设备故障沿用现有错误传播路径，策略回退覆盖公开队列条件和非法公钥批次。CUDA 架构由 CMake 选择，RTX 5090 的 `sm_120` 构建与实测需支持该架构的工具链及设备。[Memcheck 日志](exp_full_gpu_sm89_memcheck.log)

## 闭合批量

三个路径复用同轮公开输入，每桶 12 批预热、七轮各 64 批，邻轮反转处理顺序。闭合和开放到达主测关闭额外分支探针，使用相同 Graph 首尾与传输计时节点。墙钟包含封包、公钥校验、新鲜随机、ECDHE/ML-KEM、双向传输、HKDF、编码和清理。表列七轮中位数，时延单位为 µs/批。加速比用同轮的基准 p50 / 全卸载 p50 和全卸载吞吐 / 基准吞吐，括号内为 20,000 次配对 bootstrap 的 95% 区间。[原始 CSV](exp_full_gpu_sm89_overlap.csv)

| B | CPU p50 / p99 / k req/s | 拆分 Graph p50 / p99 / k req/s | 全卸载 p50 / p99 / k req/s | p50 / 吞吐比 vs CPU | p50 / 吞吐比 vs 拆分 |
|---:|---:|---:|---:|---:|---:|
| 1 | 37.6 / 80.6 / 24.9 | 105.2 / 236.9 / 8.4 | 817.2 / 1152.4 / 1.2 | 0.046 [0.044, 0.047] / 0.046 [0.044, 0.049] | 0.129 [0.121, 0.159] / 0.139 [0.129, 0.260] |
| 4 | 133.0 / 243.5 / 27.8 | 181.4 / 350.0 / 20.2 | 793.6 / 1059.5 / 4.8 | 0.167 [0.161, 0.168] / 0.170 [0.168, 0.175] | 0.229 [0.216, 0.239] / 0.243 [0.219, 0.329] |
| 8 | 169.4 / 282.7 / 44.9 | 232.7 / 508.3 / 29.9 | 818.3 / 1168.8 / 9.3 | 0.207 [0.193, 0.214] / 0.207 [0.203, 0.224] | 0.288 [0.271, 0.291] / 0.295 [0.287, 0.333] |
| 16 | 252.6 / 385.9 / 60.0 | 320.3 / 575.0 / 45.5 | 831.5 / 1059.3 / 18.5 | 0.306 [0.301, 0.309] / 0.309 [0.304, 0.314] | 0.387 [0.375, 0.388] / 0.409 [0.396, 0.421] |
| 32 | 401.9 / 602.6 / 76.1 | 450.8 / 659.6 / 68.2 | 852.4 / 1153.4 / 36.0 | 0.470 [0.467, 0.487] / 0.470 [0.465, 0.485] | 0.530 [0.519, 0.550] / 0.524 [0.522, 0.551] |
| 64 | 730.2 / 1045.0 / 85.1 | 770.0 / 1027.9 / 80.2 | 907.2 / 1213.3 / 67.6 | 0.822 [0.790, 0.850] / 0.818 [0.791, 0.903] | 0.858 [0.840, 0.883] / 0.863 [0.842, 0.900] |
| 128 | 1376.9 / 1741.7 / 91.7 | 1370.2 / 1683.5 / 91.2 | 1203.7 / 1541.4 / 103.4 | 1.144 [0.973, 1.386] / 1.128 [0.984, 1.352] | 1.138 [0.983, 1.355] / 1.142 [1.004, 1.323] |

B=128 是唯一出现正向点估计的桶。全卸载相对 CPU 的配对 p50 与吞吐为 1.144× 和 1.128×，相对拆分 Graph 为 1.138× 和 1.142×。全卸载 p99 为 1,541 µs，CPU 为 1,742 µs，拆分为 1,683 µs。p50 区间对两条基线均跨 1×。B=128 是候选交叉点，其余测试桶的点估计均落后。

## GPU 分支

传输、Graph 首尾和主机阶段来自正式样本，分支时长和交叠区间来自七轮独立 `--branch-events` 样本。表列阶段轮均值的中位数。分支占比以两个分支 Event 时长之和为分母。交叠区间根据起止 Event 计算，可以包含设备排队与节点间空隙。[分支 Event CSV](exp_full_gpu_sm89_branch_events.csv)

| B | Tpre / 提交 / HKDF / Tpost µs | H2D / D2H µs | Graph 内 µs | X25519 µs | ML-KEM µs | X25519 / ML-KEM 占比 | 分支交叠区间 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4/92.9/5.3/9.7 | 29.2/4.4 | 785.2 | 722.3 | 51.2 | 93.4% / 6.6% | 51.2 |
| 4 | 0.6/54.2/8.4/10.1 | 16.7/4.4 | 780.4 | 722.8 | 53.7 | 93.1% / 6.9% | 53.7 |
| 8 | 0.8/105.0/12.5/10.8 | 28.7/4.5 | 781.9 | 723.6 | 53.9 | 93.1% / 6.9% | 53.9 |
| 16 | 1.2/59.3/20.0/11.6 | 19.3/4.8 | 788.6 | 723.3 | 54.1 | 93.0% / 7.0% | 54.1 |
| 32 | 2.2/63.0/35.6/13.9 | 17.8/5.5 | 791.2 | 723.3 | 53.9 | 93.1% / 6.9% | 53.8 |
| 64 | 4.2/120.1/69.2/20.0 | 22.8/7.0 | 796.3 | 729.0 | 55.4 | 92.9% / 7.1% | 55.4 |
| 128 | 8.2/85.0/126.4/27.7 | 32.0/36.9 | 1003.4 | 860.7 | 74.3 | 92.1% / 7.9% | 74.3 |

B=128 加 ML-KEM 节点探针后，X25519 / ML-KEM 分支为 779.5 / 105.0 µs，交叠窗口为 105.0 µs。ML-KEM 四阶段轮均值的中位数依次为 Hash 33.0、MatrixGen 31.2、Noise 16.3、NTT-Fused 18.9 µs。节点样本单独归档。NCU 计数器探测返回 `ERR_NVGPUCTRPERM`，分支诊断采用 CUDA Event。[B=128 分阶段 CSV](exp_full_gpu_sm89_b128_events.csv) · [NCU 日志](exp_full_gpu_sm89_ncu.log)

| sm_89 核函数 | 寄存器/线程 | STACK B | LOCAL B | 静态共享内存 B/Block |
|---|---:|---:|---:|---:|
| X25519 keygen + derive | 130 | 0 | 0 | 0 |
| ML-KEM Hash | 38 | 0 | 0 | 0 |
| ML-KEM MatrixGen | 36 | 0 | 0 | 0 |
| ML-KEM Noise | 35 | 0 | 0 | 0 |
| ML-KEM NTT-Fused | 40 | 0 | 0 | 3,584 |

检查 sm_89 PTX/SASS，X25519 的分支条件来自公开的活动请求数、线程角色和循环计数器，汇编中没有 `LDL` 或 `STL`。全零标志由算术和位运算生成。X25519 没有独立的 global、shared 或 local scratch。[cuobjdump 资源日志](exp_full_gpu_sm89_cuda_resources.log)

## 开放到达

Steady、Burst、Load-Shift 各跑八档发压、三个 p99 SLA、三策略三轮，共 648 轮。各策略复用计划到达序列，延迟从计划时刻计起，吞吐包含排空，沿用 V3 的队列增长、成功率与超时判定。每格为三轮均达标的最高测试发压档位及该档的成功吞吐和 p99 中位数。横线表示该策略在这一 SLA 下没有三轮均达标的测试档位。两个实验代价表均由本次七轮闭合 CSV 生成，CPU p95 与 CPU ML-KEM 成本相同，各自使用对应的 GPU 路径 p95 和阶段。两种策略使用相同的队列参数和核预算。[开放到达 CSV](exp_full_gpu_sm89_open_loop.csv) · [拆分代价表](../configs/cost_model_exp_split_sm89.yaml) · [全卸载代价表](../configs/cost_model_full_sm89.yaml)

| 负载 | SLA µs | CPU 成功/s · p99 · 发压 | 拆分 SLA 成功/s · p99 · 发压 | 全卸载 SLA 成功/s · p99 · 发压 |
|---|---:|---:|---:|---:|
| Steady | 1000 | 39,569 · 677 · 40k | 23,523 · 581 · 24k | 39,614 · 675 · 40k |
| Steady | 2000 | 39,598 · 659 · 40k | 39,607 · 959 · 40k | 39,621 · 655 · 40k |
| Steady | 5000 | 39,617 · 622 · 40k | 39,607 · 879 · 40k | 39,618 · 668 · 40k |
| Burst | 1000 | 11,727 · 723 · 12k | — | 11,726 · 590 · 12k |
| Burst | 2000 | 23,562 · 1,671 · 24k | 23,681 · 1,771 · 24k | 23,552 · 1,670 · 24k |
| Burst | 5000 | 40,171 · 3,780 · 40k | 40,174 · 3,557 · 40k | 23,733 · 1,647 · 24k |
| Load-Shift | 1000 | 11,820 · 549 · 12k | — | 11,819 · 556 · 12k |
| Load-Shift | 2000 | 11,820 · 566 · 12k | — | 11,819 · 560 · 12k |
| Load-Shift | 5000 | 23,845 · 1,980 · 24k | 23,826 · 1,969 · 24k | 11,821 · 545 · 12k |

全卸载策略 216 轮中有 38 轮实际卸载，其中 1 轮达到可持续判定。峰值卸载为 10.34%，出现在 Burst、2 ms SLA、72k/s 的第 1 轮，p99 为 5.84 ms。观测到同时在途 GPU 槽位数峰值为 2。最高可持续档位的同档 CPU 核时变化为 -1.6% 至 +0.3%。唯一满足单轮判定的实际卸载发生在 Burst / 5 ms / 40k/s 的第 3 轮，只卸载一批，占 0.73%。该档位未满足三轮可持续判定。所有三轮均达标档位的全卸载策略都走 CPU 回退，性能差异不能归因于 GPU。以 B=32 为例，GPU p95 约 1,064 µs，两批 B=16 的 CPU 模型成本合计约 685 µs。现有 250 µs 最大组批等待也限制了较大批次的形成。

下表的同档核时节省为 `1 − 策略 CPU 核时 / 纯 CPU 核时` 的配对轮次中位数。正值表示节省，比较使用相同负载、SLA 和到达率。

| 负载 | SLA µs | 策略 | 发压 k/s | p50 / p95 / p99 µs | 超时率 | 卸载率 | CPU core-µs/请求 | 同档 CPU 核时节省 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Steady | 1000 | `cpu_avx2_mt` | 40 | 327 / 548 / 677 | 0.00% | 0.00% | 61.98 | +0.0% |
| Steady | 1000 | `sla_hybrid` | 24 | 267 / 464 / 581 | 0.00% | 4.67% | 72.05 | -0.6% |
| Steady | 1000 | `sla_full_gpu` | 40 | 331 / 545 / 675 | 0.00% | 0.00% | 62.32 | -0.4% |
| Steady | 2000 | `cpu_avx2_mt` | 40 | 327 / 531 / 659 | 0.00% | 0.00% | 62.07 | +0.0% |
| Steady | 2000 | `sla_hybrid` | 40 | 418 / 775 / 959 | 0.00% | 18.20% | 64.60 | -4.1% |
| Steady | 2000 | `sla_full_gpu` | 40 | 333 / 545 / 655 | 0.00% | 0.00% | 62.55 | -0.8% |
| Steady | 5000 | `cpu_avx2_mt` | 40 | 327 / 538 / 622 | 0.00% | 0.00% | 62.38 | +0.0% |
| Steady | 5000 | `sla_hybrid` | 40 | 407 / 742 / 879 | 0.00% | 17.88% | 64.88 | -4.0% |
| Steady | 5000 | `sla_full_gpu` | 40 | 333 / 541 / 668 | 0.00% | 0.00% | 62.46 | -0.2% |
| Burst | 1000 | `cpu_avx2_mt` | 12 | 287 / 572 / 723 | 0.00% | 0.00% | 74.52 | +0.0% |
| Burst | 1000 | `sla_full_gpu` | 12 | 298 / 518 / 590 | 0.00% | 0.00% | 75.33 | -0.5% |
| Burst | 2000 | `cpu_avx2_mt` | 24 | 695 / 1479 / 1671 | 0.00% | 0.00% | 63.09 | +0.0% |
| Burst | 2000 | `sla_hybrid` | 24 | 540 / 1501 / 1771 | 0.21% | 10.11% | 62.93 | +0.1% |
| Burst | 2000 | `sla_full_gpu` | 24 | 733 / 1468 / 1670 | 0.00% | 0.00% | 63.84 | -0.6% |
| Burst | 5000 | `cpu_avx2_mt` | 40 | 1685 / 3401 / 3780 | 0.00% | 0.00% | 58.03 | +0.0% |
| Burst | 5000 | `sla_hybrid` | 40 | 1288 / 3102 / 3557 | 0.00% | 9.74% | 57.51 | +1.1% |
| Burst | 5000 | `sla_full_gpu` | 24 | 694 / 1479 / 1647 | 0.00% | 0.00% | 63.15 | +0.3% |
| Load-Shift | 1000 | `cpu_avx2_mt` | 12 | 248 / 460 / 549 | 0.00% | 0.00% | 78.51 | +0.0% |
| Load-Shift | 1000 | `sla_full_gpu` | 12 | 254 / 459 / 556 | 0.00% | 0.00% | 78.91 | -0.5% |
| Load-Shift | 2000 | `cpu_avx2_mt` | 12 | 254 / 452 / 566 | 0.00% | 0.00% | 78.93 | +0.0% |
| Load-Shift | 2000 | `sla_full_gpu` | 12 | 262 / 468 / 560 | 0.00% | 0.00% | 78.76 | -1.6% |
| Load-Shift | 5000 | `cpu_avx2_mt` | 24 | 907 / 1821 / 1980 | 0.00% | 0.00% | 62.72 | +0.0% |
| Load-Shift | 5000 | `sla_hybrid` | 24 | 938 / 1840 / 1969 | 0.00% | 3.52% | 63.48 | -1.6% |
| Load-Shift | 5000 | `sla_full_gpu` | 12 | 248 / 463 / 545 | 0.00% | 0.00% | 77.96 | +0.2% |

## 决策

保留实验路径和原始数据，默认调度沿用拆分或 CPU。下一轮优先降低 X25519 ladder 的单批服务时间。它占双分支 Event 时长总和的 92.1%–93.4%，ML-KEM 较短且其 Event 窗口几乎全被覆盖。按固定调度的关键路径，单独缩短 ML-KEM 不能消除较长的 X25519 分支。当前证据不足以优先实现 ML-KEM Mega-Kernel。可先对 32 位 limb 算术或协作式 ladder 做受控消融，验证零 spill、固定时间和完整差分后，按同口径复测小中批与开放到达。

## 复现

```bash
cmake -S . -B build-full -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build-full --parallel
taskset -c 0,2,4,6 ctest --test-dir build-full --output-on-failure
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap \
  --backend cuda_v2 --full-offload --config configs/bench_v1.conf \
  --output results/exp_full_gpu_sm89_overlap.csv
python scripts/calibrate_v3_costs.py --arch sm_89 --gpu-path gpu_overlap_graph \
  --input results/exp_full_gpu_sm89_overlap.csv --output configs/cost_model_exp_split_sm89.yaml
python scripts/calibrate_v3_costs.py --arch sm_89 --gpu-path gpu_full_graph \
  --input results/exp_full_gpu_sm89_overlap.csv --output configs/cost_model_full_sm89.yaml
taskset -c 0,2,4,6 build-full/bench_open_loop \
  --config configs/bench_open_loop.conf --model configs/cost_model_exp_split_sm89.yaml \
  --full-model configs/cost_model_full_sm89.yaml --output results/exp_full_gpu_sm89_open_loop.csv
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap --backend cuda_v2 --full-offload \
  --branch-events --output results/exp_full_gpu_sm89_branch_events.csv
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap --backend cuda_v2 --full-offload \
  --phase-events --batch 128 --output results/exp_full_gpu_sm89_b128_events.csv
cuobjdump --dump-resource-usage build-full/libhykem_gpu.a | c++filt
```
