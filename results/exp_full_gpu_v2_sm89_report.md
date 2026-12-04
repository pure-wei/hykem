# HyKEM 全卸载二期 · sm_89

实验分支 `exp/gpu-full-offload` 基于 `6972ac5`。2026-12-04（Asia/Shanghai）在 RTX 4070 Ti SUPER / sm_89、驱动 621.01、CUDA 12.6.20、WSL2、Ryzen 7 9700X 上实测。用 `taskset -c 0,2,4,6` 固定四物理核。冻结批量和到达配置沿用一期。变动源码与测量配置 SHA-256 为 `e463ec62441b1489c709eabbc2f0d4cc83495038d7acff6c63d8eb0cdd0e618f`，按路径排序并对 `路径 + NUL + 内容 + NUL` 串接计算。[闭合配置](../configs/bench_v1.conf) · [开放配置](../configs/bench_open_loop.conf)

**结论。** 闭合 p50 和吞吐的首个交叉点从 B=128 的一期候选点前移到 B=64，两个指标的配对区间下界均超过 1×，p99 区间仍跨 1×。默认四 lane 核函数为 **70 寄存器、STACK/LOCAL/SHARED 均为 0 B**。X25519 分支 Event 为 **322.9–392.2 µs**，300 µs 延迟目标尚未达到。

## 实现与验证

`x25519_v1` 保留原 radix-51 ladder。默认 `x25519_ladder4_fast` 使用 8 个 32 位 limb。Comba 每列用 `mad.lo.cc.u32`、`madc.hi.cc.u32` 和 `addc.u32` 累积到 96 位，借助 $2^{256}\equiv38\pmod{2^{255}-19}$ 折回高半部。首轮校正若再产生进位或借位，末次 $\pm38$ 只需更新最低字。四个相邻 lane 分摊一条标量乘的 AA、BB、DA、CB，独立的 lane 组同时计算 keygen 和 derive。lane 角色、shuffle 源和活动遮罩均由公开状态决定，标量位只用于掩码 cswap。按 RFC 7748 进行 clamping、u 最高位掩码、非规范输入归约和全零拒收。[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#extended-precision-arithmetic-instructions-mad-cc) · [RFC 7748](https://www.rfc-editor.org/rfc/rfc7748.html)

每次 Graph 回放仍为每条请求上传新鲜的 32 B ECDHE 私钥和 32 B KEM 随机币。原合并传输、固定槽位、FIPS 203 公钥校验以及 pinned host 和 device 清理路径照常执行。sm_89 的 PTX/SASS 审核中，跳转依据为公开计数、lane 角色或固定循环计数，访存索引也基于公开状态，X25519 无本地内存读写。

CUDA CTest **11/11**。四个保留实现分别通过 RFC 7748 KAT、4 类低阶点、全部桶和尾批的 338 次 OpenSSL 随机差分、OpenSSL/liboqs Graph 差分、100 次新鲜重放、毒化/清理、混合正常与低阶输入和槽位 generation 检查。独立 CUDA 小测试以 $(2^{256}-1)$ 边界输入触发加、减、乘的末次校正，规范结果分别为 74、$p-37$ 和 1369。[边界向量日志](exp_full_gpu_v2_sm89_boundary.log) CMake 仍按 `CMAKE_CUDA_ARCHITECTURES` 选构建架构，本轮 sm_120 尚待支持工具链编译和实机复验。[CTest 日志](exp_full_gpu_v2_sm89_ctest.log) · [边界向量日志](exp_full_gpu_v2_sm89_boundary.log) · [设备资源](exp_full_gpu_v2_sm89_cuda_resources.log)

## 顺序消融

每个桶取七轮配对速度比中位数，再对桶取几何平均。大于 1× 表示候选占优。

| 消融 | 基准 → 候选 | 完整桶数 | X25519 Event | Wall p50 | Wall p99 | 吞吐 | 决策 |
|---|---|---|---|---|---|---|---|
| [01-int32](exp_full_gpu_v2_ablation/01-int32.csv) | `x25519_v1` → `x25519_int32` | 7 | 1.308× | 1.225× | 1.149× | 1.225× | 保留 8×32 进位链与单 lane 对照 |
| [02-ladder2](exp_full_gpu_v2_ablation/02-ladder2.csv) | `x25519_int32` → `x25519_ladder2` | 7 | 1.426× | 1.310× | 1.170× | 1.292× | 保留 2-lane 对照，四 lane 继续优化 |
| [03-batch-inverse](exp_full_gpu_v2_ablation/03-batch-inverse.csv) | `x25519_ladder2` → `x25519_batch_inverse` | 7 | 1.004× | 1.003× | 0.990× | 1.004× | 回退。分支微益，p99 退步 |
| [04-ladder4](exp_full_gpu_v2_ablation/04-ladder4.csv) | `x25519_ladder2` → `x25519_ladder4` | 7 | 1.144× | 1.100× | 1.058× | 1.104× | 保留四 lane 算子分工 |
| [05-compact](exp_full_gpu_v2_ablation/05-compact.csv) | `x25519_int32` → `x25519_compact` | 7 | 0.937× | 0.957× | 0.971× | 0.958× | 回退。192 寄存器且分支退步 |
| [06-residency](exp_full_gpu_v2_ablation/06-residency.csv) | `x25519_ladder4` → `x25519_ladder4_reg72` | 7 | 0.995× | 0.998× | 1.004× | 0.996× | 保留 residency 约束。79 → 71 寄存器，墙钟近持平 |
| [07-fold](exp_full_gpu_v2_ablation/07-fold.csv) | `x25519_ladder4_reg72` → `x25519_ladder4_fast` | 7 | 1.036× | 1.032× | 1.022× | 1.037× | 保留单字末次规约。默认实现 70 寄存器 |
| [08-dual-chain](exp_full_gpu_v2_ablation/08-dual-chain.csv) | `x25519_ladder4_fast` → `x25519_ladder4_dual` | 7 | 1.016× | 1.004× | 1.003× | 1.006× | 回退。墙钟增益约 0.4%，B=64 p99 退步 |
| [09-warp-block](exp_full_gpu_v2_ablation/09-warp-block.csv) | `x25519_ladder4_dual` → `x25519_ladder4_warp` | 7 | 0.982× | 0.971× | 0.990× | 0.977× | 回退。分支、p50 和吞吐退步 |
| [10-v1-to-final](exp_full_gpu_v2_ablation/10-v1-to-final.csv) | `x25519_v1` → `x25519_ladder4_fast` | 7 | 2.189× | 1.806× | 1.361× | 1.778× | 一期 → 最终默认的独立总对照 |


初始 2-lane 分置不同投影点的实现未通过 KAT。最终 2-lane 版本在两条 lane 保持同一对投影点，只交换独立运算结果，验证通过后进入计时。批量求逆按半 warp 对四条请求的八个分母构建乘积树，用掩码把零分母替换为 1，逆后恢复为 0。B<4 独立求逆。正确性与清理门禁通过，但减少求逆次数未缩短 warp 临界路径，乘积树和 shuffle 抵消了收益。固定基点查表属于可选项。本轮两路标量乘共享同一 warp 指令流，分支 Event 未区分 keygen/derive 的独立关键路径，保留同一无查表实现。

## 闭合批量

正式三方对照保持相同 RNG、校验、H2D/D2H、HKDF 与清理边界。每桶预热 12 批、七轮每轮 64 批，邻轮逆转执行顺序，复用同轮公开输入。关闭额外分支探针。[闭合 CSV](exp_full_gpu_v2_sm89_overlap.csv)


每格列七轮中位数，顺序为 p50 µs / p99 µs / 千请求每秒。

| B | cpu_avx2_mt | gpu_overlap_graph | gpu_full_graph |
|---|---|---|---|
| 1 | 40.7 / 68.3 / 22.78 | 98.1 / 365.5 / 8.41 | 456.5 / 860.3 / 1.92 |
| 4 | 144.1 / 291.7 / 25.52 | 194.2 / 457.2 / 18.50 | 444.8 / 879.8 / 7.96 |
| 8 | 182.1 / 393.3 / 39.71 | 255.5 / 585.6 / 27.79 | 449.7 / 866.1 / 15.87 |
| 16 | 265.0 / 449.1 / 56.39 | 333.4 / 588.9 / 44.03 | 460.1 / 865.0 / 30.68 |
| 32 | 439.2 / 740.8 / 67.93 | 501.0 / 878.8 / 59.70 | 601.1 / 1158.2 / 48.55 |
| 64 | 785.7 / 1110.2 / 76.78 | 830.9 / 1149.8 / 73.19 | 549.8 / 1146.0 / 101.85 |
| 128 | 1532.4 / 1983.4 / 80.98 | 1544.4 / 1983.5 / 80.81 | 977.5 / 1781.4 / 112.09 |

配对速度比以轮为单位做 20,000 次 bootstrap。大于 1× 表示全卸载占优，括号为 95% 区间。

| B | CPU p50 | CPU p99 | CPU 吞吐 | 拆分 p50 | 拆分 p99 | 拆分吞吐 |
|---|---|---|---|---|---|---|
| 1 | 0.089 [0.087, 0.091] | 0.082 [0.073, 0.087] | 0.085 [0.081, 0.087] | 0.215 [0.209, 0.500] | 0.441 [0.411, 0.476] | 0.229 [0.225, 0.419] |
| 4 | 0.325 [0.320, 0.327] | 0.307 [0.255, 0.411] | 0.307 [0.299, 0.319] | 0.437 [0.436, 0.490] | 0.463 [0.370, 0.614] | 0.425 [0.413, 0.586] |
| 8 | 0.405 [0.393, 0.409] | 0.466 [0.401, 0.512] | 0.400 [0.389, 0.411] | 0.574 [0.548, 0.578] | 0.703 [0.561, 0.743] | 0.570 [0.530, 0.580] |
| 16 | 0.579 [0.548, 0.581] | 0.524 [0.493, 0.541] | 0.540 [0.533, 0.551] | 0.717 [0.676, 0.735] | 0.706 [0.592, 0.728] | 0.682 [0.674, 0.701] |
| 32 | 0.741 [0.725, 0.885] | 0.633 [0.582, 0.734] | 0.734 [0.703, 0.838] | 1.001 [0.851, 1.132] | 0.815 [0.759, 0.862] | 0.935 [0.830, 0.966] |
| 64 | 1.428 [1.361, 1.449] | 0.977 [0.949, 1.088] | 1.328 [1.246, 1.354] | 1.504 [1.438, 1.537] | 1.128 [0.969, 1.186] | 1.380 [1.306, 1.426] |
| 128 | 1.576 [1.440, 1.689] | 1.111 [0.939, 1.330] | 1.384 [1.286, 1.636] | 1.611 [1.457, 1.668] | 1.065 [0.925, 1.497] | 1.370 [1.297, 1.634] |

- 相对 `cpu_avx2_mt` 的 p50 与吞吐点估计均占优的桶为 64, 128，两项区间下界均超 1× 的桶为 64, 128。
- 相对 `gpu_overlap_graph` 的 p50 与吞吐点估计均占优的桶为 64, 128，两项区间下界均超 1× 的桶为 64, 128。


## GPU 双分支

分支数据来自独立的 `--branch-events` 测次。Event 窗口包含设备排队和节点间间隙。X25519 占双分支 Event 时长之和的 83.3%–86.2%。B=64 两分支为 349.1 / 58.8 µs，B=128 为 392.2 / 78.9 µs。ML-KEM 的 Event 窗口与 X25519 几乎完全重叠。NCU 的 X25519 计数器探测返回 `ERR_NVGPUCTRPERM`，使用独立 CUDA Event 和 `cuobjdump` 作诊断。[分支 CSV](exp_full_gpu_v2_sm89_branch_events.csv) · [NCU 日志](exp_full_gpu_v2_sm89_ncu.log)

分支百分比基于两段 Event 中位数之和，重叠窗口与 Graph 时间单列。

| B | X25519 µs | ML-KEM µs | X25519 / ML-KEM | 重叠 µs | Graph 内 µs |
|---|---|---|---|---|---|
| 1 | 346.8 | 55.4 | 86.2% / 13.8% | 55.4 | 409.7 |
| 4 | 323.7 | 52.0 | 86.2% / 13.8% | 52.0 | 378.0 |
| 8 | 322.9 | 52.3 | 86.1% / 13.9% | 52.3 | 383.6 |
| 16 | 324.2 | 53.4 | 85.9% / 14.1% | 53.4 | 383.7 |
| 32 | 324.9 | 54.0 | 85.8% / 14.2% | 54.0 | 391.7 |
| 64 | 349.1 | 58.8 | 85.6% / 14.4% | 58.8 | 420.8 |
| 128 | 392.2 | 78.9 | 83.3% / 16.7% | 78.9 | 460.8 |


## 开放到达

三种策略复用相同计划到达轨迹，计入迟到提交、排队、HKDF 和清理。三场景 × 三档 SLA × 八档发压 × 三策略 × 三轮，共 648 轮。三轮均满足 p99、超时率、成功率和队列稳定性才记为可持续。两张 sm_89 实验代价表均从本次正式闭合 CSV 校准，架构与 CPU 成本口径一致。Burst / 1 ms 仅全卸载策略三轮达标，发压为 12k/s，该档全部回退 CPU。在全卸载的 216 轮中，48 轮实际卸载，2 个卸载轮仍达标。九组最高可持续档位中有 0 组至少一轮实际使用 GPU。Steady / 2 ms 和 5 ms 中，全卸载通过 40k/s、拆分通过 24k/s，纯 CPU 同样通过 40k/s。[开放到达 CSV](exp_full_gpu_v2_sm89_open_loop.csv) · [全卸载代价表](../configs/cost_model_full_sm89.yaml) · [拆分代价表](../configs/cost_model_exp_split_sm89.yaml)


单元格为三轮均可持续的最高发压档位（千请求/s） / 成功吞吐（千请求/s） / p99（ms） / GPU 卸载率。

| 场景 | SLA ms | cpu_avx2_mt | sla_hybrid | sla_full_gpu |
|---|---|---|---|---|
| Steady | 1 | 40 / 39.51 / 0.834 / 0.0% | 24 / 23.47 / 0.815 / 11.5% | 24 / 23.53 / 0.692 / 0.0% |
| Steady | 2 | 40 / 39.54 / 0.991 / 0.0% | 24 / 23.51 / 0.782 / 11.3% | 40 / 39.59 / 0.827 / 0.0% |
| Steady | 5 | 40 / 39.57 / 0.860 / 0.0% | 24 / 23.52 / 0.910 / 10.6% | 40 / 39.57 / 0.913 / 0.0% |
| Burst | 1 | — | — | 12 / 11.73 / 0.822 / 0.0% |
| Burst | 2 | 12 / 11.73 / 0.777 / 0.0% | 24 / 23.55 / 1.931 / 12.5% | 12 / 11.73 / 0.887 / 0.0% |
| Burst | 5 | 40 / 40.13 / 4.516 / 0.0% | 40 / 40.14 / 4.222 / 9.1% | 24 / 23.74 / 2.036 / 0.0% |
| Load-Shift | 1 | 12 / 11.82 / 0.698 / 0.0% | — | 12 / 11.82 / 0.747 / 0.0% |
| Load-Shift | 2 | 12 / 11.82 / 0.662 / 0.0% | — | 12 / 11.82 / 0.704 / 0.0% |
| Load-Shift | 5 | 12 / 11.82 / 0.644 / 0.0% | 12 / 11.82 / 1.625 / 9.1% | 12 / 11.82 / 0.609 / 0.0% |

### 同档 CPU 核时

| 场景 | SLA ms | 策略 | 发压 千请求/s | CPU 核时 µs/请求 | 比纯 CPU 节省 |
|---|---|---|---|---|---|
| Steady | 1 | `cpu_avx2_mt` | 40 | 61.32 | +0.0% |
| Steady | 1 | `sla_hybrid` | 24 | 72.22 | -1.3% |
| Steady | 1 | `sla_full_gpu` | 24 | 70.96 | +0.1% |
| Steady | 2 | `cpu_avx2_mt` | 40 | 61.14 | +0.0% |
| Steady | 2 | `sla_hybrid` | 24 | 72.34 | -3.0% |
| Steady | 2 | `sla_full_gpu` | 40 | 61.33 | -0.3% |
| Steady | 5 | `cpu_avx2_mt` | 40 | 61.19 | +0.0% |
| Steady | 5 | `sla_hybrid` | 24 | 72.22 | -2.2% |
| Steady | 5 | `sla_full_gpu` | 40 | 61.32 | -0.6% |
| Burst | 1 | `sla_full_gpu` | 12 | 75.20 | -0.5% |
| Burst | 2 | `cpu_avx2_mt` | 12 | 74.43 | +0.0% |
| Burst | 2 | `sla_hybrid` | 24 | 62.50 | +0.8% |
| Burst | 2 | `sla_full_gpu` | 12 | 74.23 | -0.4% |
| Burst | 5 | `cpu_avx2_mt` | 40 | 57.52 | +0.0% |
| Burst | 5 | `sla_hybrid` | 40 | 57.00 | -0.1% |
| Burst | 5 | `sla_full_gpu` | 24 | 62.90 | +0.5% |
| Load-Shift | 1 | `cpu_avx2_mt` | 12 | 76.87 | +0.0% |
| Load-Shift | 1 | `sla_full_gpu` | 12 | 77.63 | -0.7% |
| Load-Shift | 2 | `cpu_avx2_mt` | 12 | 75.63 | +0.0% |
| Load-Shift | 2 | `sla_full_gpu` | 12 | 76.28 | -0.9% |
| Load-Shift | 5 | `cpu_avx2_mt` | 12 | 76.85 | +0.0% |
| Load-Shift | 5 | `sla_hybrid` | 12 | 78.13 | -3.0% |
| Load-Shift | 5 | `sla_full_gpu` | 12 | 76.72 | -0.1% |

### 全部档位实际卸载

| 策略 | 总轮数 | 卸载轮数 | 卸载且达标轮数 | 峰值卸载 | 峰值在途槽 |
|---|---|---|---|---|---|
| cpu_avx2_mt | 216 | 0 | 0 | 0.00% | 0 |
| sla_hybrid | 216 | 211 | 43 | 26.34% | 2 |
| sla_full_gpu | 216 | 48 | 2 | 11.10% | 2 |

全卸载策略有 9 个三轮达标最高档位，其中 0 个至少有一轮使用 GPU。


## 决策与复现

保留 B≥64 的闭合批量成果和实验实现。ML-KEM 已被明显较长的 X25519 分支覆盖，现有证据不支持优先实现 Mega-Kernel。主线 V4 可继续推进 Group B/C 和 5090 准备，默认采用 CPU ECDHE 加按需 ML-KEM 卸载。若后续恢复本实验，优先用同一门禁和到达轨迹验证减小 X25519 串行乘法代价或缩短组批等待是否能扩展达标档位。

```bash
cmake -S . -B build-full -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build-full --parallel
taskset -c 0,2,4,6 ctest --test-dir build-full --output-on-failure
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap --backend cuda_v2 --full-offload   --x25519 x25519_ladder4_fast --config configs/bench_v1.conf   --output results/exp_full_gpu_v2_sm89_overlap.csv
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap --backend cuda_v2 --full-offload   --x25519 x25519_ladder4_fast --branch-events --config configs/bench_v1.conf   --output results/exp_full_gpu_v2_sm89_branch_events.csv
taskset -c 0,2,4,6 build-full/bench_hybrid_overlap --backend cuda_v2 --full-offload --x25519 x25519_v1 --compare-x25519 x25519_ladder4_fast --branch-events --config configs/bench_v1.conf --output results/exp_full_gpu_v2_ablation/10-v1-to-final.csv
python scripts/calibrate_v3_costs.py --arch sm_89 --gpu-path gpu_full_graph   --input results/exp_full_gpu_v2_sm89_overlap.csv --output configs/cost_model_full_sm89.yaml
python scripts/calibrate_v3_costs.py --arch sm_89 --gpu-path gpu_overlap_graph   --input results/exp_full_gpu_v2_sm89_overlap.csv --output configs/cost_model_exp_split_sm89.yaml
taskset -c 0,2,4,6 build-full/bench_open_loop --config configs/bench_open_loop.conf   --model configs/cost_model_exp_split_sm89.yaml --full-model configs/cost_model_full_sm89.yaml   --x25519 x25519_ladder4_fast --output results/exp_full_gpu_v2_sm89_open_loop.csv
cuobjdump --dump-resource-usage build-full/libhykem_gpu.a | c++filt
```
