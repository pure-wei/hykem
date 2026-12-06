# HyKEM V8 · sm_120 全 GPU 卸载（Split vs Full）报告

**状态：Group A 闭合批量三方对照已完成并通过正确性验证；开放到达（`sla_full_gpu`）与完整 TLS 全卸载未交付。**

本轮在 `rtx5090-native-sm120` 分支上新增了一条**独立于主线引擎**的全卸载路径，因此不需要改动已验证的 `split_mlkem` 逻辑，也没有触碰调度器。

## 1. 实现

| 组件 | 说明 |
|---|---|
| 内核 | `src/gpu/x25519_cuda.{cu,hpp}`、`src/gpu/x25519_int32.cu`（取自 `9b20f74`），原生 `sm_120` 编译 |
| 引擎 | `src/gpu/full_offload.{hpp,cu}`：独立的 `FullOffloadBackend`，双槽位、每批一次 H2D 与一次 D2H、每桶预捕获一张含两支路的 Graph |
| 图结构 | 主流的 ML-KEM 内核 + 第二条流的 X25519 内核，`fork/join` 事件在捕获期建立依赖 |
| 基准 | `benchmarks/bench_full_offload.cu`：同轮交错跑 `cpu_avx2_mt` / `gpu_overlap_graph` / `gpu_full_graph`，7 轮 × 64 批 |
| 测试 | `tests/test_x25519_kernel.cu`（CTest `gpu_x25519`）：RFC 7748 KAT、338 组 OpenSSL 差分、低阶点、守卫字节、100 次重放 |

正确性：`--verify` 用 GPU 产出的密文、服务端 X25519 公钥与两段秘密，走客户端 `finish()` 重建会话密钥，与 CPU 参考逐字节一致（8/8）。CTest **13/13**。

## 2. 闭合批量三方对照（RTX 5090，`taskset -c 0,2,4,6`，Group A）

p50 为批延迟中位数（7 轮 × 64 批）。`Full/Split` 小于 1 表示全卸载更快。

| B | CPU µs | Split µs | Full µs | Split/CPU | Full/CPU | Full/Split |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 79.3 | 119.7 | 333.0 | 0.66× | 0.24× | 2.78× |
| 4 | 303.4 | 166.5 | 337.6 | 1.82× | 0.90× | 2.03× |
| 8 | 483.4 | 145.8 | 339.8 | 3.32× | **1.42×** | 2.33× |
| 16 | 614.5 | 119.5 | 344.8 | 5.14× | 1.78× | 2.89× |
| 32 | 648.0 | 126.4 | 357.6 | 5.13× | 1.81× | 2.83× |
| 64 | 1291.0 | 127.7 | 379.0 | 10.11× | 3.41× | 2.97× |
| 128 | 2565.9 | 141.0 | 427.9 | 18.19× | 6.00× | 3.03× |
| 256 | 5119.5 | 190.7 | 520.4 | **26.85×** | 9.84× | 2.73× |

- **Split 的交叉点在 B=4**（1.82×），此后一路领先，B=256 达 26.85×。
- **Full 的交叉点在 B=8**（1.42×），但**任何批量都没有跑赢 Split**。
- Full 的批延迟几乎恒定（333→520 µs），因为 `x25519_ladder4_fast` 内核本身**单批延迟 307 µs 且与批量无关**（同批 ML-KEM 仅 50–63 µs，见第 3 节）。

## 3. 为什么 Full 追不上：内核延迟实测

单独 launch 内核、同步计时（200 次平均）：

| 内核 | B=1 | B=256 |
|---|---:|---:|
| `x25519_ladder4_fast` | 307.1 µs | 308.4 µs |
| `x25519_int32` | 516.1 µs | 519.4 µs |
| `mlkem_cuda_v2` | 49.6 µs | 62.7 µs |

X25519 梯子是**延迟受限**：单批 307 µs 与批量无关，说明并行度够但单条请求的关键路径长（`unsigned __int128` 乘在 32 位硬件上被展开）。它把每一批的关键路径都抬高约 300 µs，而 CPU 侧 ECDHE 只占 Split 路径的一小部分且可与 ML-KEM 重叠。

资源：`ladder4_fast` 72 REG、0 STACK、0 LOCAL；`ladder2` 92、0、0；`int32` 126、0、0；参考实现 `v1` 40 REG 但有 **2304 B STACK**，不用于生产。

## 4. 跨硬件边界：强 CPU + Ada vs 弱 CPU + Blackwell

sm_89 取归档 `exp_full_gpu_v2_sm89_overlap.csv`（同 7 轮交错口径），sm_120 为本轮数据。

| 指标 | sm_89（4070 Ti SUPER） | sm_120（RTX 5090） |
|---|---|---|
| Split 交叉点（对 CPU） | B=4 起仍略慢，B=32 才 0.88×，B≥64 才稳定领先 | **B=4 起领先（1.82×）**，B=256 达 26.85× |
| Full 交叉点（对 CPU） | **B=64（1.43×）**，B=128 达 1.57× | **B=8（1.42×）**，B=256 达 9.84× |
| Full vs Split | B=1 慢 4.65×，**B=64 反超（Full 快 1.51×）**，B=128 快 1.58× | **全批量落后 2.0–3.0×** |
| Full 批延迟量级 | 450–980 µs | 333–520 µs |

边界结论：

1. **强 CPU + 中端卡**：小块时 CPU 的 ECDHE 仍便宜，Split 与 CPU 接近；KEM 与 ECDHE 各自成为瓶颈后，把两支路一起放进图里能在 **B≥64** 拿到 1.5× 左右收益。
2. **弱 CPU + 旗舰卡**：CPU 单请求成本被拉高后，仅卸载 ML-KEM 就足以在 **B=4** 取得领先并累积到 26.85×；此时再卸载 X25519 反而因为 GPU 梯子的 307 µs 关键路径把每批拖慢 2.7–3×。
3. 因此**最优卸载边界随 CPU 强度移动**：CPU 越弱，越早需要卸载，但越应该只卸载 KEM（Split）；全卸载的适用区间不是"CPU 越弱越合适"，而是"CPU 已经无法与 ML-KEM 并行处理 ECDHE"——这需要开放到达或 TLS 阶段来判定，本轮未做。

## 5. 未交付

| 项 | 原因 |
|---|---|
| `sla_full_gpu` 开放到达 | 需要把全卸载接入 V8 调度器；三方合并在调度器有 14 处架构级冲突（flight 引用语义、CPU 流水、过期扫描），本轮按约定 A 方案未改动调度器。 |
| 完整 TLS `hykem_async_tls_full_sla` | 依赖调度器接管 X25519 派生；Provider 目前只拦截 KEM。 |
| Fig 8 的开放到达面板 | 依赖上面两项。fig8 当前只含闭合批量四面板。 |

## 6. 复现

```bash
# 内核一致性 + 图正确性
taskset -c 0,2,4,6 ./build-v8-sm120/bench_full_offload --verify --batches 8 --rounds 1 --per-round 1 --warmup 0
# 三方闭合对照
taskset -c 0,2,4,6 ./build-v8-sm120/bench_full_offload \
  --batches "1 4 8 16 32 64 128 256" --rounds 7 --per-round 64 --warmup 12 \
  --output results/v8_sm120_split_vs_full.csv
python3 scripts/generate_full_offload_figures.py
```
