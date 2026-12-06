# HyKEM V8 · sm_120 全 GPU 卸载移植报告

**状态：内核层已移植并通过验证；图调度 / 开放到达 / Fig 8 未交付。** 本文件只记录已经实测的内容，不包含任何全卸载加速比结论。

## 1. 已交付

| 项 | 内容 |
|---|---|
| 内核源码 | `src/gpu/x25519_cuda.cu`、`src/gpu/x25519_cuda.hpp`、`src/gpu/x25519_int32.cu`，取自 `exp/gpu-full-offload` 的 `9b20f74` |
| 公开接口 | `include/hykem/gpu_backend.hpp` 新增 `GpuOffloadMode`、`X25519Implementation`、`x25519_bytes` 与名称解析；纯增量，主线 `split_mlkem` 逻辑未改 |
| 构建 | `hykem_gpu` 加入两个 X25519 翻译单元，`sm_120` 原生编译（`compute_120,sm_120`） |
| 测试 | 新增 `tests/test_x25519_kernel.cu` 与 CTest 项 `gpu_x25519` |

## 2. 验证结果（RTX 5090，`taskset -c 0,2,4,6`）

CTest **13/13** 通过（原 12 项 + `gpu_x25519`），既有 `sm_120` 门禁无回归。

`test_x25519_kernel` 对四个实现逐一验证：

- RFC 7748 §5.2 测试向量（共享密钥逐字节比对）；
- **338 组**随机标量/对端与 OpenSSL 3.x EVP 的公开密钥与共享密钥逐字节比对；
- 低阶点（全零对端）拒收：`ok` 标志为 0；
- 输出记录后的 64 B 守卫字节未被写入；
- **100 次**新鲜随机重放。

四个实现均通过：`x25519_v1`、`x25519_int32`、`x25519_ladder2`、`x25519_ladder4_fast`。

## 3. 静态资源（`cuobjdump --dump-resource-usage`, sm_120）

| 内核 | REG/线程 | STACK B | LOCAL B | 结论 |
|---|---:|---:|---:|---|
| `x25519_ladder4_fast`（生产默认） | 72 | 0 | 0 | 无栈/局部溢出 |
| `x25519_ladder2` | 92 | 0 | 0 | 无栈/局部溢出 |
| `x25519_int32` | 126 | 0 | 0 | 无栈/局部溢出 |
| `x25519_v1`（参考实现） | 40 | **2304** | 0 | 有栈溢出，不得用于生产 |

`x25519_v1` 的 2304 B 栈占用来自标量数组落到本地栈；默认实现是 `ladder4_fast`，其 STACK/LOCAL 均为 0。这一点与特性分支“0 栈溢出”的描述只在默认实现上成立，v1 不成立，特此记录。

## 4. 未交付及原因

| 计划项 | 状态 | 原因 |
|---|---|---|
| `gpu_full_graph` 闭合批量三方对照（B=1..256） | 未交付 | 需要把全卸载分支并入 V8 的 `gpu_batch.cu`。三方合并产生 **14 处**语义冲突：V8 已把布局泛化为按组 `GroupSpec`、加入紧凑传输、代际校验与工作区对照，特性分支仍是写死 ML-KEM-768 的旧引擎。 |
| `sla_full_gpu` 开放到达 | 未交付 | V8 调度器在 V8 中已重写（flight 引用语义、CPU 流水、过期扫描、`raw` 策略），三方合并产生 **14 处**架构级冲突；强行合并会破坏已验证的 SLA 规划路径。 |
| `fig8_split_vs_full_sm89_vs_sm120` | 未交付 | 依赖上面两项的真实数据。**没有数据就不出图**。 |
| 完整 TLS 的 `hykem_async_tls_full_sla` | 未交付 | 依赖调度器接管 X25519 派生；OpenSSL Provider 目前只拦截 KEM，边界见下。 |

因此本轮**没有**任何 `full_hybrid` 的吞吐、延迟或加速比数字，`PAPER_SUMMARY_SM120.md` 也未加入相关行。

## 5. 边界结论

- 移植阻塞点不在数学内核，而在 V8 与 `exp/gpu-full-offload` 之间的引擎分叉：内核文件可原样使用，图捕获、槽位与调度器需要重新实现而非合并。
- 若要继续，建议在 V8 引擎上新增独立的 `FullBatchState`（不复用 `BatchLayout`），以 `bench_hybrid_overlap --full-offload` 单点接入闭合批量；调度器 `sla_full_gpu` 放在其后单独做，避免同时改动已验证的 SLA 路径。
