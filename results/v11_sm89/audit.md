# HyKEM CUDA 常量时间静态审计 · sm_89

**通过已定义的静态门禁**。源码审阅以 `V8 GPU review + V11 CPU response review (16bd3eb..4212fcc)` 为基准。
反汇编对象为 `libhykem_gpu.a`，SHA-256 `c19326eba1987dfc0d3f4257ce862bec62dfd17beb9c3b0d379462ce1a690570`。
`Cuda compilation tools, release 12.8, V12.8.90`。

范围覆盖生产紧凑 SoA 与 V7 SoA 对照的 ML-KEM-768 和 ML-KEM-1024，以及 ML-KEM-768 AoS / AoSoA 变体。
相对 V8，CPU respond 在 16bd3eb 增加 HybridOutput，按公开调用模式选择原型派生或交给 TLS 派生。
该选择与秘密无关，位于两原语和拼接之后。GPU 快照未改动。
审阅包含 cuPQC 的开源适配层。闭源库内部实现、驱动、固件、寄存器残留和共租户侧信道在审计范围之外。
静态审阅与未检出统计显著的时序差异均不能代替形式化侧信道证明。

## 目标指令与资源

| 变体 | REG | STACK B | LOCAL B | SHARED B | LDL/STL | PTX local | 谓词控制转移 | LDC/ULDC | STS 写零 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ML-KEM-768 AoS `mlkem_matrix_gen_fused` | 35 | 0 | 0 | 0 | 0 | 0 | 7 | 3 | 0 |
| ML-KEM-768 AoS `mlkem_noise_decode_fused` | 35 | 0 | 0 | 0 | 0 | 0 | 8 | 3 | 0 |
| ML-KEM-768 AoS `mlkem_ntt_fused` | 40 | 0 | 0 | 3584 | 0 | 0 | 4 | 6 | 7 |
| ML-KEM-768 AoS `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |
| ML-KEM-768 SoA `mlkem_matrix_gen_fused` | 36 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| ML-KEM-768 SoA `mlkem_noise_decode_fused` | 35 | 0 | 0 | 0 | 0 | 0 | 8 | 3 | 0 |
| ML-KEM-768 SoA `mlkem_ntt_fused` | 40 | 0 | 0 | 3584 | 0 | 0 | 4 | 6 | 7 |
| ML-KEM-768 SoA `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |
| ML-KEM-768 AoSoA `mlkem_matrix_gen_fused` | 36 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| ML-KEM-768 AoSoA `mlkem_noise_decode_fused` | 35 | 0 | 0 | 0 | 0 | 0 | 8 | 3 | 0 |
| ML-KEM-768 AoSoA `mlkem_ntt_fused` | 40 | 0 | 0 | 3584 | 0 | 0 | 4 | 6 | 7 |
| ML-KEM-768 AoSoA `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |
| ML-KEM-768 Compact SoA `mlkem_matrix_gen_fused` | 36 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| ML-KEM-768 Compact SoA `mlkem_noise_decode_fused` | 32 | 0 | 0 | 0 | 0 | 0 | 4 | 3 | 0 |
| ML-KEM-768 Compact SoA `mlkem_ntt_fused` | 40 | 0 | 0 | 3584 | 0 | 0 | 5 | 6 | 7 |
| ML-KEM-768 Compact SoA `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |
| ML-KEM-1024 SoA `mlkem_matrix_gen_fused` | 36 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| ML-KEM-1024 SoA `mlkem_noise_decode_fused` | 35 | 0 | 0 | 0 | 0 | 0 | 8 | 3 | 0 |
| ML-KEM-1024 SoA `mlkem_ntt_fused` | 40 | 0 | 0 | 4608 | 0 | 0 | 7 | 4 | 9 |
| ML-KEM-1024 SoA `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |
| ML-KEM-1024 Compact SoA `mlkem_matrix_gen_fused` | 36 | 0 | 0 | 0 | 0 | 0 | 6 | 3 | 0 |
| ML-KEM-1024 Compact SoA `mlkem_noise_decode_fused` | 32 | 0 | 0 | 0 | 0 | 0 | 4 | 3 | 0 |
| ML-KEM-1024 Compact SoA `mlkem_ntt_fused` | 40 | 0 | 0 | 4608 | 0 | 0 | 7 | 4 | 9 |
| ML-KEM-1024 Compact SoA `mlkem_warp_hash` | 38 | 0 | 0 | 0 | 0 | 0 | 10 | 5 | 0 |

按稳定的 rank、layout、阶段顺序拼接 SASS 指令编码后的 SHA-256 为 `c0df8a100c6dbe1fb6b6b390c6a87c82b7475cb8442ab8b118cdee1da8c7cf2f`。
计数范围包括同一内核体内的编译器辅助块。控制转移计数含带谓词的退出，LDC/ULDC 是常量空间访问。
计数只记录指令形状，操作数来源由对应源码审阅确定。`LOP3.LUT` 用立即数描述布尔函数。

本次未提供同架构基准反汇编。源码门禁和当前二进制检查仍执行。

## 分支与访存来源

| 实现 | 观察到的控制与索引来源 | 秘密处理 |
|---|---|---|
| `mlkem_warp_hash` 与 `KeccakWarp::permute` | `actual`、项号、lane、块号和固定回合，`rotations` 由 lane 索引，`round_constants` 由回合索引 | `coins` 参与异或、旋转、shuffle 与固定位置写入 |
| `mlkem_matrix_gen_fused` | `used`、`a/b < q` 与压紧写地址由封装公钥末尾 32 B 的公开 `rho` 及多项式坐标导出 | 允许 FIPS 203 `SampleNTT` 公开拒绝采样的分支与循环 |
| `mlkem_noise_decode_fused` | 由公开的项号、rank、lane、多项式号与循环计数选择噪声生成或公钥解码 | 私有 PRF seed 与采样位只进入算术，写地址由系数序号计算 |
| `mlkem_ntt_fused`、`field`、`compress` | NTT `zetas` 由公开的蝶形层次与线程序号索引，密文地址由公开的布局和编码位置计算 | 系数参与模算术与位打包，`r/u` 共享内存由 volatile 写零 |
| `KernelArgs` 与 `Workspace` | 指针、公开容量、stride、字段号和项号计算地址 | 布局不使用秘密作索引 |
| `Compact SoA` | PRF 地址只由公开的项号、poly、lane 和系数号计算，所有 Warp 读完 seed 后使用 block barrier | 第零个 PRF 输出覆盖 seed，原始 4-bit 噪声由 NTT 固定算术解码，公钥直接读入 |
| cuPQC `encapsulate_kernel` 适配层 | 公开 `actual`、项号、stride、线程号与描述符尺寸 | 通过同一 slot 传入新鲜 coins，`execute` 完成后同步并用 volatile 清零显式 shared scratch |

## 槽位清理与退出

| 路径 | 可复核的源码行为 |
|---|---|
| 封装提交 | `submit_batch_impl` 在 `acquire` 前校验公钥，正式路径通过 `RAND_priv_bytes` 产生新鲜 coins。紧凑布局在填入上传记录后擦除临时 RNG 区域 |
| 紧凑布局正常完成 | 同一 stream 在 D2H 和 `done_event` 后排入工作区与 device slot 清零，随后记录 `clean_event`。`wait_batch` 拷贝有效输出并调用 `cleanse_host`，复用前由 `wait_clean` 等待上一次清零 |
| 非紧凑布局正常完成 | `wait_batch` 调用 `SlotBuffer::cleanse`，等待 device slot 与 workspace 清零后擦除 host slot |
| 封装与消费异常 | 进入传输 `try` 后抛错会尝试 `slot.cleanse()`；失败则保留 busy 状态，阻止提前复用。对无效 token 或不足的输出容量，拒绝操作并保留原所有权以供原持有者重试或销毁 |
| 回收和析构 | `release_batches` 先同步 stream。`release` 对仍 busy 的 slot 和存在的 workspace 发出清零，尝试同步后释放，host 全部经 `OPENSSL_cleanse`。析构为 noexcept，设备或上下文发生不可恢复错误时仅能尽力清理 |
| Generation 与检查 | `pending` / `completed_slot` 校验 slot、batch ID 与 generation。GPU 回归测试检查设备和 host 清零、旧 token、非规范公钥、尾批及 Graph 新鲜随机量 |

这项检查记录已审阅源码的身份，并检查目标指令的局部内存访问、资源登记和跳转范围。
审计的擦除范围是 CUDA 后端的工作区与 staging 缓冲，复制给调用者的输出由调用者管理。
它不构成二进制污点分析，也不认证任何无法完成的 CUDA 写入。

| 审阅文件 | SHA-256 | 与审阅快照比较 |
|---|---|---|
| `src/gpu/mlkem_cuda_v2.cu` | `5363a3e15465d1ef82edb22461768298a7a9bb6e4b676832a47e8931f973ede8` | 一致 |
| `src/gpu/mlkem768_device.cuh` | `43b542b69a6fd022be296e620a6080736284f5e4f5c0ab587810030fff060b2a` | 一致 |
| `src/gpu/gpu_batch.cu` | `253f2638adfff2e46fccc57644d1d7d27243d7354e1332f18d58f4f584568391` | 一致 |
| `src/gpu/mlkem_cupqc.cu` | `07035a44aae9ee5564b02e64631d56cab4ff8db5de17506468ece57ee4dcc38c` | 一致 |
| `src/gpu/gpu_backend.cu` | `b262f9c02050d77c68f5b704853e1827dca5b48f9314d7a92159a7ab6d03949f` | 一致 |
| `src/gpu/gpu_internal.hpp` | `e79f3b6fcb2a6b80c5de80e72c186a5c71d307e461340ba3235f256b5881671c` | 一致 |
| `src/gpu/mlkem_batch_validation.cpp` | `d8b5cf1fcabb40c4ccaf079feaf72de0726a8631abf7e743488e31d5347edd57` | 一致 |
| `src/gpu/mlkem_batch_validation.hpp` | `c5b5a3b5d91971415512040790c7266dfa50c41f5be9a57aa679140311a9359d` | 一致 |
| `include/hykem/gpu_backend.hpp` | `8860f47c0f93ec0e3fdb5e11c91b5dbe68b75315d7def70834fe71d5d4b74318` | 一致 |
| `src/cpu/hybrid_cpu.cpp` | `a52dd229b3cd618531838728a915c58b965476e0922f31b78ebc0d637e16d600` | 一致 |

依据在 [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) 与 [NVIDIA CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。
