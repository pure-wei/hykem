# `hykem` 仓库初始化与前期研发执行指令（可直接交给 Coding Agent 执行）

> **使用方式**：将本文件保存为仓库根目录下的 `AGENT_BOOTSTRAP.md`，或直接全文复制发给你的 Coding Agent（如 Claude Code / Cursor / Codex / Gemini CLI）执行。所有规范参数、基线设计与测试口径均严格来源于开题报告《面向高并发服务的混合密钥协商异构加速研究》。

> **V1 Group A 开发与验收**请使用 [HyKEM kernel 优化技能](.agent/skills/hykem-kernel-opt/SKILL.md)。该技能包含当前异步 ABI、Graph 正确性门禁和 profiling 流程。

---

## 0. 项目背景与硬性约束（Agent 必读）

你正在初始化一个全新的空白仓库（项目名：`hykem`），用于实现硕士课题 **《面向高并发服务的混合密钥协商异构加速研究》** 的第一、二阶段原型与实验基线。

### 研究边界与不可违背的约束
1. **研究对象限定**：单机 `x86_64 CPU + NVIDIA GPU` 上的三组 TLS 1.3 混合密钥协商（RFC 9954 / RFC 10024），不扩展至新协议设计、多 GPU 集群或签名/证书加速：
   - **A 组（主力深入优化）**：`X25519MLKEM768` — 份额与共享秘密顺序为 **ML-KEM 在前、ECDHE 在后**；客户端/服务端份额长度 **`1216 / 1120` 字节**。
   - **B 组（验证传统分支差异迁移）**：`SecP256r1MLKEM768` — 份额与共享秘密顺序为 **ECDHE 在前、ML-KEM 在后**；客户端/服务端份额长度 **`1249 / 1153` 字节**。
   - **C 组（验证重曲线与大 KEM 工作集迁移）**：`SecP384r1MLKEM1024` — 份额与共享秘密顺序为 **ECDHE 在前、ML-KEM 在后**；客户端/服务端份额长度 **`1665 / 1665` 字节**。
2. **真实工作量原则**：
   - 差分测试时可控制随机币以验证一致性；**正式性能测试必须为每次协商提供新鲜随机输入**，不得复用随机秘密或临时私钥。
   - 完整 KEM 与完整混合路径计时必须明确区分并保留：随机数生成、公钥有效性检查、哈希/采样、编码与主机—设备传输开销，不得仅拿单原语微基准冒充完整路径收益。
   - 异步槽位复用**仅限于存储空间**，临时秘密必须在最后一次访问后显式清零（如 `OPENSSL_cleanse` / 显式内存清理）。
3. **评测统计规范**：
   - 预先固定 CPU 核预算、TLS 证书与密码套件、p99 时延上限与超时判定条件。
   - 对照基线保留三层：通用 CPU 实现、AVX2 多线程 CPU 实现、同核预算 GPU 同步卸载基线。
   - 正式性能对比采用**至少 7 轮交错配对（interleaved paired runs）**，记录 wall time、CPU time/request、p50/p95/p99 及 **95% 置信区间**；正式吞吐统计期间必须关闭 profiler。

---

## 1. 第一步：创建 `hykem` 环境与安装依赖

请按以下顺序在原生 Linux 环境中执行环境搭建（如当前机器为 WSL2，请在环境快照中显式标注 `wsl2`，后续在原生 Linux 复测）：

### 1.1 创建并激活名为 `hykem` 的 Python 环境
优先使用 Conda；若系统未安装 Conda，则回退到 `python3 -m venv .venv_hykem`：

```bash
# 方案 A（推荐）：Conda 环境
conda create -n hykem python=3.11 -y
conda activate hykem

# 安装 Python 实验调度、统计分析与可视化依赖
pip install --upgrade pip
pip install numpy scipy pandas matplotlib pyyaml pytest psutil
```

### 1.2 检查并安装 C++ / CUDA 工具链与密码库
1. **基础编译与绑核工具**（Ubuntu/Debian 示例）：
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     build-essential cmake ninja-build pkg-config git perl curl \
     numactl hwloc
   ```
2. **CUDA Toolkit 检测**：运行 `nvidia-smi` 与 `nvcc --version` 确认驱动与 CUDA 版本（记录到环境快照；若当前无 GPU，确保 CPU/TLS 模块可独立通过 `-DHYKEM_ENABLE_CUDA=OFF` 编译运行）。
3. **OpenSSL 3.6+（原生支持 `EVP_KEM-ML-KEM` 与 RFC 10024 三组混合协商）**：
   - 检测系统 `openssl version`；若低于 3.5/3.6 或不支持 `X25519MLKEM768` / `SecP256r1MLKEM768` / `SecP384r1MLKEM1024`，则自动在 `third_party/install/openssl` 下从源码编译安装 OpenSSL（开启与关闭汇编的两套或通过 `OPENSSL_ia32cap` 控制通用/AVX2 路径，并在快照中记录实际指令分派）。
4. **`liboqs`（独立参考实现，用于差分验证与基线对照）**：
   - 在 `third_party/install/liboqs` 下通过 CMake 编译安装最新稳定版 `liboqs`，保留 `OQS_DIST_BUILD` / AVX2 配置记录。
5. **NVIDIA `cuPQC` SDK（可选，GPU 对照基线）**：
   - 检查环境变量 `CUPQC_ROOT`；若已安装则通过 CMake 自动探测并接入对照接口；若未安装，则先构建原生 CUDA 最小封装与传输占位模块，并在 README 中记录 `CUPQC_ROOT` 配置方法。

---

## 2. 第二步：初始化仓库目录结构与前期准备工作

在仓库根目录创建如下清晰、可复现的工程骨架：

```text
hykem/
├── CMakeLists.txt
├── README.md
├── configs/
│   ├── groups.yaml              # A/B/C 三组 RFC 10024 参数与份额长度配置
│   └── bench_phase1.yaml        # 阶段一/二基线测试参数（核预算、批量、轮次）
├── include/hykem/
│   ├── spec.hpp                 # 三组规范常量、拼接顺序与校验接口
│   ├── timer.hpp                # 高精度单调时钟与阶段耗时数据结构 (Tpre/Tx/Tg/Tk/Tpost)
│   ├── hybrid_cpu.hpp           # CPU 混合协商与单原语封装接口
│   ├── tls_bio.hpp              # 含证书验证的 TLS 1.3 内存 BIO 握手原型接口
│   └── gpu_backend.hpp          # GPU 异步/同步卸载统一抽象接口与双缓冲槽位定义
├── src/
│   ├── spec/spec.cpp
│   ├── cpu/hybrid_cpu.cpp       # OpenSSL 3.x + liboqs 通用/AVX2 多线程基线实现
│   ├── tls/tls_bio.cpp          # 最小 TLS 1.3 内存 BIO 完整握手服务端/客户端
│   └── gpu/mlkem_gpu_stub.cu    # CUDA 页锁定 vs pageable 传输基准与同步卸载占位
├── tests/
│   ├── test_spec_and_kat.cpp    # 三组长度/顺序断言、FIPS 203 KAT、篡改隐式拒绝
│   ├── test_diff_backends.cpp   # OpenSSL vs liboqs 同随机币差分测试 + 边界请求
│   └── test_tls_handshake.cpp   # 三组完整 TLS 1.3 内存 BIO 握手与异常错误处理
├── benchmarks/
│   ├── bench_primitives.cpp     # 客户端 KeyGen/Decaps、服务端 Encaps、ECDHE 分项基准
│   ├── bench_hybrid_cpu.cpp     # 完整混合服务端分项耗时（含搬运/派生）多线程基准
│   ├── bench_tls_bio.cpp        # 含证书验证的完整 TLS 1.3 内存 BIO 握手基准
│   └── bench_gpu_transfer.cu    # H2D/D2H pageable vs pinned 内存传输与核函数启动开销
├── scripts/
│   ├── collect_env_snapshot.py  # 采集 OS/CPU/AVX2/GPU/驱动/编译器/OpenSSL/liboqs 快照
│   ├── gen_test_certs.sh        # 生成固定测试证书（ECDSA/RSA）控制 TLS 认证变量
│   ├── run_phase1_bench.py      # 固定核绑核（taskset）+ 7 轮交错配对执行器
│   └── analyze_stats.py         # 计算 p50/p95/p99、加速比、95% 置信区间并出图
└── results/
    └── .gitkeep
```

### 前期必须完成的准备动作
1. 运行 `scripts/collect_env_snapshot.py`，输出 `results/env_snapshot.json`，记录：
   - 操作系统内核、是否 WSL2、CPU 型号、物理核/逻辑核拓扑、CPU flags（明确检测 `avx2` / `avx512ifma`）、调频策略；
   - GPU 型号、驱动版本、CUDA 版本；
   - GCC/Clang 版本、CMake 配置、OpenSSL 精确版本与支持的 hybrid groups 列表、`liboqs` 版本与构建标志。
2. 运行 `scripts/gen_test_certs.sh`，在 `configs/certs/` 下生成固定自签名 CA 与服务端证书，确保 A/B/C 三组测试使用**完全相同的证书与 TLS 1.3 密码套件**（如 `TLS_AES_256_GCM_SHA384`）。

---

## 3. 第三步：需要编写并执行的测试内容

严格覆盖开题报告阶段一、二的正确性与基线要求，所有测试接入 `ctest` 和 `pytest`：

| 测试模块 | 测试内容与覆盖边界 | 验收通过标准 |
| :--- | :--- | :--- |
| **规范与份额核对** (`test_spec_and_kat`) | 核对 A/B/C 三组客户端/服务端份额字节长度（`1216/1120`、`1249/1153`、`1665/1665`）及共享秘密拼接顺序（A 组 ML-KEM 在前，B/C 组 ECDHE 在前）；校验 FIPS 203 标准测试向量。 | 全部断言通过，长度与拼接顺序 100% 匹配 RFC 10024。 |
| **差分与隐式拒绝测试** (`test_diff_backends`) | 使用受控随机币对比 OpenSSL 与 `liboqs` 生成的公钥、密文与共享秘密；测试**长度正确的篡改密文**是否触发 ML-KEM 隐式拒绝（不报错崩溃且导出与合法密钥不同的伪随机秘密）；覆盖截断/超长异常输入。 | 默认快速测试 ≥ 1,000 组零不一致；提供 `--full` 开关支持 100,000 组压力回归。 |
| **TLS 1.3 完整握手正确性** (`test_tls_handshake`) | 通过内存 BIO 跑通 A/B/C 三组含证书验证的完整 TLS 1.3 握手（ClientHello → ServerHello → CertificateVerify → Finished），并验证消息篡改时的错误拒绝与清理逻辑。 | 三组协商后两端会话密钥与收发应用数据完全一致，异常用例全部正确拒绝。 |
| **CPU 通用 vs AVX2 基线** (`bench_primitives` & `bench_hybrid_cpu`) | 通过 `OPENSSL_ia32cap` 对比通用路径与 AVX2 路径；分项计量 $T_{pre}$、$T_x$（ECDHE）、$T_{kem}$（ML-KEM 封装）、$T_k$（HKDF 派生）、$T_{post}$；测试单线程与固定核预算多线程（如 1/2/4/8 核），批量覆盖 `1, 8, 16, 32, 64, 128`。 | 输出含 `group, backend, threads, batch, timing_scope, include_rng` 列的 CSV，验证 AVX2 相对通用实现有稳定正加速。 |
| **最小 TLS 握手基线** (`bench_tls_bio`) | 固定证书与密码套件，使用内存 BIO 隔离网络波动，测量三组完整握手吞吐与 p50/p95/p99 时延及 CPU 时间/请求。 | 完成 7 轮交错配对，输出均值、p50/p95/p99 与 95% 置信区间汇总表。 |
| **GPU 传输与同步卸载基线** (`bench_gpu_transfer`，有 GPU 时) | 对比 pageable 与 pinned（页锁定）内存在不同批量下的 H2D/D2H 耗时、缓冲分配与峰值显存/固定内存占用；验证 CUDA stream/event 异步生命周期与槽位访问后秘密清零。 | 生成批量—传输耗时表，无 CUDA 错误与内存泄漏（`cuda-memcheck` / `compute-sanitizer` 可检）。 |

---

## 4. 第四步：代码实现要求与执行顺序（交给 Agent 逐步落实）

请 Agent 按以下顺序自主编写代码、编译并运行验证，每完成一个里程碑输出简明验证结果：

1. **里程碑 M1（环境与构建系统）**：
   - 创建 `hykem` 环境并安装所需包；编写并运行 `scripts/collect_env_snapshot.py`，输出 `results/env_snapshot.json`。
   - 编写顶层 `CMakeLists.txt`（C++17，开启 `-O3 -Wall -Wextra`，自动查找 OpenSSL 3.6+、`liboqs` 与可选 CUDA），确认空工程配置成功。
2. **里程碑 M2（规范层与正确性测试套件）**：
   - 实现 `include/hykem/spec.hpp`、`src/spec/spec.cpp`、`include/hykem/timer.hpp`。
   - 实现 `src/cpu/hybrid_cpu.cpp`（支持 `X25519MLKEM768`、`SecP256r1MLKEM768`、`SecP384r1MLKEM1024`，暴露单原语与分项阶段计时）与 `src/tls/tls_bio.cpp`（含证书验证的内存 BIO 完整握手）。
   - 编写并运行 `tests/test_spec_and_kat.cpp`、`tests/test_diff_backends.cpp`、`tests/test_tls_handshake.cpp`，确保 `ctest --output-on-failure` 全部通过。
3. **里程碑 M3（阶段一 CPU/TLS 基线与统计分析流水线）**：
   - 编写 `benchmarks/bench_primitives.cpp`、`benchmarks/bench_hybrid_cpu.cpp`、`benchmarks/bench_tls_bio.cpp`。
   - 编写 `scripts/run_phase1_bench.py`（使用 `taskset` 绑定固定物理核、执行预热与 7 轮交错配对、分别测量通用与 AVX2 路径）和 `scripts/analyze_stats.py`（输出汇总 Markdown 表格、95% 置信区间 JSON 与阶段耗时占比堆叠图）。
   - 运行一轮快速端到端基线评测，把结果归档至 `results/phase1_baseline/`。
4. **里程碑 M4（阶段二 GPU 同步卸载接口与传输基准占位）**：
   - 编写 `include/hykem/gpu_backend.hpp`（预留 `SlotBuffer` 双缓冲槽位结构体，含 `request_id`、`generation` 槽位代次、`cudaEvent_t done_event` 与 `cleanse()` 秘密清零接口，严格对齐开题报告第 6 页“异步并发与秘密数据生命周期”约束）。
   - 编写 `src/gpu/mlkem_gpu_stub.cu` 与 `benchmarks/bench_gpu_transfer.cu`（测量 pageable vs pinned 的 H2D/D2H 延迟曲线，为后续阶段三同批重叠与阶段四 AoS/SoA/AoSoA 布局优化提供可复用的底层测试框架）。
5. **最终交付检查**：
   - 在根目录生成完善的 `README.md`（包含环境复现命令、编译开关、测试命令与阶段一基线结果摘要）。
   - 执行一次全量 `ctest` + 快速基线脚本，确认全部退出码为 0，且无未跟踪临时垃圾文件。

## 5. 后续实验与 V1–V8 归档

每轮后续实验将原始数据、命令、硬件与绑核、基线提交、门禁和未达到的验收项写入本轮报告。同步更新 `results/kernel_ledger.md` 和对应架构的论文总表。

按实验主题回填相关的 V1–V8 报告，在原报告末尾加入有日期和来源的后续证据及本轮数据链接，保留原始表格与历史口径。CPU 基线、异步计时、调度策略、适用组、主机快路径、安全审计、厂商对照和系统消融分别对应 V1 至 V8。涉及跨阶段的实验可以为每个相关阶段补一条精确索引。跨轮估计、同轮配对效应及不同硬件结果分别注明测量口径。
