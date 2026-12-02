# hykem

单机 x86_64 CPU 与 NVIDIA GPU 上的 TLS 1.3 混合密钥协商实验。CPU 原型实现完整的 ECDHE、ML-KEM 和 HKDF 服务端路径，TLS 基准使用 OpenSSL 的 TLS 1.3 内存 BIO 握手。 [RFC 9954](https://www.rfc-editor.org/rfc/rfc9954.html) · [RFC 10024](https://www.rfc-editor.org/rfc/rfc10024.html)

| 组 | TLS NamedGroup | 客户端份额（字节） | 服务端份额（字节） | 共享秘密拼接顺序 |
|---|---|---:|---:|---|
| A | `X25519MLKEM768` | 1216 | 1120 | ML-KEM、ECDHE |
| B | `SecP256r1MLKEM768` | 1249 | 1153 | ECDHE、ML-KEM |
| C | `SecP384r1MLKEM1024` | 1665 | 1665 | ECDHE、ML-KEM |

## 环境与构建

在仓库根目录执行以下命令。Linux 主机需要支持 C++17 的 GCC 或 Clang、CMake 3.22+、Ninja、GNU Make、Perl、`curl`、`taskset` 和 Python 3.11。Ubuntu 或 Debian 可通过以下命令安装工具。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config git perl curl numactl hwloc
conda create --prefix "$PWD/.conda/hykem" python=3.11 pip -y
conda activate "$PWD/.conda/hykem"
python -m pip install -r requirements.txt
bash scripts/build_dependencies.sh
OPENSSL="$PWD/third_party/install/openssl/bin/openssl" bash scripts/gen_test_certs.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build --parallel
```

没有 Conda 时，可用 `python3 -m venv .venv_hykem` 和 `source .venv_hykem/bin/activate`。依赖脚本校验源码归档 SHA-256 并本地编译 OpenSSL 4.1.0 和 liboqs 0.16.0。CMake 优先探测 `third_party/install/`，也接受 `-DOPENSSL_ROOT_DIR=/path/to/openssl` 和 `-Dliboqs_DIR=/path/to/lib/cmake/liboqs`。默认 liboqs 构建启用 `OQS_DIST_BUILD`，并使用自身的密码原语实现。 [OpenSSL 发布列表](https://openssl-library.org/source/) · [liboqs 0.16.0](https://github.com/open-quantum-safe/liboqs/releases/tag/0.16.0)

只构建 CPU 与 TLS 时使用 `-DHYKEM_ENABLE_CUDA=OFF`。CUDA 构建可用 `-DCMAKE_CUDA_ARCHITECTURES=89` 等参数明确目标 GPU 架构。有兼容 SDK 时设置 `CUPQC_ROOT` 为 cuPQC 根目录，CMake 会寻找 `cupqc-pk_static` 并启用 `cupqc_async` 后端及兼容封装。cuPQC-PK 要求 CUDA Toolkit 12.8+，自研 CUDA 后端和传输基准可使用 CUDA 12.6。 [NVIDIA cuPQC 安装指南](https://docs.nvidia.com/cuda/cupqc/introduction/getting_started.html) · [cuPQC 系统要求](https://docs.nvidia.com/cuda/cupqc/overview/requirements.html)

## 测试与基准

```bash
ctest --test-dir build --output-on-failure
python -m pytest -q tests
build/test_diff_backends --full
python scripts/collect_env_snapshot.py --build-dir build
python scripts/run_phase1_bench.py --build-dir build --quick
```

证书脚本默认生成 ECDSA 本地测试 CA 和服务端证书，后续执行重用同一份证书。三个组使用同一套证书和 `TLS_AES_256_GCM_SHA384`。测试覆盖 RFC 份额顺序和长度、FIPS 203 已知答案、两密码库确定性差分、隐式拒绝、证书及主机名验证、TLS exporter 相等和双向应用数据。 [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final)

默认运行 `configs/bench_phase1.yaml` 中的完整网格，使用 `--quick` 缩小规模，两者均保留七轮交错配对。运行器按系统报告的物理核拓扑绑核，并将耗时指标及每次请求的样本写入所选目录。完整 hybrid 服务端包含新鲜 ECDHE 临时密钥和 ML-KEM 随机币、公钥解析与编码、共享秘密拼接及 HKDF。TLS 基准包含双方的完整内存 BIO 握手和证书验证。单原语输入在测量窗口前生成，`include_rng` 标记窗口内随机数成本。

批量是工作线程每次领取的任务数。p50、p95、p99 和 50 ms 超时阈值使用请求开始执行后的服务时延。每请求 CPU 时间由工作线程的 CPU 时钟合计。配对加速比基于全部完成请求的吞吐，服务时延单独按 20 ms p99 上限和超时数评估。混合原型的 `T_k` 测量 HKDF-SHA384 Extract，原型的分项计时截至响应编码，临时对象析构与清零计入外层请求耗时。

`openssl_generic` 与 `openssl_avx2` 通过 `OPENSSL_ia32cap` 固定能力配置，运行器校验并记录实际生效的掩码。`openssl_avx2` 表示保留 AVX2 所需指令及部分相关路径的能力配置。liboqs 独立参考使用其原生运行时分派。

要在有设备访问权限的主机上运行 CUDA 传输基准和内存检查，可执行以下命令。

```bash
mkdir -p results/phase2_gpu
build/bench_gpu_transfer > results/phase2_gpu/transfer.csv
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 build/bench_gpu_transfer --verify
```

CUDA CSV 分别记录 pageable 与 pinned 双槽缓冲的 H2D、空内核事件区间、D2H、墙钟时间、清零成本及显存与页锁定内存分配峰值。传输负载由各组客户端份额推导，使用等长回传和合成字节。`-DHYKEM_TEST_CUDA=ON` 将生命周期检查加入 CTest。同步 cuPQC 接口可用时，调用方负责在最后一次使用后清理接收的共享秘密。

## 阶段一与阶段二运行

本次使用 `.conda/hykem` 中的 Python 3.11，在 WSL2 的 AMD Ryzen 7 9700X 与 NVIDIA GeForce RTX 4070 Ti SUPER 上完成快速验证。CPU-only CTest 通过 4 项，CUDA 构建的 CTest 通过 5 项，另通过 100,000 例 OpenSSL/liboqs 差分测试。 [环境快照](results/env_snapshot.json)

快速基准覆盖全部 3 组、1/2 个工作线程和批量 1/8。1,764 条运行记录全部满足配置的服务时延阈值，最大单轮 p99 为 3.72 ms，超时数为 0。下面是单线程、批量 1 的内存 BIO 握手结果，吞吐为七轮均值。 [阶段一汇总](results/phase1_baseline/summary.md) · [置信区间](results/phase1_baseline/confidence_intervals.json) · [分项耗时图](results/phase1_baseline/stage_breakdown.png)

| 组 | OpenSSL 通用（次/秒） | OpenSSL AVX2 配置（次/秒） |
|---|---:|---:|
| `X25519MLKEM768` | 2,114 | 2,306 |
| `SecP256r1MLKEM768` | 2,213 | 2,351 |
| `SecP384r1MLKEM1024` | 470 | 486 |

完整混合服务端的 OpenSSL 配对吞吐比介于 0.980× 至 1.102×，12 个配置中有 2 个的 95% 置信区间下界大于 1。完整 ML-KEM 交换的 OpenSSL 配对结果未观察到稳定正加速。OpenSSL 4.1.0 的 x86 ML-KEM 没有专用 AVX2 路径，liboqs 0.16.0 的 x86 多版本构建另行提供 AVX2 分派参考。 [OpenSSL 4.1.0 ML-KEM 构建配置](https://github.com/openssl/openssl/blob/openssl-4.1.0/crypto/ml_kem/build.info) · [liboqs 0.16.0 ML-KEM 分派](https://github.com/open-quantum-safe/liboqs/blob/0.16.0/src/kem/ml_kem/kem_ml_kem_768.c)

CUDA 归档含 36 个配置，生命周期测试读回并验证了主机和设备缓冲的清零。当前 WSL2 的 Compute Sanitizer 无法初始化 WDDM 调试接口，cuPQC SDK 在本机缺失。原生 Linux 性能复测、CUDA 内存检查与 cuPQC 封装接口验证仍需相应环境。 [阶段二传输记录](results/phase2_gpu/transfer.csv)

## Group A V1 同批重叠

```bash
cmake -S . -B build-v1 -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build-v1 --parallel
ctest --test-dir build-v1 --output-on-failure
cpus=$(awk '$1 == "cpu_affinity" {print $2}' configs/bench_v1.conf)
taskset -c "$cpus" build-v1/bench_hybrid_overlap --output results/overlap.csv
python3 scripts/profile_ncu.py --bench build-v1/bench_hybrid_overlap \
    --batch 16 --batch 64 --batch 128 --output results/ncu.md
```

`cuda_baseline` 是默认 GPU 实现。使用兼容的 CUDA Toolkit 和 `-DCUPQC_ROOT=/path/to/sdk` 构建后，可以选用 `--backend cupqc_async`，或用 `--compare cupqc_async` 在同轮比较两种实现。RTX 5090 构建使用支持 Blackwell 的 CUDA Toolkit 和 `-DCMAKE_CUDA_ARCHITECTURES=120`。CPU 绑核配置见 [bench_v1.conf](configs/bench_v1.conf)。优化及复测流程见 [HyKEM kernel 优化技能](.agent/skills/hykem-kernel-opt/SKILL.md)，实测见 [sm_89 报告](results/v1_sm89_report.md)。

## Group A V2

```bash
cmake -S . -B build-v2 -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build-v2 --parallel
ctest --test-dir build-v2 --output-on-failure
taskset -c 0,2,4,6 build-v2/bench_hybrid_overlap --backend cuda_v2 \
    --output results/v2_sm89_overlap.csv
python3 scripts/profile_ncu.py --bench build-v2/bench_hybrid_overlap --backend cuda_v2 \
    --batch 1 --batch 16 --batch 64 --batch 128 --events --output results/v2_sm89_ncu.md
```

`cuda_v2` 使用紧凑 SoA、warp Keccak、融合采样和 shared-memory NTT。V1 对照仍可以通过 `--backend cuda_baseline` 运行。将 `--compare cuda_v2` 加到 V1 命令可在同轮对照。布局消融使用 `--backend cuda_v2_soa --compare cuda_v2_aosoa`。冻结矩阵、性能和诊断结果见 [V2 报告](results/v2_sm89_report.md) 与 [kernel ledger](results/kernel_ledger.md)。

## Group A V3

```bash
cmake -S . -B build-v3 -DCMAKE_CUDA_ARCHITECTURES=89 -DHYKEM_TEST_CUDA=ON
cmake --build build-v3 --parallel
ctest --test-dir build-v3 --output-on-failure
taskset -c 0,2,4,6 build-v3/bench_hybrid_overlap --backend cuda_v2 \
    --output results/v3_sm89_overlap.csv
python3 scripts/calibrate_v3_costs.py --arch sm_89 --input results/v3_sm89_overlap.csv \
    --output configs/cost_model_sm89.yaml
taskset -c 0,2,4,6 build-v3/bench_open_loop --output results/v3_sm89_open_loop.csv
```

开放到达使用 [bench_open_loop.conf](configs/bench_open_loop.conf) 控制速率、SLA 和调度参数。调用方可通过 `--model` 载入与 GPU 架构匹配的新代价表，也可通过 `--trace FILE` 导出逐请求计划到达、实收、派发和完成时间。Group A 多连接 BIO 可使用服务端异步 KEM Provider，调度器由同一协调线程推进。 [V3 报告](results/v3_sm89_report.md)
