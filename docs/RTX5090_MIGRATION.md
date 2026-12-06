# 在 RTX 5090 上复现 HyKEM V8

## 环境与依赖

在原生 Linux x86-64 上安装支持 RTX 5090 的 NVIDIA 驱动，以及 CUDA Toolkit 12.8 或更新版本。构建目标采用 `CMAKE_CUDA_ARCHITECTURES=120`。如果系统装有多套 Toolkit，使用 `--cuda-compiler` 选择与 `cuobjdump` 一致的一套。`--bootstrap` 安装仓库锁定的 OpenSSL 4.1.0 和 liboqs 0.16.0，并校验源码归档哈希。[CUDA Toolkit 12.8.1 发布说明](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html) · [依赖构建脚本](../scripts/build_dependencies.sh) · [liboqs 0.16.0](https://github.com/open-quantum-safe/liboqs/releases/tag/0.16.0)

原生 CUDA 实验使用仓库内核。出齐六组论文图需要安装支持当前 Toolkit 和 `sm_120` 的 cuPQC-PK SDK。SDK 安装在仓库外，运行器按 `--cupqc-root`、`CUPQC_ROOT`、`CUPQC_SDK_DIR` 的优先级识别。V8 的 sm_89 对照使用官方 0.6.0 归档及 CUDA 12.8.1。[cuPQC 下载](https://developer.nvidia.com/cupqc-download/) · [cuPQC 系统要求](https://docs.nvidia.com/cuda/cupqc/overview/requirements.html) · [构建选项](../CMakeLists.txt)

在仓库根目录准备构建工具与绘图库。以下安装命令适用于 Ubuntu 或 Debian。

```bash
sudo apt-get install build-essential cmake ninja-build perl curl git python3 python3-venv
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi --query-gpu=uuid,name,compute_cap,driver_version --format=csv
nvcc --version
cuobjdump --version
ncu --version
```

## 查看物理核与 GPU

同一物理核只选一个逻辑 CPU。下例使用 `0,2,4,6`，请按目标机的 SOCKET、CORE 和 `taskset` 可用掩码选择。`--core-budgets 2,4,8` 保留主实验的四核，并构造嵌套的 2/4/8 物理核集合。预算消融使用相同发压网格，单独校准各预算的代价表。多 GPU 机器用 `CUDA_VISIBLE_DEVICES` 指定目标卡 UUID。[运行器的亲和性检查](../scripts/run_arch_suite.py)

```bash
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
taskset -pc $$
# 多 GPU 时使用上一步查询到的目标卡 UUID。
# export CUDA_VISIBLE_DEVICES=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

## 打开 Nsight Compute 性能计数器

对于专用实验机，支持旧式模块参数的驱动可用以下方式开放计数器。若模块从 initramfs 加载，先按发行版方式重建 initramfs，再安排重启。R610 起的驱动还可使用 NVIDIA capabilities 方式，模块参数和权限模式需按实际驱动版本核对。[NVIDIA 权限故障排查](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

```bash
printf '%s\n' 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' |
  sudo tee /etc/modprobe.d/hykem-nvidia-profiling.conf
# Ubuntu/Debian 使用 initramfs 加载 NVIDIA 模块时执行：
# sudo update-initramfs -u
sudo reboot
# 重新登录后核对旧式参数：
grep RmProfilingAdminOnly /proc/driver/nvidia/params
```

限制计数器的机器可保持默认权限，先用普通账号完成实验，然后仅以 root 重跑 profiler。使用可信 Toolkit 的绝对路径，保持与普通账号同样的四核及目标 GPU。下面的 profiling 命令假设已完成主实验构建。[NVIDIA 提权方式](https://developer.nvidia.com/ERR_NVGPUCTRPERM#ElevatedPrivileges) · [HyKEM profiler](../scripts/profile_ncu.py)

```bash
NVCC=$(command -v nvcc)
CUDA_BIN=$(dirname "$(readlink -f "$NVCC")")
# 使用与主实验相同的配置。下文全套数据命令会生成此快照。
CLOSED_CONFIG=results/rtx5090/v8_sm120_bench_v1.conf
for GROUP in X25519MLKEM768 SecP256r1MLKEM768 SecP384r1MLKEM1024; do
  sudo env PATH="$CUDA_BIN:/usr/bin:/bin" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    "$PWD/.venv/bin/python" scripts/profile_ncu.py --backend cuda_v2 --group "$GROUP" \
    --batch 128 --events --config "$CLOSED_CONFIG" --bench build-v8-sm120/bench_hybrid_overlap \
    --output "/tmp/hykem-sm120-$GROUP-ncu.md"
done
```

## 一键出论文数据

在配置好普通用户计数器权限后运行。`--require-ncu` 把真实计数器采集纳入验收。普通运行默认保存权限诊断和 CUDA Event 数据。sm_120 命令会从当前显卡和固定核预算重新校准三组代价表。

```bash
. .venv/bin/activate
python scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap \
  --require-ncu --output-dir results/rtx5090 --cost-dir results/rtx5090/models

# 可选预算消融。使用实际存在的八个物理核。
python scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap \
  --require-ncu --core-budgets 2,4,8 \
  --output-dir results/rtx5090-cores --cost-dir results/rtx5090-cores/models
```

运行器执行构建、CTest 和压力重跑、CUDA 静态审计、三组闭合批量、开放到达和 TLS 基准、GPU profiling、正式时序采样与论文出图。保留 `v8_sm120_report.md`、原始 CSV、JSON、模型配置、环境记录与 `figures_sm120/` 下的 PDF、PNG 和 LaTeX 表格。正式时序警报会保留原始结果并让运行器返回失败状态，便于复核。

安装支持 `sm_120` 的 SDK 后可执行以下命令。运行器会在同一四核预算下分别校准两个 GPU 后端，执行七轮 V7/紧凑工作区/cuPQC Event 对照、1/2/4/8 流 Eager 共存、四方开放到达和 TLS 系统消融，以及 0/1/10 ms RTT TLS 实验。完整运行生成 Fig 1–6。RTT 通过每条连接的内存 BIO 定时投递握手记录，无需 root 或网络设备配置。

```bash
export CUPQC_ROOT=/path/to/sm120-compatible-cupqc-sdk
python scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap \
  --require-ncu --output-dir results/rtx5090 --cost-dir results/rtx5090/models
```

如需只重绘而保留原始数据，执行以下命令。可传入同架构的全卸载对照 CSV。

```bash
python scripts/generate_paper_figures.py --arch sm_120 --revision v8 \
  --results-dir results/rtx5090 --out-dir results/rtx5090/figures_sm120

# 根据已采集的配对矩阵单独重绘 Fig 5 和 Fig 6。
python scripts/generate_paper_figures.py --arch sm_120 --revision v8 --v8-only \
  --results-dir results/rtx5090 --out-dir results/rtx5090/figures_sm120
```

CUDA 12.8 的原生 `89;120` 双目标编译和 `sm_120` 静态门禁已通过。RTX 5090 原生 Linux 的实机验证及硬件计数器采样待目标机运行。[sm_89 实测报告](../results/v8_sm89_report.md) · [sm_120 静态审计](../results/v8_sm120_compile_audit.md)
