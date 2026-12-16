# HyKEM V11

HyKEM 是面向单机 x86-64 CPU 与 NVIDIA GPU 的 TLS 1.3 混合密钥协商实验原型。三组均支持纯 CPU 和正向拆分（CPU ECDHE + GPU ML-KEM）。Group A 还支持反向拆分（GPU X25519 + CPU ML-KEM）、双向自适应调度和可选 Intel IFMA 八路 CPU 对照。

[论文 Word](面向高并发服务的TLS%201.3混合密钥协商异构加速.docx) · [论文 PDF](面向高并发服务的TLS%201.3混合密钥协商异构加速.pdf) · [V11 报告](results/v11_sm89_report.md) · [原始数据与复现命令](results/v11_sm89/README.md) · [V10 对照实验](results/v10_sm89_report.md) · [论文数据总表](results/PAPER_SUMMARY_SM89.md) · [开发日志](results/kernel_ledger.md)

## V11 实测边界

以下结论限定在 Ryzen 7 9700X、RTX 4070 Ti SUPER、WSL2 和 Group A。各指标来自同轮对照。

- **过载。** 开放到达默认保留 FIFO。可通过 `--early-shed` 剪去余量不足的请求，`--slack-routing` 为 GPU 选择有足够预算的同组请求。四核 10 s Load-Shift 72k/s 下，同时开启两项后，自适应按期吞吐从 16.90k/s 增至 70.11k/s，配对 4.155× [4.137, 4.184]。按期率为 97.33%，七轮均未达到 99% 门槛。Steady 和 Burst 没有同等提升。[长窗实验](results/v11_sm89/hol_summary.csv)
- **核预算。** 在各核数内部，五路均达标且逐轮吞吐匹配时，Burst 反向拆分相对普通 CPU 的每有效请求核时在 1、2、4 核下分别节省 12.1%、16.8%、17.8%。同档 MB8 节省更多。完整 TLS 没有稳定的 GPU 吞吐优势。[核时配对](results/v11_sm89/budget_common.csv) · [握手](results/v11_sm89/tls_summary.csv)
- **测量稳定性。** B=128 反向核在空闲后出现低频慢批。固定额外预热 1,024 批后，强制空闲实验的七轮核均值为 319.0–326.4 µs。预热只用于稳态测量，默认闭合基准不新增开销。[诊断数据](results/v11_sm89/warm1024/jitter_rounds.csv)
- **回归。** [默认构建 15/15](results/v11_sm89/default_ctest.log)，[cuPQC + IFMA 18/18](results/v11_sm89/final_ctest.log)。[ML-KEM 审计](results/v11_sm89/audit.md)和 [X25519 资源](results/v11_sm89/x25519_resources.csv)均未见栈和局部内存溢出。V11 未修改密码算术内核。

按 [V10 依赖与构建说明](results/v10_sm89/README.md) 启用可选库，再按 [V11 复现实验](results/v11_sm89/README.md) 顺序执行。只核验归档 CSV 可在仓库根目录运行以下命令。

```bash
python3 scripts/report_v11.py --budget
python3 scripts/diagnose_v11_jitter.py --summarize-only
python3 scripts/diagnose_v11_jitter.py --directory results/v11_sm89/warm1024 --warmup-iters 1024 --summarize-only
```

## 协议与运行路径

| 组 | RFC 10024 NamedGroup | 客户端份额 | 服务端份额 | 共享秘密拼接 |
|---|---|---:|---:|---|
| A | `X25519MLKEM768` | 1,216 B | 1,120 B | ML-KEM ‖ ECDHE |
| B | `SecP256r1MLKEM768` | 1,249 B | 1,153 B | ECDHE ‖ ML-KEM |
| C | `SecP384r1MLKEM1024` | 1,665 B | 1,665 B | ECDHE ‖ ML-KEM |

表内长度为 TLS key share 载荷。相同协商组的 CPU、自研 CUDA 和 cuPQC 路径使用相同线格式。三组完整握手使用固定测试证书与 `TLS_AES_256_GCM_SHA384`，验证证书和主机名、双向 exporter 及应用数据。 [RFC 10024，§4](https://www.rfc-editor.org/rfc/rfc10024.html#section-4) · [FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) · [TLS 基准](benchmarks/bench_tls_handshake.cu)

- **自研 ML-KEM。** `cuda_v2` 的 Compact SoA 分四阶段执行 warp Keccak 哈希、融合矩阵生成与拒绝采样、融合噪声采样与公钥解码、共享内存 NTT/乘加/INTT 与编码。ML-KEM-768/1024 每请求全局工作区分别为 5,504/9,344 B，比 cuPQC 0.6.0 少 17.3%/13.1%。生产内核峰值为 40 REG/thread，`STACK=0`、`LOCAL=0`。A/B 小桶的孤立 GPU 核较快。cuPQC 在三组 B=128 的孤立核上更快，本次八流测量也未证实自研吞吐优势。 [CUDA 实现](src/gpu/mlkem_cuda_v2.cu) · [资源审计](results/v8_sm89_constant_time_audit.md) · [V8 对照](results/v8_sm89_report.md)
- **批处理与调度。** 两个 pinned host/device 槽位交错推进，CUDA Graph 按 `1,4,8,16,32,64,128` 桶捕获。每批先验 FIPS 203 公钥模数，上传当次新鲜的每请求 32 B 随机币，再回放 Graph。完成按 batch ID 和 generation ID 校验。最后一次消费后清理秘密与 scratch，复用前等待设备清零。SLA 调度器依据公开组别、队列、等待时间、槽位与离线代价表选择批量或 CPU 快路径。 [GPU 批量 ABI](include/hykem/gpu_backend.hpp) · [调度器](src/scheduler/hybrid_scheduler.cpp) · [评测契约](.agent/skills/hykem-kernel-opt/SKILL.md)
- **完整异步 TLS。** OpenSSL 4.1.0 的服务端 KEYMGMT/KEM Provider 把三组封装交给同一个调度器。四个 BIO worker 各持有自己的 OpenSSL ASYNC job，通过就绪队列按完成通知恢复。原生 OpenSSL 执行客户端、证书、签名与 TLS 记录协议。RTT 实验按连接为 BIO 握手飞行注入延迟。 [Provider](src/tls/async_kem_provider.cpp) · [BIO 驱动](src/tls/tls_bio.cpp) · [V5 主机侧验证](results/v5_sm89_report.md)
- **同口径 NVIDIA 对照。** `cupqc_async` 使用 cuPQC-PK 0.6.0，与自研路径共用模数检查、新鲜随机输入、槽位、Graph 和清理。系统消融中的 `raw_cupqc_fixed` / `raw_cupqc_tls` 采用单 Eager 槽、固定 16 请求或 250 µs 等待，串行执行 GPU ML-KEM 与 CPU ECDHE/HKDF。Group B 在 128 并发完整握手中，加上 HyKEM 后同库吞吐为裸对照的 1.260×，p99 加速为 1.426×。该对照测量整套系统机制的贡献。 [V7 后端对比](results/v7_sm89_report.md) · [V8 系统消融](results/v8_sm89_report.md)
- **独立全卸载分支。** `exp/gpu-full-offload` 的 `9b20f74` 同时把 X25519 与 ML-KEM-768 放入 GPU Graph 的两个分支。该分支的 Group A 闭合对照在 B=64、128 的 p50 和吞吐均领先同轮 CPU 和拆分 Graph，B≤32 时 CPU 占优。最高达标的开放到达档位均未实际使用全卸载 GPU，主线采用拆分卸载。 [全卸载二期报告与原始数据](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_report.md)

**V9 路由边界（Group A）。** 短批量及紧 SLA 优先纯 CPU。正向拆分沿用三组的 GPU ML-KEM 批处理。反向拆分面向已凑齐且预算充足的 Group A 大批，同轮闭合对 CPU 的交叉点为 B=64。正式反向 TLS 四档的 GPU 份额均为 0.0%，测得的是 CPU 回退表现。 [V9 路由和原始数据](results/v9_sm89_report.md)

## 安全与可信度

| 门禁 | V8 sm_89 归档结果 |
|---|---|
| CUDA/cuPQC CTest | 13/13。覆盖三组 OpenSSL/liboqs 差分、冻结桶与 3/17/65 尾批、毒化输出、过期 generation、100 次新鲜 Graph 回放、槽位清理及完整 TLS。 [日志](results/v8_sm89_ctest.log) |
| 调度器与 TLS 压力回归 | 20/20。 [日志](results/v8_sm89_stress_ctest.log) |
| 正式 dudect | 12 个面板各 200,000 样本，Welch `max |t| = 2.938`，门槛为 4.5，无持续发散。 [JSON](results/v8_dudect_sm89.json) · [CSV](results/v8_dudect_sm89.csv) |
| 静态 PTX/SASS | 24 个目标变体的 STACK、LOCAL、LDL/STL 均为零。16 个 V7 对照变体在同 Toolkit 下的 SASS 逐字节一致。 [sm_89 审计](results/v8_sm89_constant_time_audit.md) · [sm_120 编译审计](results/v8_sm120_compile_audit.md) |

V9 主线在相同四物理核上通过 Release CUDA/cuPQC 构建和 16/16 CTest，新增反向原语、调度和完整异步 TLS 门禁。 [三期回归记录](results/exp_reverse_split/tier4_v3_tls_ctest.log) · [主线合并记录](results/kernel_ledger.md#2026-12-12--v9-里程碑)

未检出统计显著时序差异不等于形式化侧信道证明。静态审计覆盖自研核与 cuPQC 开源适配层，闭源库内部和共租户侧信道在审计范围之外。归档环境为 WSL2 上的 RTX 4070 Ti SUPER。NCU 因 `ERR_NVGPUCTRPERM` 回退 CUDA Event。 [环境快照](results/v8_sm89_env.json) · [NCU 记录](results/v8_sm89_ncu.md)

## 快速复现 sm_89

使用支持 C++17 的主机编译器、CMake 3.22+、Ninja、Make、Perl、`taskset` 和 Python 3.11。V8 的 cuPQC 对照固定 CUDA Toolkit 12.8.1、OpenSSL 4.1.0、liboqs 0.16.0 和 cuPQC-PK 0.6.0。OpenSSL/liboqs 脚本校验源码归档哈希。SDK 解压到仓库外，`CUPQC_ROOT` 指向包含 `include/cupqc/pk.hpp` 和 `lib/libcupqc-pk.a` 的安装根。 [依赖脚本](scripts/build_dependencies.sh) · [NVIDIA SDK 下载](https://developer.nvidia.com/cupqc-download/) · [NVIDIA 系统要求](https://docs.nvidia.com/cuda/cupqc/overview/requirements.html)

在仓库根目录任选一种 Python 环境。

```bash
# 使用已有的 Conda 环境，首次创建可运行
# conda create --prefix "$PWD/.conda/hykem" python=3.11 pip -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PWD/.conda/hykem"

# 或使用 Python 3.11 的 venv
# python3.11 -m venv .venv_hykem
# source .venv_hykem/bin/activate

python -m pip install -r requirements.txt
```

使用 `lscpu -e=CPU,CORE,SOCKET,ONLINE` 核对四个不同物理核。归档主实验固定 `0,2,4,6`，两核消融使用 `0,2`。若编号不同，在同一实验的所有处理组使用相同的物理核集合。 [闭合批量配置](configs/bench_v1.conf) · [开放到达配置](configs/bench_open_loop.conf)

```bash
export CUDA_ROOT=/path/to/cuda-12.8.1
export CUPQC_ROOT=/path/to/cupqc-sdk-0.6.0-x86_64
export PATH="$CUDA_ROOT/bin:$PATH"

bash scripts/build_dependencies.sh all
OPENSSL="$PWD/third_party/install/openssl/bin/openssl" bash scripts/gen_test_certs.sh
cmake -S . -B build-ae-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DPython3_EXECUTABLE="$(command -v python)" \
  -DHYKEM_TEST_CUDA=ON -DHYKEM_HAVE_CUPQC=ON -DCUPQC_ROOT="$CUPQC_ROOT"
cmake --build build-ae-sm89 --parallel
taskset -c 0,2,4,6 ctest --test-dir build-ae-sm89 --output-on-failure

python scripts/run_arch_suite.py --arch sm_89 --cpus 0,2,4,6 --bootstrap \
  --cuda-compiler "$CUDA_ROOT/bin/nvcc" --cupqc-root "$CUPQC_ROOT" \
  --output-dir results/ae_sm89 --cost-dir results/ae_sm89/models
```

一键套件重跑门禁、正式 dudect、三组代价校准、闭合批量、开放到达、完整 TLS、cuPQC 对照、多流与 RTT 实验，并生成图表。默认尝试 NCU 并记录计数器不可用的原因。可用 `--skip-ncu` 仅采 CUDA Event。CPU-only 构建使用 `-DHYKEM_ENABLE_CUDA=OFF`。无 cuPQC 的 CUDA 构建使用 `-DHYKEM_HAVE_CUPQC=OFF -DCUPQC_ROOT=`，可运行自研后端与生成 Fig 1–4。 [运行器](scripts/run_arch_suite.py) · [原始 V8 命令](results/v8_sm89_runs.log)

### RTX 5090 原生 Linux 入口

在目标机核对物理核，配置 NCU 权限后使用 `--arch sm_120 --require-ncu` 重新校准。归档已经验证 CUDA 12.8 的自研双架构 `89;120` 编译和 `sm_120` 静态审计。Fig 5–6 的 5090 实机对照需要支持 `sm_120` 且通过 CTest 的 cuPQC-PK SDK。本归档的 0.6.0 对照在 `sm_89` 实测。 [RTX 5090 迁移手册](docs/RTX5090_MIGRATION.md) · [NVIDIA SDK 架构要求](https://docs.nvidia.com/cuda/cupqc/overview/requirements.html)

## 论文图表与原始数据

| 版本 | 结果入口 | 原始数据 |
|---|---|---|
| V1–V8 | [历史版本索引](results/PAPER_SUMMARY_SM89.md#按版本追溯) · [V8 完整归档](results/v8_sm89_report.md) | Fig 1–6 及下表所列 CSV |
| V9 | [标量与 AVX2、五档闭合、开放到达与 TLS](results/v9_sm89_report.md) | [标量](results/exp_reverse_split/tier1_scalar_cpu.csv) · [闭合](results/exp_reverse_split/tier4_v2_closed_overlap.csv) · [开放](results/exp_reverse_split/tier4_v2_open_loop.csv) · [完整 TLS](results/exp_reverse_split/tier4_v3_tls_handshake.csv) |
| V10 | [强 CPU、双向调度与独立 TLS 服务端](results/v10_sm89_report.md) | [实验目录](results/v10_sm89/README.md) · [配对区间](results/v10_sm89/paired.csv) |
| V11 | [防队头阻塞、核预算与频率诊断](results/v11_sm89_report.md) | [数据字典](results/v11_sm89/README.md) · [保护策略](results/v11_sm89/hol_paired.csv) · [开放到达](results/v11_sm89/budget_limits.csv) · [完整 TLS](results/v11_sm89/tls_paired.csv) · [预热](results/v11_sm89/warm1024/jitter_paired.csv) |

Fig 1–4 使用 V6 三组归档，Fig 5–6 使用 V8 配对归档，Fig 7–8 使用 V9 的 Group A 归档。各图提供矢量 PDF、高分辨率 PNG 与对应的 LaTeX 数表，LaTeX 导言区使用 `booktabs`。 [绘图程序](scripts/generate_paper_figures.py) · [论文数据总表](results/PAPER_SUMMARY_SM89.md)

| 图 | 内容 | 归档文件 | 直接输入 |
|---|---|---|---|
| 1 | 主机阶段及 GPU 四阶段耗时 | [PDF](results/figures_sm89/fig1_stage_breakdown.pdf) · [PNG](results/figures_sm89/fig1_stage_breakdown.png) · [TeX](results/figures_sm89/fig1_stage_breakdown.tex) | [闭合批量](results/v6_sm89_groups_overlap.csv) · [A Event](results/v6_sm89_group_a_ncu_events.csv) · [B Event](results/v6_sm89_group_b_ncu_events.csv) · [C Event](results/v6_sm89_group_c_ncu_events.csv) |
| 2 | 闭合批量配对加速及 95% CI，叠加独立分支 | [PDF](results/figures_sm89/fig2_closed_speedup.pdf) · [PNG](results/figures_sm89/fig2_closed_speedup.png) · [TeX](results/figures_sm89/fig2_closed_speedup.tex) | [V6 闭合批量](results/v6_sm89_groups_overlap.csv) · [全卸载二期闭合批量](https://github.com/pure-wei/hykem/blob/9b20f742f550fc087abb6ef5f29cd63fa24241de/results/exp_full_gpu_v2_sm89_overlap.csv) |
| 3 | 三种开放到达、SLA 与 B 组重校准 | [PDF](results/figures_sm89/fig3_open_loop.pdf) · [PNG](results/figures_sm89/fig3_open_loop.png) · [TeX](results/figures_sm89/fig3_open_loop.tex) | [V6 开放到达](results/v6_sm89_open_loop.csv) |
| 4 | 三组完整 TLS，64/128/256 并发 | [PDF](results/figures_sm89/fig4_tls_handshakes.pdf) · [PNG](results/figures_sm89/fig4_tls_handshakes.png) · [TeX](results/figures_sm89/fig4_tls_handshakes.tex) | [V6 TLS](results/v6_sm89_tls_handshake.csv) |
| 5 | Compact SoA 与 cuPQC 的 Event、资源与三方端到端 | [PDF](results/figures_sm89/fig5_cupqc_comparison.pdf) · [PNG](results/figures_sm89/fig5_cupqc_comparison.png) · [TeX](results/figures_sm89/fig5_cupqc_comparison.tex) | [Event/工作区](results/v8_sm89_cupqc_events.csv) · [闭合](results/v8_sm89_cupqc_overlap.csv) · [开放](results/v8_sm89_cupqc_open_loop.csv) · [TLS](results/v8_sm89_cupqc_tls.csv) · [多流](results/v8_sm89_gpu_colocation.csv) |
| 6 | 裸 cuPQC 系统消融、多流与 0/1/10 ms RTT | [PDF](results/figures_sm89/fig6_system_stack_and_rtt.pdf) · [PNG](results/figures_sm89/fig6_system_stack_and_rtt.png) · [TeX](results/figures_sm89/fig6_system_stack_and_rtt.tex) | [四方开放](results/v8_sm89_system_open_loop.csv) · [四方 TLS](results/v8_sm89_system_tls.csv) · [多流](results/v8_sm89_gpu_colocation.csv) · [RTT](results/v8_sm89_tls_rtt.csv) |
| 7 | 标量/AVX2 阶段占比与五档闭合对照 | [PDF](results/figures_sm89/fig7_v9_scalar_avx2_reverse_split.pdf) · [PNG](results/figures_sm89/fig7_v9_scalar_avx2_reverse_split.png) · [V9 TeX](results/tables/table_v9_ablation.tex) | [标量](results/exp_reverse_split/tier1_scalar_cpu.csv) · [同测次 AVX2](results/exp_reverse_split/tier4_closed_overlap.csv) · [闭合](results/exp_reverse_split/tier4_v2_closed_overlap.csv) · [独立全卸载](results/exp_reverse_split/tier5_full_offload.csv) |
| 8 | 5 ms 开放到达与 128 并发 TLS 的 Amdahl 边界 | [PDF](results/figures_sm89/fig8_v9_open_loop_5ms_and_tls.pdf) · [PNG](results/figures_sm89/fig8_v9_open_loop_5ms_and_tls.png) · [V9 TeX](results/tables/table_v9_ablation.tex) | [开放](results/exp_reverse_split/tier4_v2_open_loop.csv) · [完整 TLS](results/exp_reverse_split/tier4_v3_tls_handshake.csv) · [闭合批加速](results/exp_reverse_split/tier4_v2_closed_overlap.csv) |

从仓库根目录重绘 V9 的 Fig 7–8 和论文数表。指定 `--out-dir` 时，数表写到该目录旁的 `tables/`。

```bash
python3 scripts/generate_paper_figures.py --arch sm_89 --revision v9
```

只重绘 Fig 1–6 时，使用同一个新输出目录分别选择 V6 和 V8 输入。归档 Fig 2 通过 `--full-offload-csv` 叠加全卸载分支相对同轮 CPU 的加速比。 [绘图参数](scripts/generate_paper_figures.py)

```bash
git cat-file -e 9b20f74^{commit} || git fetch origin exp/gpu-full-offload
mkdir -p results/ae_sm89
git show 9b20f74:results/exp_full_gpu_v2_sm89_overlap.csv > results/ae_sm89/full_offload.csv
python scripts/generate_paper_figures.py --arch sm_89 --revision v6 \
  --results-dir results --out-dir results/ae_sm89/figures_sm89 \
  --full-offload-csv results/ae_sm89/full_offload.csv
python scripts/generate_paper_figures.py --arch sm_89 --revision v8 --v8-only \
  --results-dir results --out-dir results/ae_sm89/figures_sm89
```
