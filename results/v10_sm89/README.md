# V10 对照组复现

本目录为 RTX 4070 Ti SUPER、Ryzen 7 9700X、WSL2 单机的一次顺序实验。默认读已归档 CSV，不需要 GPU。仓库根目录运行以下命令会校验每个配对单元的轮次、请求计数、亲和性和 TLS 完成情况，重新生成统计表与图。Python 依赖为 NumPy 和 Matplotlib。

```bash
python3 scripts/report_v10.py
python3 scripts/plot_v10.py
```

## 原始数据的比较范围

| 文件 | 实验单位及对照 |
|---|---|
| `closed.csv` | Group A，7 桶 × 5 路 × 7 轮 × 64 批。两路 MB8 和三路传统对照在同一轮轮转 |
| `closed_recheck.csv` | B=128 原样独立复跑，单列，未替换初测 |
| `scalar.csv`、`full.csv` | 两个已有 worktree 的独立测次。全卸载只与同文件的 CPU 和正向作配对统计 |
| `cal_*.csv`、`*.yaml` | A/B 的 cuPQC 独立校准。A 的正向、反向用初测闭合表。校准文件不重复计入研究样本 |
| `stack_*.csv`、`tls_stack_*.csv` | 两组、六路，固定后端 cuPQC。开放到达每档 120 ms。TLS 每轮 512 次完整握手 |
| `long_*.csv` | Group A 三路专项，每负载每路 2 s 预热，7 轮 × 10 s，5 ms SLA |
| `tls_rtt_*.csv` | Group A，每轮 1024 条，5 档并发、3 档模拟 RTT、7 路。前缀分箱按派发时的请求数加权 |
| `tcp.csv` | 两进程本机回环。每档丢弃一轮预热，再轮转 7 轮。每轮 1024 条，客户端统计建连至应用响应验证完成 |
| `adaptive_*.csv` | Group A 四路，每个发压点预热 120 ms，正式每轮 120 ms。紧 SLA 共用同发压预热。每行 CPU、正向、反向派发数之和不含派发前即过期的请求 |
| `diagnostic_shift.csv` | 四路单轮 10 s 诊断。按计划到达时间归入低、高、低三段。inside_reserve 表示派发时剩余预算已不超过 1 ms。只核对失败分布，不进入七轮配对 |
| `controls.csv` | 每个测次、条件和路径的 7 轮中位数，含未过 SLA 的轮次。空格表示不适用。吞吐单位为请求或握手每秒，时间为 µs |
| `paired.csv` | 相同文件、条件、轮次的比值中位数和 95% bootstrap 区间。吞吐为候选/参考，延迟与每到达请求核时为参考/候选，均以大于 1 表示改善 |
| `boundaries.csv` | 四路扫描中最高 7/7 达标发压及所有发压点的通过轮数。空项表示无合格档，存在非单调性时保留原始结果 |
| `controls.pdf`、`controls.png` | 由汇总表重绘的六面板图 |

V10 对照复现要求具备 AVX-512 IFMA、BW、VL、DQ 的处理器。MB8 仅在启用可选库时构建。TLS 与开放到达沿用原有 OpenSSL X25519 和 liboqs AVX2，MB8 的结论限定在闭合批量。TLS 固定策略忽略规划预算，早期 `tls_stack` 的固定策略行保留当时打印的 5000 µs 配置值，新版在这些行打印 0。计时策略相同。

## 从源码复跑

先按[主仓库说明](../../README.md)准备 OpenSSL 4.1.0、liboqs 0.16.0、固定测试证书、CUDA 和 cuPQC-PK 0.6.0。主测与标量对照使用 CUDA 12.8.1，全卸载独立旧构建使用 CUDA 12.6。设置 `CUPQC_ROOT`、`CUDA_HOME` 和 `FULL_CUDA_HOME`。在仓库根目录运行，外部源码与静态库均留在忽略目录。

```bash
git clone --depth 1 --branch v2.4.0 https://github.com/intel/cryptography-primitives.git third_party/src/intel-v10
test "$(git -C third_party/src/intel-v10 rev-parse HEAD)" = d9ac7a1dbe2276fd69bb637f23288858a03fbb8b
mb="$PWD/third_party/src/intel-v10/sources/ippcp/crypto_mb"
ssl="$PWD/third_party/install/openssl"
cmake -S "$mb" -B third_party/build/mbx -DMERGED_BLD=off -DMBX_PLATFORM_LIST=k1 -DARCH=intel64 \
  -DOPENSSL_ROOT_DIR="$ssl" -DOPENSSL_INCLUDE_DIR="$ssl/include" -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/build/mbx --target crypto_mb_s_k1 -j 8
cmake -S . -B build-v10 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DHYKEM_TEST_CUDA=ON -DHYKEM_HAVE_CUPQC=ON \
  -DCUPQC_ROOT="$CUPQC_ROOT" -DHYKEM_MBX_INCLUDE="$mb/include" \
  -DHYKEM_MBX_ARCHIVE="$PWD/third_party/build/mbx/bin/libcrypto_mb_s_k1.a"
cmake --build build-v10 -j 8
```

若已有以下两个历史构建，直接用 `SCALAR_BUILD`、`FULL_BUILD` 指定目录。没有时，在新的相邻目录复现以下两个提交，先确保本地已获取相应分支。

```bash
git worktree add --detach ../hykem-reverse-split 16bd3eb
git worktree add --detach ../hykem-full-offload 9b20f74
generic="$PWD/../hykem-reverse-split/build-liboqs-scalar"
cmake -S third_party/src/liboqs-0.16.0 -B "$generic" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$generic/install" -DCMAKE_INSTALL_LIBDIR=lib -DOQS_BUILD_ONLY_LIB=ON \
  -DOQS_DIST_BUILD=OFF -DOQS_OPT_TARGET=generic -DOQS_USE_OPENSSL=OFF \
  '-DOQS_MINIMAL_BUILD=KEM_ml_kem_512;KEM_ml_kem_768;KEM_ml_kem_1024'
cmake --build "$generic" --target install -j 8
cmake -S ../hykem-reverse-split -B ../hykem-reverse-split/build-scalar -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DOPENSSL_ROOT_DIR="$ssl" -Dliboqs_DIR="$generic/install/lib/cmake/liboqs" -DCUPQC_ROOT=
cmake --build ../hykem-reverse-split/build-scalar --target bench_hybrid_overlap test_diff_backends -j 8
cmake -S ../hykem-full-offload -B ../hykem-full-offload/build-full -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$FULL_CUDA_HOME/bin/nvcc" -DHYKEM_TEST_CUDA=ON \
  -DOPENSSL_ROOT_DIR="$ssl" -Dliboqs_DIR="$PWD/third_party/install/liboqs/lib/cmake/liboqs" -DCUPQC_ROOT=
cmake --build ../hykem-full-offload/build-full -j 8
```

确认 0、2、4、6 属于四个可用物理核。下列脚本依次跑正确性门禁、五组实验和统计绘图。默认结果目录为 `results/v10_sm89_replay`，已有 CSV 时拒绝覆盖。长测四点的计时窗口合计 864 s，另计初始化、结果处理及其他实验。

```bash
bash scripts/run_v10.sh
```

## 论文表 6 的六路 TCP 补测

原 `tcp.csv` 四路结果保留。论文表 6 单用 [tcp_external.csv](tcp_external.csv)，不混合两次测量。只复核 84 条记录、12 个条件和 90 个配对区间时，运行 `python3 scripts/report_v10.py --external`。吞吐比取候选/参考，延迟比取参考/候选。表中绝对值是逐轮中位数，配对比值由同一轮两路相除后再取中位数。

在已有 V10 主构建、证书和代价表的同一台机器复跑。需要 CMake、Ninja、C++17、Git 和能访问 GitHub 的网络。脚本按提交号单独构建服务端，依赖留在忽略目录 `third_party/`。下列命令使用新的临时目录，保留原始记录。

```bash
set -e
bash scripts/build_v10_external.sh
cmake --build build-v10 --parallel 6
taskset -c 0,2,4,6 ctest --test-dir build-v10 --output-on-failure
out=$(mktemp -d)
cp results/v10_sm89/{cuda_v2,reverse_split}.yaml "$out/"
taskset -c 0,2,4,6 python3 scripts/run_v10_tcp.py --external --directory "$out" \
    --concurrency 128 512 --rounds 7 --connections 1024
python3 scripts/report_v10.py --external --directory "$out"
echo "$out"
```

- [BoringSSL](https://github.com/google/boringssl/tree/baf9b7195fd3dd7550003659fb036d5d56a16af7) 和 [AWS-LC](https://github.com/aws/aws-lc/tree/f99c2bf7b0e1367a76aabb60488e176df34826dc) 各自静态链接为独立服务端。同一份 TCP 驱动、CPU 工作池、证书、OpenSSL 4.1.0 客户端。全握手，禁用会话恢复。两端检查 TLS 1.3、X25519MLKEM768 和 TLS_AES_256_GCM_SHA384。客户端验链及主机名，双方用 exporter 导出密钥做双向 HMAC 校验。外部库使用自身的 TLS、随机源和密码实现，比较单位是完整连接。
- 两个进程各有两个固定核。客户端按窗口统计，起点在新建 TCP 连接之前，终点在验证服务端应用响应之后。每档每路先预热一个窗口，再按轮轮转六路。各轮重启进程，启动时间在计时外。强制反向的每条请求均发往 GPU，默认反向允许回退。
- [文献数据与可比范围](../../reports/hykem_external_comparisons.md) 与同机补测分列。
