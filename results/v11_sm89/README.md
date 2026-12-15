# V11 复现与数据字典

仓库根目录为工作目录。使用 [V10 主构建依赖和固定证书](../v10_sm89/README.md)，需启用 CUDA、cuPQC 和 Intel crypto_mb 的 IFMA 对照。提交起点为 `4212fcc`。保持原始 `configs/bench_v1.conf` 和 `configs/bench_open_loop.conf` 不变。实测脚本仅操作指定目录，复跑请使用新目录。CPU 列表需核实为互不重叠的物理核。

## 队头阻塞

```bash
set -e
export BUILD=build-v10
d=results/v11_sm89_replay
mkdir -p "$d"
cmake --build "$BUILD" --parallel 6
taskset -c 0,2,4,6 ctest --test-dir "$BUILD" --output-on-failure
bash scripts/run_v11_hol.sh "$d"
python3 scripts/report_v11.py --directory "$d"
```

`bench_open_loop --hol-pairs --reverse-model FILE` 轮转六路，每个处理预热一次，再同轮复用相同计划轨迹。普通运行可用 `--early-shed`、`--slack-routing` 或配置项 `early_shed 1`、`slack_routing 1` 独立开启。默认均关闭。固定批对照不启用剪枝或余量选批。CPU 对照只适用剪枝。可与 `--adaptive` 同用。

- `hol_场景_到达率.conf` 从 V10 同名长窗口配置复制，仅补充 `shed_cpu_factor 6`。标定表使用 [正向](../v10_sm89/cuda_v2.yaml) 与 [反向](../v10_sm89/reverse_split.yaml)。V10 两表的 B=1 CPU p95 同为 49.949 μs，且大于该行 CPU 阶段和。门槛为二者较大值乘安全系数。系数默认 1，本实验在途 CPU 上限 16、四核、每工作项至多 2 条，按 16/4 + 2 预留，阈值为 299.694 μs。属于服务估算，可能提前放弃少量原本可以完成的请求。软规划时限只参与 GPU 选路，剪枝以硬时限为准。
- `hol_场景_到达率.csv` 以计划时刻为延迟起点，p50/p99 包含所有到达和拒绝。每行应满足 arrivals = successes + shed_early + rejected_overload + expired_queued + expired_running + failed。硬上限、超时、提前拒绝互斥。expired_running 包括已派发但尚未开始执行的请求。timeout_ratio 只计两种过期，拒绝仍计入成功率分母。可持续判定沿用原始全精度 p99、超时、成功率及积压增长四项约束。实际吞吐以开始至最终排空的墙钟为分母。
- `cpu_us_per_success` 为协调线程和工作池 CPU 时间总和除以按时完成数，包含处理失败和剪枝的成本。未计 CUDA 驱动后台线程。与 `cpu_core_us_per_request` 的全到达分母区分。GPU 份额按实际派发到 GPU 的请求数除以全部到达数。
- `hol_summary.csv` 的原始指标为七轮中位数，失败轮次以空格分隔。`hol_paired.csv` 先按同一轮做候选/参考、节省百分比 100×(1−候选/参考) 或百分点差（候选减参考），再对七个值取中位数。按轮有放回抽样 20,000 次，NumPy 种子 203，百分位 95% CI。失败轮不剔除。对 p50/p99 的 ratio 小于 1 表示较低时延。
- `hol_peak.csv` 按计划到达时刻划分低、高、低三段。high_tight_pct 以中段已派发数为分母，指派发时距离截止不超过 1 ms 的比例。high_on_time_pct、high_gpu_pct 和 high_shed_pct 以中段全部到达为分母。各列分别取中位数，不能直接相加。

## 核预算与完整 TLS

```bash
taskset -c 0,2,4,6 ctest --test-dir "$BUILD" --output-on-failure
python3 scripts/run_v11_budgets.py --build "$BUILD" --directory "$d"
python3 scripts/report_v11.py --directory "$d" --budget
```

- 依次使用 `0`、`0,2`、`0,2,4,6`。其他机器可给两个 Python 脚本传相同的 `--cpus`，提供四个不同物理核的逻辑编号。协调者占一核，其余是同池线程。用 `--part open` 或 `--part tls`、`--budgets 1 2` 可单独复跑子矩阵。统计命令核验全部三档。
- `budget_场景_Nc.csv` 采用 V10 的 120 ms 预热和 120 ms 短扫描，5 ms SLA，计入排空时间。固定四核离线表和 FIFO，关闭额外剪枝、余量选批，以单独考察核数和路径。请求速率按每核 6、10、14、16、18、20、22、24、28、32、40、48、56 k/s 生成。仅同一核数、同一轨迹内配对。最高七轮达标档位见 `budget_limits.csv`，不强加单调性。所有档位及失败轮见 `budget_summary.csv`。
- `budget_paired.csv` 中 matched 要求参考和候选均 7/7 达标，每一轮有效吞吐之比都在 [0.99,1.01]。`budget_common.csv` 取五路相对普通 CPU 均匹配的最高共同发压点。核时节省按每有效请求核时的轮内比计算。负值为额外开销。两组 CPU 对照都用 liboqs AVX2 做 ML-KEM。MB8 使用 Intel crypto_mb 的八路 X25519，在既有工作池内每次提交一个至多八条的任务，最多等 250 μs，尾部仍为八路独立随机私钥。遇低阶点或格式错误则按单条重做以隔离拒绝，未改变 KEM 先验检查和新鲜随机输入。
- `tls_Nc.csv` 为 A 组内存 BIO、128/512 并发、0 ms 模拟 RTT，每路预热一个窗口，再每轮完成 1,024 条新连接。五路共用异步 Provider，另加原生 OpenSSL 参考。服务端只交付原始混合秘密，由 TLS 执行密钥派生。5 ms 仅为选路预算。握手总时延无此约束。CPU 核时同时报告同池线程和全进程，均包含同机客户端。GPU 占比只统计服务端请求。`tls_summary.csv` 和 `tls_paired.csv` 分别为各档中位数和配对区间。

若基础扫描的最高发压仍有至少一个处理组七轮通过，则在汇总前执行 `python3 scripts/run_v11_budgets.py --build "$BUILD" --directory "$d" --extend`。独立文件 `extra_场景_Nc.csv` 保留原有各路并将发压扩至每核 64、72、80、96 k/s，不把旧点和新点配对。仅在对应场景触顶时启动扩展。`budget_clock_check.csv` 将用户态程序读到的工作线程 CPU 时间和（含线程的内核时间）除以核数乘墙钟。超过 1.02 标为计时异常，原始轮次仍全部参与汇总。线程 CPU 时间由 CLOCK_THREAD_CPUTIME_ID 和 pthread_getcpuclockid 获取，不能视为硬件周期计数。

## 反向核频率与首批回放

```bash
taskset -c 0,2,4,6 ctest --test-dir "$BUILD" --output-on-failure
taskset -c 0,2,4,6 python3 scripts/diagnose_v11_jitter.py --build "$BUILD" --directory "$d"
taskset -c 0,2,4,6 python3 scripts/diagnose_v11_jitter.py --build "$BUILD" --directory "$d/warm1024" --warmup-iters 1024
python3 scripts/audit_constant_time.py --build-dir "$BUILD" --arch sm_89 --output "$d/audit.md"
cuobjdump --gpu-architecture sm_89 --dump-resource-usage "$BUILD/libhykem_gpu.a" | grep -A1 'Function .*x25519'
cuobjdump --gpu-architecture sm_89 --dump-sass "$BUILD/libhykem_gpu.a" | awk '/Function : / {x=/x25519/} x && /[[:space:]](LDL|STL)[.[:space:]]/'
```

两次独立实验各在同一进程内轮换顺序，七轮均先构造同轮公钥池，每个处理前空闲 2 s。仅第二个目录使用 1,024 次预热。只在各自目录内配对。重算时添加 `--summarize-only`，预热参数保持一致。需让 nvidia-smi 的设备 0 与 CUDA 设备一致。

- `jitter_samples.csv` 中 repetition=0 标记预热，从均值和 p99 中排除。每个处理测 64 批。graph_replay 为本进程序号，首次执行发生在第 1 轮无预热组。Graph 已捕获和上传。每次都走完整反向路径。begin_us/end_us 为主机 Unix 微秒，进程缺页和切换取自 getrusage。graph_front_us 为 GPU 总事件跨度减去两次传输与核事件，受事件精度影响，不能量出 WDDM 合并时间。
- `jitter_clocks.csv` 是 nvidia-smi 请求间隔 10 ms 的采样，host_us 记录收到行的时刻。汇总 `jitter_rounds.csv` 用最近样本近似每组首个计时批的时钟。after_idle_us 则总是空闲后的第一次执行，可能落在预热段。核 p99 用每轮 64 个样本线性插值。`jitter_clock_check.csv` 计算无预热七轮的起始 SM 频率倒数与核均值的 Pearson 相关。`jitter_paired.csv` 给出预热/直接回放的轮内比与区间。
- `closed_warm.csv` 按 V10 五路轮转，不并发运行监测进程，设备快照在 `closed_device.csv`。沿用原始 12 批预热，再于每轮各 GPU 路径开始前单独预热 N 批，排除预热开销。普通闭合基准不传 `--warmup-iters` 时沿用原口径。
