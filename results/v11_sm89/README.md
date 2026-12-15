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
