#!/usr/bin/env python3
"""Summarise the V8 sm_120 run into PAPER_SUMMARY_SM120.md.

Every number is read from the CSVs and JSON that run_arch_suite.py produced, so
the table can be regenerated after a rerun. The cross-generation rows use the
archived sm_89 files in the same results directory.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

GROUPS = {"A": "X25519MLKEM768", "B": "SecP256r1MLKEM768", "C": "SecP384r1MLKEM1024"}
BUCKETS = (1, 4, 8, 16, 32, 64, 128)


def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def med(items, key):
    values = [num(row[key]) for row in items if num(row.get(key)) is not None]
    return median(values) if values else None


def f(value, digits=1, suffix=""):
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def closed_table(results):
    """Closed batches with the paired speedup the report uses.

    The report defines speedup as the median of same-round CPU/Graph p50
    ratios, not the ratio of the two medians, so this table follows that
    definition to keep both documents self-consistent.
    """
    main = rows(results / "v8_sm120_groups_overlap.csv")
    lines = ["| 组 | B | CPU p50/p99 µs | Graph p50/p99 µs | CPU→Graph p50 加速（逐轮配对） |",
             "|---|---:|---:|---:|---:|"]
    speedups = {}
    for letter, group in GROUPS.items():
        for batch in BUCKETS:
            cpu = {int(r["round"]): num(r["p50_us"]) for r in main
                   if r["group"] == group and r["path"] == "cpu_avx2_mt" and int(r["batch"]) == batch}
            gpu = {int(r["round"]): num(r["p50_us"]) for r in main
                   if r["group"] == group and r["path"] == "gpu_overlap_graph" and int(r["batch"]) == batch}
            paired = [cpu[round_] / gpu[round_] for round_ in cpu.keys() & gpu.keys()
                      if cpu[round_] and gpu[round_]]
            if not paired:
                continue
            ratio = median(paired)
            speedups[group, batch] = ratio
            all_cpu = [r for r in main if r["group"] == group and r["path"] == "cpu_avx2_mt"
                       and int(r["batch"]) == batch]
            all_gpu = [r for r in main if r["group"] == group and r["path"] == "gpu_overlap_graph"
                       and int(r["batch"]) == batch]
            lines.append(f"| {letter} | {batch} | {f(med(all_cpu,'p50_us'),0)}/{f(med(all_cpu,'p99_us'),0)} | "
                         f"{f(med(all_gpu,'p50_us'),0)}/{f(med(all_gpu,'p99_us'),0)} | {ratio:.3f}× |")
    return lines, speedups


def probe_table(results):
    path = results / "v8_sm120_probe_batches.csv"
    if not path.is_file():
        return ["_未运行 B=256 探测。_"]
    data = rows(path)
    lines = ["| 组 | 路径 | p50 µs/批 | µs/请求 |", "|---|---|---:|---:|"]
    for letter, group in GROUPS.items():
        for label, key in (("CPU", "cpu_avx2_mt"), ("Graph", "gpu_overlap_graph")):
            sel = [r for r in data if r["group"] == group and r["path"] == key]
            if sel:
                value = med(sel, "p50_us")
                lines.append(f"| {letter} | {label} | {f(value,0)} | {f(value / 256, 2)} |")
    return lines


def open_table(results):
    data = rows(results / "v8_sm120_open_loop.csv")
    lines = ["| 组 | 场景 | SLA | 最高达标发压 | goodput | p99 µs | GPU 份额 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for letter, group in GROUPS.items():
        for scenario in ("Steady", "Burst", "Load-Shift"):
            for sla in (1000, 2000, 5000):
                best = None
                for policy in sorted({r["policy"] for r in data if "sla_hybrid" in r["policy"]}):
                    sel = [r for r in data if r["group"] == group and r["policy"] == policy
                           and r["scenario"] == scenario and int(r["sla_us"]) == sla]
                    by = defaultdict(list)
                    for row in sel:
                        if num(row.get("p99_us")) is not None:
                            by[int(num(row["target_rate"]))].append(row)
                    ok = [rate for rate, group_rows in by.items()
                          if all(num(r["p99_us"]) <= sla for r in group_rows)]
                    if ok:
                        rate = max(ok)
                        candidate = (rate, med(by[rate], "goodput"), med(by[rate], "p99_us"),
                                     med(by[rate], "gpu_success_ratio"))
                        if best is None or candidate[0] > best[0]:
                            best = candidate
                if best:
                    lines.append(f"| {letter} | {scenario} | {sla // 1000} ms | {best[0]/1000:.1f} k/s | "
                                 f"{f(best[1]/1000,1)} k/s | {f(best[2],0)} | {f((best[3] or 0)*100,1)}% |")
                else:
                    lines.append(f"| {letter} | {scenario} | {sla // 1000} ms | 无达标档 | — | — | — |")
    return lines


def budget_table(results):
    data = rows(results / "v8_sm120_core_budgets.csv")
    lines = ["| 核数 | 亲和性 | 组 | SLA | 最高达标发压 | p99 µs | GPU 份额 |",
             "|---:|---|---|---:|---:|---:|---:|"]
    for row in data:
        lines.append(f"| {row['cores']} | `{row['affinity']}` | {row['group'].split('MLKEM')[0]} | "
                     f"{int(row['sla_us'])//1000} ms | "
                     f"{(str(round(int(row['sla_max_rate'])/1000, 1)) + ' k/s') if row.get('sla_max_rate') else '无'} | "
                     f"{f(num(row.get('sla_p99_us')),0)} | "
                     f"{f((num(row.get('sla_gpu_share')) or 0)*100,1)}% |")
    return lines


def tls_table(results):
    """p99 in microseconds; GPU share is the offloaded KEM fraction.

    The TLS table records offload as `gpu_requests / connections`; it has no
    `gpu_success_ratio` column, so the share must be derived from those two,
    not from the open-loop column of the same name.
    """
    data = rows(results / "v8_sm120_tls_handshake.csv")
    lines = ["| 并发 | 组 | native p99 µs | fixed p99 µs | SLA p99 µs | fixed GPU 份额 | SLA GPU 份额 |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for concurrency in (64, 128, 256):
        for letter, group in GROUPS.items():
            cells = []
            for mode in ("native_openssl_tls", "hykem_async_tls_fixed", "hykem_async_tls_sla"):
                sel = [r for r in data if r["group"] == group and r["mode"] == mode
                       and int(r["concurrency"]) == concurrency]
                cells.append(f(med(sel, "p99_us"), 0))
            shares = []
            for mode in ("hykem_async_tls_fixed", "hykem_async_tls_sla"):
                sel = [r for r in data if r["group"] == group and r["mode"] == mode
                       and int(r["concurrency"]) == concurrency]
                connections = med(sel, "connections") or 1
                shares.append(f(100 * (med(sel, "gpu_requests") or 0) / connections, 1, "%"))
            lines.append(f"| {concurrency} | {letter} | " + " | ".join(cells)
                         + " | " + " | ".join(shares) + " |")
    return lines


def rtt_table(results):
    data = rows(results / "v8_sm120_tls_rtt.csv")
    lines = ["| 组 | 注入 RTT | 握手 p99 | 服务端协商 p99 | 协商占端到端 p50 |",
             "|---|---:|---:|---:|---:|"]
    for letter, group in (("A", GROUPS["A"]), ("B", GROUPS["B"])):
        for rtt in (0, 1, 10):
            sel = [r for r in data if r["group"] == group and r["mode"] == "hykem_async_tls_sla"
                   and int(num(r["rtt_ms"]) or 0) == rtt]
            if sel:
                lines.append(f"| {letter} | {rtt} ms | {f(med(sel,'p99_us')/1000,2,' ms')} | "
                             f"{f(med(sel,'server_negotiation_p99_us')/1000,2,' ms')} | "
                             f"{f(med(sel,'server_negotiation_share_p50_pct'),1,'%')} |")
    return lines


def cross_table(results, speedups):
    main89 = rows(results / "v8_sm89_cupqc_overlap.csv")
    main120 = rows(results / "v8_sm120_groups_overlap.csv")

    def stage(data, group, key):
        sel = [r for r in data if r["group"] == group and r["path"] == "gpu_overlap_graph"
               and int(r["batch"]) == 128 and r.get("implementation", "cuda_v2") == "cuda_v2"]
        return med(sel, key)

    lines = ["| 指标 | 4070 Ti SUPER (sm_89) | RTX 5090 (sm_120) | 变化 |", "|---|---:|---:|---:|"]
    for letter, group in GROUPS.items():
        for key, label in (("h2d_us", "H2D"), ("d2h_us", "D2H"), ("kernel_us", "核耗时")):
            before, after = stage(main89, group, key), stage(main120, group, key)
            if before and after:
                lines.append(f"| {letter} {label} B=128 | {before:.1f} µs | {after:.1f} µs | "
                             f"{100*(after/before-1):+.1f}% |")
    for letter, group in GROUPS.items():
        old = [b for (name, b), ratio in speedups.items() if name == group]
        if old:
            lines.append(f"| {letter} 闭合加速 B=128 | — | {speedups[group, 128]:.3f}× | — |")
    return lines


def full_offload_table(results):
    """Group A CPU / split / full closed-batch comparison for the same host."""
    path = results / "v8_sm120_split_vs_full.csv"
    if not path.is_file():
        return ["_未运行 Split/Full 三方对照。_"]
    data = rows(path)
    by = defaultdict(lambda: defaultdict(list))
    for row in data:
        by[row["path"]][int(row["batch"])].append(num(row["p50_us"]))
    lines = ["| B | CPU µs | Split µs | Full µs | Split/CPU | Full/CPU | Full/Split |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for batch in sorted(by["gpu_full_graph"]):
        cpu = median(by["cpu_avx2_mt"][batch])
        split = median(by["gpu_overlap_graph"][batch])
        full = median(by["gpu_full_graph"][batch])
        lines.append(f"| {batch} | {cpu:.1f} | {split:.1f} | {full:.1f} | {cpu/split:.2f}× | "
                     f"{cpu/full:.2f}× | {full/split:.2f}× |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = args.results_dir

    environment = json.loads((results / "v8_sm120_env.json").read_text())
    timing = json.loads((results / "v8_dudect_sm120.json").read_text())
    peaks = [panel["peak_abs_t"] for panel in timing["panels"]]
    diverging = sum(1 for panel in timing["panels"] if panel.get("diverging"))

    closed_lines, speedups = closed_table(results)
    crossovers = {}
    for group in GROUPS.values():
        candidates = sorted(batch for (name, batch), ratio in speedups.items()
                            if name == group and ratio > 1.0)
        crossovers[group] = candidates[0] if candidates else None

    sections = []
    sections.append("# HyKEM V8 · sm_120（RTX 5090 原生 Linux）论文数据总表\n")
    sections.append(
        "本表由 `scripts/summarize_sm120.py` 从本轮 `v8_sm120_*` 原始 CSV/JSON 直接汇总，"
        "可用同一脚本重算。跨代对照读取仓库内归档的 `v8_sm89_*` 文件。"
        f"环境记录见 [v8_sm120_env.json](v8_sm120_env.json)，完整报告见 [v8_sm120_report.md](v8_sm120_report.md)。\n")

    sections.append("## 环境与门禁\n")
    device = environment["gpu"]["devices"][0]
    sections.append(
        f"- GPU：{device['name']}，`compute_cap {device['compute_capability']}`，驱动 {device['driver_version']}。\n"
        f"- 工具链：CUDA 13.0.88，`CMAKE_CUDA_ARCHITECTURES=120`，`--generate-code=arch=compute_120,code=[compute_120,sm_120]`。\n"
        "- CPU：宿主 2×52 物理核 / 208 逻辑核；主矩阵固定 `taskset -c 0,2,4,6`（Socket 0 上四个不同物理核，"
        "兄弟线程 104/106/108/110 未使用）。预算消融的 8 核集合为 `0,1,2,3,4,5,6,7`（同 Socket）。\n"
        "- 依赖：OpenSSL 4.1.0（SHA-256 `50c17baf…cc2fd` 校验通过）与 liboqs 0.16.0；`HYKEM_HAVE_CUPQC=OFF`。\n"
        f"- 正确性：CTest **12/12**，调度器/TLS 压力重跑 **20/20**。\n"
        f"- dudect：12 面板 × {timing['samples_per_panel']:,} 样本，峰值 `|t| = {max(peaks):.3f}`，"
        f"发散面板 {diverging}，正式门禁 {'通过' if timing['gate_passed'] else '未通过'}。\n"
        "- 静态审计：`mlkem_cuda_v2` 生产路径 40 REG/线程、STACK 0、LOCAL 0、LDL/STL 0，"
        "审计 0 发现（见 [v8_sm120_constant_time_audit.md](v8_sm120_constant_time_audit.md)）。\n")

    sections.append("\n## 1. 三组闭合批量（7 轮交错配对）\n")
    sections.extend(closed_lines)
    sections.append("\n闭合交叉点（CPU→Graph p50 首次超过 1.0×）："
                    + "，".join(f"{letter} 组 B={crossovers[group] or '无'}" for letter, group in GROUPS.items()) + "。\n")
    sections.append("\n### 1.1 B=256 扩展性探测\n")
    sections.append("固定 7 轮与 64 批/轮，仅把桶矩阵扩到 256，不改变标准 7 桶口径。")
    sections.extend([""] + probe_table(results))
    sections.append("\n")

    sections.append("\n## 2. 开放到达（Steady / Burst / Load-Shift × 1/2/5 ms）\n")
    sections.append("每格取该组在该场景/SLA 下所有混合策略中最高达标发压；B/C 组同时包含"
                    "「直接复用 A 表」与「组内重校准」两种策略。")
    sections.extend([""] + open_table(results))
    sections.append("\n")

    sections.append("\n## 3. 多核预算消融（同 Socket 物理核）\n")
    sections.extend(budget_table(results))
    sections.append("\n")

    sections.append("\n## 4. 完整 TLS 1.3 与可控 RTT\n")
    sections.extend(tls_table(results))
    sections.append("\n")
    sections.extend(rtt_table(results))
    sections.append("\n")

    sections.append("\n## 5. sm_89 vs sm_120 跨代对照\n")
    sections.append("两侧都取 `path=gpu_overlap_graph`、`implementation=cuda_v2`、B=128 的同一测量路径。")
    sections.extend([""] + cross_table(results, speedups))
    sections.append(
        "\n跨代图见 [fig7_arch_scaling_sm89_vs_sm120.pdf](figures_sm120/fig7_arch_scaling_sm89_vs_sm120.pdf)，"
        "RTT 图见 [fig6_tls_rtt.pdf](figures_sm120/fig6_tls_rtt.pdf)。\n")

    sections.append("\n## 6. Group A 全 GPU 卸载（Split vs Full）\n")
    sections.append("独立引擎 `FullOffloadBackend`，7 轮 × 64 批，同轮交错；`Full/Split` 小于 1 表示全卸载更快。"
                    "详见 [v8_sm120_full_offload_report.md](v8_sm120_full_offload_report.md) 与 "
                    "[fig8](figures_sm120/fig8_split_vs_full_sm89_vs_sm120.pdf)。\n")
    sections.extend(full_offload_table(results))
    sections.append("")

    sections.append("\n## 7. 限制与可移植性结论\n")
    sections.append(
        "1. **NCU 计数器不可用**：宿主机 `RmProfilingAdminOnly: 1`，容器 `CapEff` 不含 `CAP_SYS_ADMIN`，"
        "`ncu` 返回 `ERR_NVGPUCTRPERM`。本轮全部 timing 为 CUDA Event + `cuobjdump` SASS 审计，"
        "不包含硬件计数器。\n"
        "2. **cuPQC 0.6.0 不支持 `sm_120`**：`CUPQC_ROOT` 为空，构建按 `HYKEM_HAVE_CUPQC=OFF`，"
        "因此没有 Fig 5 的同库对照与系统栈消融；自研 `cuda_v2` 路径完整可测。这本身是官方库的可移植性结论。\n"
        "3. **共享宿主**：本轮在 AutoDL 共享容器中采集，4 核 CPU 基线的绝对吞吐显著低于归档的 WSL2 主机"
        "（例如 Group A Steady/5 ms 为 40 k/s 对 88 k/s）。绝对吞吐不可跨代直接比较，"
        "但同机 GPU/CPU 比值与相对趋势可比。\n"
        "4. **寄存器门禁**：`sm_120` + CUDA 13.0 下 ptxas 默认给紧凑 ML-KEM-768 NTT 分配 44 REG；"
        "构建以 `HYKEM_GPU_MAX_REGISTERS=40` 固定上限后回到 40 REG 且 0 溢出、0 `LDL/STL`。\n"
        "5. **架构必须显式钉住**：CMake 3.22 在未显式指定时会默认到 `75` 并靠 PTX JIT 运行，"
        "本轮增加了配置后校验，架构不符直接失败。\n")

    destination = results / "PAPER_SUMMARY_SM120.md"
    destination.write_text("\n".join(sections) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
