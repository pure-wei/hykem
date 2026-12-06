#!/usr/bin/env python3
"""Render Group A Fig 8 from paired Ada and Blackwell closed-batch runs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

CPU, SPLIT, FULL = "cpu_avx2_mt", "gpu_overlap_graph", "gpu_full_graph"
PATHS = (CPU, SPLIT, FULL)
LABELS = {CPU: "CPU only", SPLIT: "Split offload", FULL: "Full offload"}
COLORS = {CPU: "#333333", SPLIT: "#4C72B0", FULL: "#C44E52"}
MARKERS = {CPU: "o", SPLIT: "s", FULL: "^"}
HOSTS = {"sm_89": "RTX 4070 Ti SUPER · archived host", "sm_120": "RTX 5090 · AutoDL host"}
COMPARISONS = ((CPU, SPLIT), (CPU, FULL), (SPLIT, FULL))


def load(path, *, require_split_ecdhe=False):
    series = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            batch, route, trial = int(row["batch"]), row["path"], int(row["round"])
            if route not in PATHS or trial in series[batch][route]:
                raise ValueError(f"{path}: invalid or duplicate route {batch}/{route}/{trial}")
            if require_split_ecdhe and route == SPLIT and float(row.get("split_x_wall_us") or 0) <= 0:
                raise ValueError(f"{path}: missing timed CPU ECDHE on the split route")
            timing = float(row["p50_us"])
            rate = float(row["requests_per_s"])
            if not (timing > 0 and rate > 0):
                raise ValueError(f"{path}: invalid latency or throughput {batch}/{route}/{trial}")
            series[batch][route][trial] = (timing, rate)

    for batch, routes in series.items():
        if set(routes) != set(PATHS) or any(set(routes[route]) != set(routes[CPU]) for route in PATHS):
            raise ValueError(f"{path}: incomplete paired rounds at B={batch}")
    if not series:
        raise ValueError(f"{path}: no samples")
    return dict(sorted(series.items()))


def speedup(batch, reference, candidate):
    """Rows are p50 latency and goodput speedups. Columns are median, low, high."""
    ratios = np.array([
        (batch[reference][trial][0] / batch[candidate][trial][0],
         batch[candidate][trial][1] / batch[reference][trial][1])
        for trial in sorted(batch[reference])
    ])
    indices = np.random.default_rng(203).integers(len(ratios), size=(20_000, len(ratios)))
    low, high = np.quantile(np.median(ratios[indices], axis=1), (0.025, 0.975), axis=0)
    return np.column_stack((np.median(ratios, axis=0), low, high))


def draw_speedup(axis, estimates, color, style, marker, label):
    batches = list(estimates)
    value, low, high = np.array(list(estimates.values())).T
    axis.plot(batches, value, style, marker=marker, color=color, label=label, markersize=4)
    axis.fill_between(batches, low, high, color=color, alpha=0.11, linewidth=0)


def latex_table(data, summaries):
    newline = r" \\"
    latencies = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 "Host & B & CPU (µs) & Split (µs) & Full (µs)" + newline, r"\midrule"]
    ratios = ["", r"\begin{tabular}{llrrr}", r"\toprule",
              "Host & B & Split / CPU & Full / CPU & Full / Split" + newline, r"\midrule"]
    for arch, batches in data.items():
        for size, batch in batches.items():
            p50 = [f"{median(result[0] for result in batch[route].values()):.1f}" for route in PATHS]
            bounds = [
                f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
                for reference, candidate in COMPARISONS
                for value, lo, hi in [summaries[arch, reference, candidate][size]]
            ]
            for table, columns in [(latencies, p50), (ratios, bounds)]:
                table.append(" & ".join((arch.replace("_", r"\_"), str(size), *columns)) + newline)
    ending = [r"\bottomrule", r"\end{tabular}"]
    return "\n".join([*latencies, *ending, *ratios, *ending])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm89", type=Path, default=Path("results/exp_full_gpu_v2_sm89_overlap.csv"))
    parser.add_argument("--sm120", type=Path, default=Path("results/v8_sm120_split_vs_full.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures_sm120"))
    args = parser.parse_args()
    data = {"sm_89": load(args.sm89), "sm_120": load(args.sm120, require_split_ecdhe=True)}
    summaries = {
        (arch, control, candidate): {size: speedup(batch, control, candidate)[0] for size, batch in batches.items()}
        for arch, batches in data.items()
        for control, candidate in COMPARISONS
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2), sharey="row")
    for index, (arch, batches) in enumerate(data.items()):
        axis = axes[0][index]
        for route in PATHS:
            values = [median(result[0] for result in batch[route].values()) for batch in batches.values()]
            axis.plot(batches.keys(), values, marker=MARKERS[route], color=COLORS[route],
                      label=LABELS[route], markersize=4)
        axis.set_ylabel("Batch p50 (µs)")
        axis.set_title(f"({'ab'[index]}) {HOSTS[arch]}")

    for arch, style in (("sm_89", "--"), ("sm_120", "-")):
        draw_speedup(axes[1][0], summaries[arch, SPLIT, FULL],
                     "#4C72B0" if arch == "sm_89" else "#C44E52", style, "^", arch)
        for route in (SPLIT, FULL):
            draw_speedup(axes[1][1], summaries[arch, CPU, route], COLORS[route], style, MARKERS[route],
                         f"{LABELS[route]} · {arch}")

    axes[1][0].set_title("(c) Full versus split offload")
    axes[1][0].set_ylabel("Split p50 / full p50 (×)")
    axes[1][1].set_title("(d) Offload versus CPU only")
    axes[1][1].set_ylabel("CPU p50 / offload p50 (×)")
    for axis in axes[1]:
        axis.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    for axis, batches in zip(axes.flat, (*data.values(), data["sm_120"], data["sm_120"])):
        axis.set_xscale("log", base=2)
        axis.set_xticks(list(batches))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.set_yscale("log")
        axis.set_xlabel("Batch size")
        axis.grid(alpha=0.25, linestyle=":")
        axis.legend(frameon=False, fontsize=7.5)

    title = "Group A closed batches: CPU, split and full GPU offload"
    fig.suptitle(title, fontweight="bold")
    fig.text(0.5, 0.023, "Shading shows the paired 95% bootstrap interval.", ha="center", fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.9, bottom=0.11, wspace=0.22, hspace=0.32)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    destination = args.out_dir / "fig8_split_vs_full_sm89_vs_sm120"
    fig.savefig(destination.with_suffix(".pdf"), metadata={"Title": title})
    fig.savefig(destination.with_suffix(".png"), dpi=360)
    destination.with_suffix(".tex").write_text(
        f"% {title}\n% Paired p50 speedups with 95% bootstrap intervals. Values above 1 favour the candidate.\n"
        f"% In the preamble use \\usepackage{{booktabs}}.\n{latex_table(data, summaries)}\n", encoding="utf-8")
    plt.close(fig)
    print("fig8 written to", args.out_dir)


if __name__ == "__main__":
    main()
