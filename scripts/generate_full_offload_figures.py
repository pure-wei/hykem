#!/usr/bin/env python3
"""Render fig8: CPU-only versus split offload versus full offload on two hosts.

Inputs:
  results/exp_full_gpu_v2_sm89_overlap.csv  archived Ada run (strong CPU)
  results/v8_sm120_split_vs_full.csv        this Blackwell run (weak effective CPU)
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PATHS = ("cpu_avx2_mt", "gpu_overlap_graph", "gpu_full_graph")
LABELS = {"cpu_avx2_mt": "CPU only", "gpu_overlap_graph": "Split offload", "gpu_full_graph": "Full offload"}
COLORS = {"cpu_avx2_mt": "#333333", "gpu_overlap_graph": "#4C72B0", "gpu_full_graph": "#C44E52"}
MARKERS = {"cpu_avx2_mt": "o", "gpu_overlap_graph": "s", "gpu_full_graph": "^"}


def load(path):
    series = defaultdict(dict)
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            series[row["path"]].setdefault(int(row["batch"]), []).append(float(row["p50_us"]))
    return {path: {batch: median(values) for batch, values in batches.items()}
            for path, batches in series.items()}


def save(figure, destination, table, title):
    figure.savefig(destination.with_suffix(".pdf"), metadata={"Title": title})
    figure.savefig(destination.with_suffix(".png"), dpi=360)
    destination.with_suffix(".tex").write_text(
        f"% {title}\n% In the preamble use \\usepackage{{booktabs}}.\n{table}\n", encoding="utf-8")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm89", type=Path, default=Path("results/exp_full_gpu_v2_sm89_overlap.csv"))
    parser.add_argument("--sm120", type=Path, default=Path("results/v8_sm120_split_vs_full.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures_sm120"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {"sm_89": load(args.sm89), "sm_120": load(args.sm120)}
    def batches_of(arch):
        return sorted(set(data[arch]["gpu_full_graph"]) & set(data[arch]["gpu_overlap_graph"]))

    figure, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    for axis, arch, title in ((axes[0][0], "sm_89", "(a) RTX 4070 Ti SUPER · strong CPU (archived)"),
                              (axes[0][1], "sm_120", "(b) RTX 5090 · weak/contended CPU (this run)")):
        for path in PATHS:
            points = sorted(data[arch][path].items())
            axis.plot([b for b, _ in points], [v for _, v in points], marker=MARKERS[path],
                      color=COLORS[path], label=LABELS[path], markersize=4)
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("batch size")
        axis.set_ylabel("batch p50 (µs)")
        axis.set_title(title)
        axis.grid(alpha=0.25, linestyle=":")
        axis.legend(frameon=False, fontsize=7.5)

    axis = axes[1][0]
    for arch, style in (("sm_89", "--"), ("sm_120", "-")):
        points = [(b, data[arch]["gpu_full_graph"][b] / data[arch]["gpu_overlap_graph"][b]) for b in batches_of(arch)]
        axis.plot([b for b, _ in points], [v for _, v in points], style, marker="^",
                  color="#4C72B0" if arch == "sm_89" else "#C44E52",
                  label=f"Full / Split · {arch}", markersize=4)
    axis.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xscale("log", base=2)
    axis.set_xlabel("batch size")
    axis.set_ylabel("latency ratio (lower is better)")
    axis.set_title("(c) Full-offload penalty")
    axis.grid(alpha=0.25, linestyle=":")
    axis.legend(frameon=False, fontsize=7.5)

    axis = axes[1][1]
    for arch, style in (("sm_89", "--"), ("sm_120", "-")):
        for path, colour in (("gpu_overlap_graph", "#4C72B0"), ("gpu_full_graph", "#C44E52")):
            points = [(b, data[arch]["cpu_avx2_mt"][b] / data[arch][path][b]) for b in batches_of(arch)]
            axis.plot([b for b, _ in points], [v for _, v in points], style, marker=MARKERS[path],
                      color=colour, markersize=4,
                      label=f"{'Split' if path == 'gpu_overlap_graph' else 'Full'} / CPU · {arch}")
    axis.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("batch size")
    axis.set_ylabel("speedup over CPU (×)")
    axis.set_title("(d) Crossover against the CPU baseline")
    axis.grid(alpha=0.25, linestyle=":")
    axis.legend(frameon=False, fontsize=7)

    figure.suptitle("Split versus full GPU offload: strong CPU + Ada vs weak CPU + Blackwell", fontweight="bold")
    figure.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.09, wspace=0.24, hspace=0.34)

    rows = ["\\begin{tabular}{lrrrr}", "\\toprule",
            "Host & B & CPU (µs) & Split (µs) & Full (µs) \\\\", "\\midrule"]
    for arch in ("sm_89", "sm_120"):
        for batch in batches_of(arch):
            rows.append(f"{arch} & {batch} & {data[arch]['cpu_avx2_mt'][batch]:.1f} & "
                        f"{data[arch]['gpu_overlap_graph'][batch]:.1f} & "
                        f"{data[arch]['gpu_full_graph'][batch]:.1f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    save(figure, args.out_dir / "fig8_split_vs_full_sm89_vs_sm120", "\n".join(rows),
         "Group A closed-batch latency for CPU-only, split offload and full GPU offload on Ada (strong CPU) "
         "and Blackwell (weak CPU).")
    print("fig8 written to", args.out_dir)


if __name__ == "__main__":
    main()
