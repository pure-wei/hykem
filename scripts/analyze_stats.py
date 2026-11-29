#!/usr/bin/env python3
"""Analyze scope-specific run summaries and whole-run paired speedups."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics


CONFIG_FIELDS = ("group", "threads", "batch", "timing_scope", "include_rng")
METRICS = ("throughput_rps", "wall_ns", "cpu_ns_per_request", "p50_ns", "p95_ns", "p99_ns")
STAGES = ("t_pre", "t_x", "t_kem", "t_k", "t_post")


def mean_ci95(values):
    from scipy.stats import t

    mean = statistics.mean(values)
    half_width = t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return dict(estimate=mean, ci95_low=mean - half_width, ci95_high=mean + half_width)


def read_runs(path):
    runs = defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[field] for field in CONFIG_FIELDS) + (row["backend"],)
            round_id = int(row["round"])
            if round_id in runs[key]:
                raise ValueError(f"Duplicate round {round_id} for {key}")
            runs[key][round_id] = row
    if not runs:
        raise ValueError(f"No successful runs in {path}")
    return runs


def summarize(runs):
    summaries = []
    paired_speedups = []
    for key, rounds in sorted(runs.items()):
        config = dict(zip(CONFIG_FIELDS, key[:-1]))
        for field in ("threads", "batch", "include_rng"):
            config[field] = int(config[field])
        backend = key[-1]
        if set(rounds) != set(range(1, len(rounds) + 1)) or len(rounds) < 7:
            raise ValueError(f"Expected at least seven consecutive rounds for {key}")
        values = rounds.values()
        summary = dict(config, backend=backend, rounds=len(rounds),
                       requests=sum(int(row["requests"]) for row in values),
                       runs_within_limits=sum(int(row["within_limits"]) for row in values),
                       request_timeouts=sum(int(row["request_timeouts"]) for row in values),
                       p99_limit_ns=int(next(iter(values))["p99_limit_ns"]),
                       request_timeout_ns=int(next(iter(values))["request_timeout_ns"]))
        summary["metrics"] = {metric: mean_ci95([float(row[metric]) for row in values]) for metric in METRICS}
        if config["timing_scope"] == "hybrid_server_complete":
            summary["stages_mean_ns"] = {
                stage: statistics.mean(float(row[f"{stage}_mean_ns"]) for row in values) for stage in STAGES
            }
        summaries.append(summary)

        if backend == "openssl_avx2":
            reference = runs.get(key[:-1] + ("openssl_generic",))
            if not reference or set(rounds) != set(reference):
                raise ValueError(f"Missing reference peers for {key}")
            ratios = [math.log(float(row["throughput_rps"]) / float(reference[round_id]["throughput_rps"]))
                      for round_id, row in rounds.items()]
            paired_speedups.append(dict(config, rounds=len(ratios),
                                        **{field: math.exp(value) for field, value in mean_ci95(ratios).items()}))
    return {"runs": summaries, "paired_speedups": paired_speedups}


def markdown(results):
    lines = [
        "# Phase 1 CPU and TLS baseline",
        "",
        "Throughput and latency percentiles are means of the per-run metrics. "
        "Throughput intervals use Student’s t distribution across runs. "
        "Paired speedups and their 95% intervals use the logarithm of each same-round throughput ratio.",
        "",
        "CPU time sums the benchmark workers’ CPU clocks. Latency measures work from the start of each request. "
        "The `include_rng` CSV field indicates whether the operation generates fresh ephemeral keys or KEM coins "
        "inside the timed scope.",
        "",
        "| Group | Scope | Backend | Workers | Batch | Runs | Throughput/s [95% CI] | CPU µs/request | "
        "p50 µs | p95 µs | p99 µs | Runs within limits | Timeouts |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["runs"]:
        metrics = row["metrics"]
        rate = metrics["throughput_rps"]
        cpu, p50, p95, p99 = [metrics[field]["estimate"] / 1000 for field in METRICS[2:]]
        lines.append(f"| {row['group']} | {row['timing_scope']} | {row['backend']} | {row['threads']} | {row['batch']} "
                     f"| {row['rounds']} | {rate['estimate']:.1f} [{rate['ci95_low']:.1f}, {rate['ci95_high']:.1f}] "
                     f"| {cpu:.2f} | {p50:.2f} | {p95:.2f} | {p99:.2f} | {row['runs_within_limits']} "
                     f"| {row['request_timeouts']} |")
    if results["paired_speedups"]:
        lines += ["", "## OpenSSL AVX2-capped throughput relative to generic dispatch", "",
                  "| Group | Scope | Workers | Batch | Paired speedup [95% CI] |",
                  "|---|---|---:|---:|---:|"]
        for row in results["paired_speedups"]:
            lines.append(f"| {row['group']} | {row['timing_scope']} | {row['threads']} | {row['batch']} "
                         f"| {row['estimate']:.3f}× [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] |")
    return "\n".join(lines) + "\n"


def plot_stages(results, output_dir):
    rows = [row for row in results["runs"] if "stages_mean_ns" in row]
    if not rows:
        return
    workers, batch = min((row["threads"], row["batch"]) for row in rows)
    rows = [row for row in rows if (row["threads"], row["batch"]) == (workers, batch)]

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(9.4, 0.32 * len(rows) + 2.2), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.add_subplot()
    labels = [f"{row['group']}  {row['backend']}" for row in rows]
    totals = [sum(row["stages_mean_ns"].values()) for row in rows]
    left = [0.0] * len(rows)
    for stage, label, color in zip(STAGES, ("Pre", "ECDHE", "ML-KEM", "HKDF", "Post"),
                                   ("#a2a1b9", "#304e9b", "#216d76", "#a34724", "#d6abb1")):
        widths = [100 * row["stages_mean_ns"][stage] / total if total else 0.0 for row, total in zip(rows, totals)]
        ax.barh(labels, widths, left=left, color=color, label=label)
        left = [origin + width for origin, width in zip(left, widths)]
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Share of instrumented stage time (%)",
           title=f"Hybrid server stages · {workers} worker(s), batch {batch}")
    ax.legend(ncols=5, loc="lower center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    figure.savefig(output_dir / "stage_breakdown.png", dpi=140)


def analyze(input_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    results = summarize(read_runs(input_path))
    (output_dir / "confidence_intervals.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (output_dir / "summary.md").write_text(markdown(results))
    plot_stages(results, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/phase1_baseline/runs.csv"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    analyze(args.input, args.output_dir or args.input.parent)


if __name__ == "__main__":
    main()
