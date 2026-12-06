#!/usr/bin/env python3
"""Render the sm_120 TLS-RTT figure and the sm_89 vs sm_120 architecture-scaling figure.

Reads the archived V8 sm_89 results and this host's V8 sm_120 results from one
results directory, so both sides use the same policies: the CPU baseline, the
HyKEM CuDA-v2 hybrid path, and the fixed test certificate chain.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

GROUPS = {"A": "X25519MLKEM768", "B": "SecP256r1MLKEM768", "C": "SecP384r1MLKEM1024"}
ARCHS = (("sm_89", "RTX 4070 Ti SUPER, WSL2"), ("sm_120", "RTX 5090, native Linux"))
COLORS = {"sm_89": "#4C72B0", "sm_120": "#C44E52"}
HATCH = {"sm_89": "", "sm_120": "//"}


def read(path):
    if not path.is_file():
        raise SystemExit(f"missing input: {path}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def save(figure, destination, table, title):
    figure.savefig(destination.with_suffix(".pdf"), metadata={"Title": title})
    figure.savefig(destination.with_suffix(".png"), dpi=360)
    destination.with_suffix(".tex").write_text(
        f"% {title}\n% In the preamble use \\usepackage{{booktabs}}.\n{table}\n", encoding="utf-8")
    plt.close(figure)


def pick(rows, field, prefix):
    names = sorted({row[field] for row in rows if row.get(field) and prefix in row[field]})
    if not names:
        raise SystemExit(f"no {field} matching {prefix!r}; saw {sorted({row.get(field) for row in rows})}")
    return names[0]


# ---------------------------------------------------------------- inputs

def events(results, arch):
    """Per-stage CUDA Event durations at B=128 from the closed-batch runs.

    Both sides use the same `bench_hybrid_overlap` closed-batch rows
    (`path == gpu_overlap_graph`), so the instrument and the workload match;
    the per-group NCU tables are kept as a separate artefact.
    """
    path = results / ("v8_sm120_groups_overlap.csv" if arch == "sm_120" else "v8_sm89_cupqc_overlap.csv")
    collected = defaultdict(lambda: defaultdict(list))
    for row in read(path):
        if row["path"] != "gpu_overlap_graph" or int(row["batch"]) != 128:
            continue
        if row.get("implementation", "cuda_v2") != "cuda_v2":
            continue
        for key in ("h2d_us", "kernel_us", "d2h_us"):
            value = num(row.get(key))
            if value is not None:
                collected[row["group"]][key].append(value)
    if not collected:
        raise SystemExit(f"no B=128 graph rows in {path}")
    return {group: {key: median(values) for key, values in stages.items()}
            for group, stages in collected.items()}


def closed(results, arch):
    path = results / ("v8_sm120_groups_overlap.csv" if arch == "sm_120" else "v8_sm89_cupqc_overlap.csv")
    rows = read(path)
    cpu = {(row["group"], int(row["batch"]), int(row["round"])): num(row["p50_us"])
           for row in rows if row["path"] == "cpu_avx2_mt"}
    gpu = {}
    for row in rows:
        if row["path"] == "gpu_overlap_graph" and row.get("implementation", "cuda_v2") == "cuda_v2":
            gpu[row["group"], int(row["batch"]), int(row["round"])] = num(row["p50_us"])
    ratios = defaultdict(list)
    for key, value in gpu.items():
        base = cpu.get(key)
        if base and value:
            ratios[key[0], key[1]].append(value / base)
    return {key: median(values) for key, values in ratios.items()}


def open_loop(results, arch):
    path = results / ("v8_sm120_open_loop.csv" if arch == "sm_120" else "v8_sm89_cupqc_open_loop.csv")
    rows = read(path)
    hybrid = sorted({row["policy"] for row in rows if "sla_hybrid" in row["policy"]})
    if not hybrid:
        raise SystemExit(f"no hybrid policy in {path}; saw {sorted({row['policy'] for row in rows})}")
    best = {}
    for policy in hybrid:
        for row in rows:
            if row["policy"] != policy or row["scenario"] != "Steady" or int(row["sla_us"]) != 5000:
                continue
            rate = num(row.get("target_rate"))
            if rate is None:
                continue
            best.setdefault(row["group"], {}).setdefault(int(rate), []).append(
                (num(row["p99_us"]), num(row["goodput"])))
    result = {}
    for group, rates in best.items():
        passing = [rate for rate, samples in rates.items()
                   if all(p99 is not None and p99 <= 5000 for p99, _ in samples)]
        if passing:
            rate = max(passing)
            result[group] = (rate, median(g for _, g in rates[rate] if g))
    return result, {}, "+".join(hybrid)


def tls(results, arch):
    path = results / ("v8_sm120_tls_handshake.csv" if arch == "sm_120" else "v8_sm89_cupqc_tls.csv")
    rows = read(path)
    hybrid = pick(rows, "mode", "hykem_async_tls_sla")
    data = defaultdict(list)
    for row in rows:
        if int(row["concurrency"]) != 128:
            continue
        p99 = num(row["p99_us"])
        if p99 is None:
            continue
        data[row["group"], row["mode"]].append(p99)
    return {key: median(values) for key, values in data.items()}, hybrid


def rtt(results):
    path = results / "v8_sm120_tls_rtt.csv"
    rows = read(path)
    hybrid = pick(rows, "mode", "hykem_async_tls_sla")
    letter_of = {name: letter for letter, name in GROUPS.items()}
    data = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["mode"] != hybrid:
            continue
        rtt_ms = int(num(row["rtt_ms"]) or 0)
        for key in ("p99_us", "server_negotiation_p99_us"):
            value = num(row.get(key))
            if value is not None:
                data[letter_of[row["group"]], key][rtt_ms].append(value)
    return {outer: {inner: median(values) for inner, values in inner_map.items()}
            for outer, inner_map in data.items()}, hybrid


# ---------------------------------------------------------------- figures

def figure_rtt(out, tag, data, hybrid):
    groups = [group for group in ("A", "B") if (group, "p99_us") in data]
    figure, axes = plt.subplots(1, len(groups), figsize=(4.1 * len(groups), 3.0), squeeze=False)
    for axis, group in zip(axes[0], groups):
        rounds = sorted(data[group, "p99_us"])
        wall = [data[group, "p99_us"][value] / 1000 for value in rounds]
        negotiation = [data[group, "server_negotiation_p99_us"][value] / 1000 for value in rounds]
        axis.plot(rounds, wall, "o-", color="#C44E52", label="handshake p99")
        axis.plot(rounds, negotiation, "s--", color="#4C72B0", label="server negotiation p99")
        axis.set_xticks(rounds)
        axis.set_xlabel("injected one-way RTT per flight (ms)")
        axis.set_ylabel("latency (ms)")
        axis.set_title(f"Group {group} · 128 concurrent · {hybrid}")
        axis.grid(alpha=0.25, linestyle=":")
        axis.legend(frameon=False, loc="lower right")
    figure.suptitle(f"sm_120 TLS 1.3 latency under controlled link RTT ({tag})", fontweight="bold")
    figure.tight_layout()
    rows = ["\\begin{tabular}{llrrr}", "\\toprule",
            "Group & RTT (ms) & handshake p99 (ms) & negotiation p99 (ms) & share (\\%) \\\\", "\\midrule"]
    for group in groups:
        for value in sorted(data[group, "p99_us"]):
            wall = data[group, "p99_us"][value]
            negotiation = data[group, "server_negotiation_p99_us"].get(value)
            share = 100 * negotiation / wall if negotiation and wall else float("nan")
            rows.append(f"{group} & {value} & {wall / 1000:.2f} & {negotiation / 1000:.2f} & {share:.1f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    save(figure, out / "fig6_tls_rtt", "\n".join(rows),
         f"TLS 1.3 handshake and server-negotiation p99 versus injected RTT on RTX 5090 (sm_120, {hybrid}).")


def figure_scaling(out, tag, stages, ratios, arrived, baselines, policy, tls_data, hybrid):
    figure, axes = plt.subplots(2, 3, figsize=(12.8, 7.4))
    order = [GROUPS[letter] for letter in "ABC"]
    short = {"A": "A · ML-KEM-768", "B": "B · ML-KEM-768", "C": "C · ML-KEM-1024"}
    letters = {value: key for key, value in GROUPS.items()}

    # (1) transfer stages at B=128
    axis = axes[0][0]
    positions, labels = [], []
    width = 0.36
    for index, group in enumerate(order):
        base = index * 2.4
        for offset, arch in enumerate(("sm_89", "sm_120")):
            stages_arch = stages[arch].get(group, {})
            value = (stages_arch.get("h2d_us") or 0) + (stages_arch.get("d2h_us") or 0)
            axis.bar(base + offset * width, value, width, color=COLORS[arch], hatch=HATCH[arch],
                     edgecolor="white", label="4070 Ti SUPER" if index == 0 and offset == 0 else
                     ("RTX 5090" if index == 0 and offset == 1 else None))
        positions.append(base + width / 2)
        labels.append(short[letters[group]])
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("H2D + D2H at B=128 (µs)")
    axis.set_title("(a) Key-share transfer")
    axis.legend(frameon=False, fontsize=7.5)
    axis.grid(axis="y", alpha=0.25, linestyle=":")

    # (2) kernel at B=128
    axis = axes[0][1]
    positions, labels = [], []
    for index, group in enumerate(order):
        base = index * 2.4
        for offset, arch in enumerate(("sm_89", "sm_120")):
            value = stages[arch].get(group, {}).get("kernel_us") or 0
            axis.bar(base + offset * width, value, width, color=COLORS[arch], hatch=HATCH[arch],
                     edgecolor="white")
        positions.append(base + width / 2)
        labels.append(short[letters[group]])
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("ML-KEM kernel at B=128 (µs)")
    axis.set_title("(b) Isolated kernel")
    axis.grid(axis="y", alpha=0.25, linestyle=":")

    # (3) closed-batch GPU/CPU ratio
    axis = axes[0][2]
    markers = {"A": "o", "C": "s"}
    for arch in ("sm_89", "sm_120"):
        for letter in ("A", "C"):
            group = GROUPS[letter]
            points = sorted((batch, value) for (name, batch), value in ratios[arch].items() if name == group)
            if not points:
                continue
            axis.plot([p[0] for p in points], [p[1] for p in points], marker=markers[letter],
                      color=COLORS[arch], linestyle="-" if arch == "sm_120" else "--", markersize=4,
                      label=f"{letters[group]} · {'5090' if arch == 'sm_120' else '4070 Ti S'}")
    axis.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xscale("log", base=2)
    axis.set_xlabel("batch size")
    axis.set_ylabel("GPU graph / CPU p50 ratio")
    axis.set_title("(c) Closed-batch crossover")
    axis.legend(frameon=False, fontsize=7)
    axis.grid(alpha=0.25, linestyle=":")

    # (4) crossover batch
    axis = axes[1][0]
    for index, arch in enumerate(("sm_89", "sm_120")):
        crossings = []
        for letter in ("A", "B", "C"):
            group = GROUPS[letter]
            candidates = sorted(batch for (name, batch), value in ratios[arch].items()
                                if name == group and value < 1.0)
            crossings.append(candidates[0] if candidates else 0)
        positions = [index * 4 + offset for offset in range(3)]
        axis.bar(positions, crossings, 0.7, color=COLORS[arch], hatch=HATCH[arch], edgecolor="white",
                 label="4070 Ti SUPER" if index == 0 else "RTX 5090")
        for position, value in zip(positions, crossings):
            axis.text(position, value + 0.4, f"{int(value)}" if value else "none",
                      ha="center", fontsize=7.5)
    axis.set_xticks([0.5 + index * 4 for index in range(2)])
    axis.set_xticklabels(["4070 Ti SUPER", "RTX 5090"])
    axis.set_ylim(0, 19)
    axis.set_ylabel("first batch where GPU is faster")
    axis.set_title("(d) Closed-batch crossover point")
    axis.legend(frameon=False, fontsize=7)

    # (5) sustainable throughput, Steady 5 ms
    axis = axes[1][1]
    positions, labels = [], []
    for index, letter in enumerate("ABC"):
        base = index * 2.4
        for offset, arch in enumerate(("sm_89", "sm_120")):
            value, _ = arrived[arch].get(GROUPS[letter], (0, 0))
            axis.bar(base + offset * width, value / 1000, width, color=COLORS[arch], hatch=HATCH[arch],
                     edgecolor="white")
        positions.append(base + width / 2)
        labels.append(short[letter])
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("sustainable offered rate (k/s)")
    axis.set_title("(e) Open loop · Steady · SLA 5 ms")
    axis.grid(axis="y", alpha=0.25, linestyle=":")

    # (6) TLS p99 at 128 concurrency
    axis = axes[1][2]
    positions, labels = [], []
    for index, letter in enumerate("ABC"):
        base = index * 2.6
        for offset, arch in enumerate(("sm_89", "sm_120")):
            value = tls_data[arch][0].get((GROUPS[letter], tls_data[arch][1]))
            axis.bar(base + offset * width, (value or 0) / 1000, width, color=COLORS[arch], hatch=HATCH[arch],
                     edgecolor="white")
        positions.append(base + width / 2)
        labels.append(short[letter])
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=8)
    axis.set_ylabel("TLS p99 at 128 concurrent (ms)")
    axis.set_title("(f) Full TLS 1.3")
    axis.grid(axis="y", alpha=0.25, linestyle=":")

    figure.suptitle(f"Generation scaling on the same policies: Ada sm_89 (WSL2) versus Blackwell sm_120 ({tag})",
                    fontweight="bold", y=0.995)
    figure.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.09, wspace=0.28, hspace=0.42)

    rows = ["\\begin{tabular}{lrrrr}", "\\toprule",
            "Metric & 4070 Ti SUPER (sm_89) & RTX 5090 (sm_120) & change & \\\\", "\\midrule"]
    for group in order:
        old, new = stages["sm_89"].get(group, {}), stages["sm_120"].get(group, {})
        for key, label in (("h2d_us", "H2D"), ("d2h_us", "D2H"), ("kernel_us", "kernel")):
            before, after = old.get(key), new.get(key)
            if before and after:
                rows.append(f"{letters[group]} {label} B=128 (µs) & {before:.1f} & {after:.1f} & "
                            f"{100 * (after / before - 1):+.1f}\\% & \\\\")
    for letter in ("A", "B", "C"):
        group = GROUPS[letter]
        before, _ = arrived["sm_89"].get(group, (0, 0))
        after, _ = arrived["sm_120"].get(group, (0, 0))
        rows.append(f"{letter} sustainable Steady/5 ms (k/s) & {before / 1000:.0f} & {after / 1000:.0f} & "
                    f"{100 * (after / before - 1):+.1f}\\% & \\\\" if before else
                    f"{letter} sustainable Steady/5 ms (k/s) & - & {after / 1000:.0f} & - & \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    save(figure, out / "fig7_arch_scaling_sm89_vs_sm120", "\n".join(rows),
         f"Cross-generation scaling of transfer, kernel, closed crossover, open-loop throughput and TLS p99 "
         f"between Ada sm_89 and Blackwell sm_120 under the {policy} policy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tag", default="v8_sm120")
    args = parser.parse_args()
    out = args.out_dir or args.results_dir / "figures_sm120"
    out.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                                "pdf.fonttype": 42, "axes.titleweight": "bold", "legend.fontsize": 8})

    stages = {arch: events(args.results_dir, arch) for arch in ("sm_89", "sm_120")}

    ratios = {arch: closed(args.results_dir, arch) for arch in ("sm_89", "sm_120")}
    arrived, baselines, policy = {}, {}, ""
    for arch in ("sm_89", "sm_120"):
        arrived[arch], baselines[arch], policy = open_loop(args.results_dir, arch)
    tls_data = {arch: tls(args.results_dir, arch) for arch in ("sm_89", "sm_120")}
    rtt_data, hybrid = rtt(args.results_dir)

    figure_rtt(out, args.tag, rtt_data, hybrid)
    figure_scaling(out, args.tag, stages, ratios, arrived, baselines, policy, tls_data, hybrid)
    print(f"{args.tag} → {out} (fig6_tls_rtt, fig7_arch_scaling_sm89_vs_sm120)")


if __name__ == "__main__":
    main()
