#!/usr/bin/env python3
"""Render the HyKEM paper figures and matching booktabs fragments from one run."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
import numpy as np


GROUPS = {
    "A": "X25519MLKEM768",
    "B": "SecP256r1MLKEM768",
    "C": "SecP384r1MLKEM1024",
}
BUCKETS = (1, 4, 8, 16, 32, 64, 128)
SCENARIOS = ("Steady", "Burst", "Load-Shift")
SLAS = (1000, 2000, 5000)
CONCURRENCIES = (64, 128, 256)
CPU, GRAPH, FULL = "cpu_avx2_mt", "gpu_overlap_graph", "gpu_full_graph"
REUSE = "sla_hybrid_reuse_a"
TLS_MODES = ("native_openssl_tls", "hykem_async_tls_fixed", "hykem_async_tls_sla")
STAGE_FIELDS = ("t_pre_us", "t_x_us", "t_g_us", "t_k_us", "t_post_us")
GPU_FIELDS = ("hash_us", "matrix_gen_us", "noise_us", "ntt_fused_us")
STAGE_LABELS = (r"$T_{pre}$ Pack", r"$T_x$ ECDHE", r"$T_g$ GPU", r"$T_k$ HKDF", r"$T_{post}$ Finish")
GPU_LABELS = ("Hash", "MatrixGen", "NoiseDecode", "NTT-Fused", "Transfer, cleanup, boundaries")
STAGE_COLORS = ("#597B97", "#006B66", "#E0A02B", "#8E5BA0", "#C6CDD5")
GROUP_COLORS = ("#145D92", "#A54400", "#007963")
POLICY_COLORS = ("#44546A", "#007C72", "#AF5400")
FILES = {
    "closed": "groups_overlap.csv",
    "open": "open_loop.csv",
    "tls": "tls_handshake.csv",
    **{group: f"group_{group.lower()}_ncu_events.csv" for group in GROUPS},
}
CUPQC_FILES = {
    "events": "cupqc_events.csv",
    "closed": "cupqc_overlap.csv",
    "open": "cupqc_open_loop.csv",
    "tls": "cupqc_tls.csv",
}
CUPQC_ROUTES = ("CPU", "HyKEM (cuda_v2)", "HyKEM (cuPQC)")
CUPQC_IMPLS = ("cuda_v2", "cupqc_async")
CUPQC_CLOSED = ((CPU, "liboqs_avx2"), *((GRAPH, impl) for impl in CUPQC_IMPLS))
CUPQC_POLICIES = (CPU, "sla_hybrid_cuda_v2", "sla_hybrid_cupqc")
CUPQC_TLS = ("native_openssl_tls", "hykem_async_tls_sla_cuda_v2", "hykem_async_tls_sla_cupqc")
CUPQC_WORKLOADS = ("Closed\nB=128", "Steady\n5 ms", "Burst\n5 ms", "TLS\n128")


def input_files(results, arch, revision):
    suffix = arch.replace("_", "")
    if revision:
        tags = [f"{revision}_{suffix}"]
    else:
        pattern = re.compile(rf"(v(\d+)_{suffix})_groups_overlap\.csv")
        matches = [pattern.fullmatch(path.name) for path in results.glob(f"v*_{suffix}_groups_overlap.csv")]
        tags = [m[1] for m in sorted((m for m in matches if m), key=lambda m: int(m[2]), reverse=True)]
    for tag in tags:
        paths = {key: results / f"{tag}_{name}" for key, name in FILES.items()}
        missing = [path.name for path in paths.values() if not path.is_file()]
        if not missing:
            return tag, paths
        if revision:
            raise ValueError(f"missing {tag} inputs: {', '.join(missing)}")
    raise ValueError(f"no complete {arch} result set in {results}")


def cupqc_inputs(results, tag, required=False):
    paths = {key: results / f"{tag}_{name}" for key, name in CUPQC_FILES.items()}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if not missing:
        return paths
    if required or len(missing) < len(paths):
        raise ValueError(f"missing {tag} cuPQC inputs: {', '.join(missing)}")
    return None


def latest_cupqc_tag(results, arch):
    suffix = arch.replace("_", "")
    pattern = re.compile(rf"(v(\d+)_{suffix})_cupqc_events\.csv")
    matches = [pattern.fullmatch(path.name) for path in results.glob(f"v*_{suffix}_cupqc_events.csv")]
    tags = sorted((match for match in matches if match), key=lambda match: int(match[2]), reverse=True)
    for match in tags:
        tag = match[1]
        if all((results / f"{tag}_{name}").is_file() for name in CUPQC_FILES.values()):
            return tag
    raise ValueError(f"no complete {arch} cuPQC comparison in {results}")


def read_csv(path, fields):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        missing = set(fields) - set(headers)
        if missing or len(headers) != len(set(headers)):
            raise ValueError(f"{path}: missing required fields {sorted(missing)} or repeated headers")
        rows = list(reader)
    if not rows or any(None in row or any(row[field] in (None, "") for field in fields) for row in rows):
        raise ValueError(f"{path}: empty data or malformed rows")
    return rows


def number(row, field, positive=False):
    value = float(row[field])
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {field}={row[field]} in row {row}")
    return value


def rounds(index, key, expected):
    data = index.get(key, {})
    if set(data) != set(range(1, expected + 1)):
        raise ValueError(f"expected rounds 1–{expected} for {key}, received {sorted(data)}")
    return [data[i] for i in range(1, expected + 1)]


def insert(index, key, sample, row):
    if sample < 1 or sample in index[key]:
        raise ValueError(f"invalid or duplicate round/replay {sample} for {key}")
    index[key][sample] = row


def mid(rows, field, positive=False):
    return median(number(row, field, positive) for row in rows)


def closed_data(path, main_run=True):
    paired_path = GRAPH if main_run else FULL
    fields = ("group", "path", "batch", "round", "batches", "cpu_affinity", "requests_per_s", "p50_us")
    rows = read_csv(path, (*fields, *STAGE_FIELDS) if main_run else fields)
    index = defaultdict(dict)
    for row in rows:
        if row["path"] in (CPU, paired_path):
            key = row["group"], int(row["batch"]), row["path"]
            if key[0] not in GROUPS.values() or key[1] not in BUCKETS:
                raise ValueError(f"{path}: unknown group or batch in {key}")
            insert(index, key, int(row["round"]), row)
    groups = set(GROUPS.values()) if main_run else {group for group, _, mode in index if mode == FULL}
    if not groups:
        raise ValueError(f"{path}: missing {FULL} measurements")
    result = {}
    for group in groups:
        for batch in BUCKETS:
            cpu, alternate = (rounds(index, (group, batch, mode), 7) for mode in (CPU, paired_path))
            # Pairs must come from the same group, bucket, round, and sample budget.
            for first, second in zip(cpu, alternate):
                first_budget = first["cpu_affinity"], int(first["batches"])
                second_budget = second["cpu_affinity"], int(second["batches"])
                if first_budget != second_budget or first_budget[1] <= 0:
                    raise ValueError(f"{path}: unmatched CPU affinity or batch count for {group}, B={batch}")
            result[group, batch] = cpu, alternate
    masks = {row["cpu_affinity"] for pair in result.values() for mode in pair for row in mode}
    if len(masks) != 1:
        raise ValueError(f"{path}: multiple CPU budgets in the closed-batch grid")
    return result, next(iter(masks))


def stages_data(paths, batch):
    elapsed = (*GPU_FIELDS, "h2d_us", "kernel_us", "d2h_us", "device_clean_us", "cleanse_us")
    result = {}
    for group in GROUPS:
        rows = read_csv(paths[group], ("batch", "replay", *elapsed))
        index = defaultdict(dict)
        for row in rows:
            insert(index, int(row["batch"]), int(row["replay"]), row)
        replays = rounds(index, batch, len(index.get(batch, {})))
        if len(replays) < 2:
            raise ValueError(f"{paths[group]}: expected multiple replays for B={batch}")
        times = {field: mean(number(row, field) for row in replays) for field in elapsed}
        powers = [times[field] for field in GPU_FIELDS]
        total = sum(times[field] for field in ("h2d_us", "kernel_us", "d2h_us"))
        total += times["device_clean_us"] or times["cleanse_us"]
        remaining = total - sum(powers)
        if any(value <= 0 for value in powers) or remaining < 0:
            raise ValueError(f"{paths[group]}: inconsistent fused CUDA Event intervals for B={batch}")
        result[group] = len(replays), total, [*powers, remaining]
    return result


def open_data(path, arch):
    fields = ("arch", "group", "scenario", "sla_us", "policy", "target_rate", "round", "sustainable", "goodput", "p99_us")
    index = defaultdict(dict)
    rates = defaultdict(set)
    for row in read_csv(path, fields):
        group, scene, sla, mode = row["group"], row["scenario"], int(row["sla_us"]), row["policy"]
        if row["arch"] != arch or group not in GROUPS.values() or scene not in SCENARIOS or sla not in SLAS:
            raise ValueError(f"{path}: unexpected architecture, group, scenario, or SLA in {row}")
        rate = int(row["target_rate"])
        if rate <= 0 or row["sustainable"] not in ("0", "1") or (row["sustainable"] == "1"
                and (number(row, "p99_us") > sla or number(row, "goodput") <= 0)):
            raise ValueError(f"{path}: inconsistent sustainability result in {row}")
        key = group, scene, sla, mode
        rates[key].add(rate)
        insert(index, (*key, rate), int(row["round"]), row)
    best = {}
    for group, name in GROUPS.items():
        modes = (CPU, "sla_hybrid", "fixed_batch_gpu") if group == "A" else (CPU, "sla_hybrid_calibrated", REUSE)
        for scene in SCENARIOS:
            for sla in SLAS:
                grid = rates[name, scene, sla, CPU]
                if not grid:
                    raise ValueError(f"{path}: missing offered-rate grid for {group}, {scene}, {sla} µs")
                for role, mode in zip(("CPU", "SLA", "Control"), modes):
                    key = name, scene, sla, mode
                    if rates[key] != grid:
                        raise ValueError(f"{path}: non-matching offered-rate grid for {key}")
                    points = [(rate, rounds(index, (*key, rate), 3)) for rate in sorted(grid)]
                    passed = [(rate, rows) for rate, rows in points if all(row["sustainable"] == "1" for row in rows)]
                    if passed:
                        rate, rows = passed[-1]
                        value = rate / 1000, mid(rows, "goodput") / 1000, mid(rows, "p99_us") / 1000
                    else:
                        value = None
                    best[group, scene, sla, role] = value
    return best


def tls_data(path):
    fields = ("group", "mode", "round", "concurrency", "connections", "cpu_affinity", "workers",
              "handshakes_per_s", "p50_us", "negotiation_p50_us", "cpu_us_per_handshake",
              "process_cpu_us_per_handshake")
    index = defaultdict(dict)
    for row in read_csv(path, fields):
        key = row["group"], int(row["concurrency"]), row["mode"]
        if key[0] not in GROUPS.values() or key[1] not in CONCURRENCIES or key[2] not in TLS_MODES:
            raise ValueError(f"{path}: unexpected TLS group, concurrency, or mode in {key}")
        if int(row["connections"]) < key[1] or int(row["workers"]) <= 0:
            raise ValueError(f"{path}: inconsistent TLS workload for {key}")
        insert(index, key, int(row["round"]), row)
    result = {}
    for letter, group in GROUPS.items():
        for concurrency in CONCURRENCIES:
            all_modes = [rounds(index, (group, concurrency, mode), 5) for mode in TLS_MODES]
            budgets = {(row["workers"], row["cpu_affinity"], row["connections"]) for mode in all_modes for row in mode}
            if len(budgets) != 1:
                raise ValueError(f"{path}: TLS modes do not have the same CPU budget and connection count")
            for mode, rows in zip(TLS_MODES, all_modes):
                latency = mid(rows, "p50_us", positive=True)
                negotiation = mid(rows, "negotiation_p50_us") / latency * 100
                result[letter, concurrency, mode] = (
                    mid(rows, "handshakes_per_s", positive=True), negotiation,
                    mid(rows, "cpu_us_per_handshake", positive=True), mid(rows, "process_cpu_us_per_handshake", positive=True),
                )
    return result


def cupqc_events(path):
    fields = ("group", "implementation", "batch", "replay", "kernel_us", "workspace_bytes_per_request",
              "cpu_affinity")
    index = defaultdict(dict)
    masks = set()
    for row in read_csv(path, fields):
        key = row["group"], int(row["batch"]), row["implementation"]
        if key[0] not in GROUPS.values() or key[1] not in BUCKETS or key[2] not in CUPQC_IMPLS:
            raise ValueError(f"{path}: unexpected CUDA Event workload in {key}")
        masks.add(row["cpu_affinity"])
        insert(index, key, int(row["replay"]), row)
    if len(masks) != 1 or len(next(iter(masks)).split(",")) != 4:
        raise ValueError(f"{path}: cuPQC comparison requires one four-core mask")
    result = {}
    for letter, group in GROUPS.items():
        for batch in BUCKETS:
            count = len(index[group, batch, CUPQC_IMPLS[0]])
            if count < 2:
                raise ValueError(f"{path}: expected multiple CUDA Event replays for {group}, B={batch}")
            for impl in CUPQC_IMPLS:
                samples = rounds(index, (group, batch, impl), count)
                workspace = {number(row, "workspace_bytes_per_request") for row in samples}
                if len(workspace) != 1:
                    raise ValueError(f"{path}: varying workspace for {group}, B={batch}, {impl}")
                result[letter, batch, impl] = mid(samples, "kernel_us", positive=True), workspace.pop(), count
    return result, masks.pop()


def cupqc_closed(path, affinity):
    fields = ("group", "path", "implementation", "batch", "round", "batches", "cpu_affinity",
              "requests_per_s", "p99_us")
    index = defaultdict(dict)
    for row in read_csv(path, fields):
        route = row["path"], row["implementation"]
        key = row["group"], int(row["batch"]), route
        if key[0] not in GROUPS.values() or key[1] not in BUCKETS or route not in CUPQC_CLOSED:
            raise ValueError(f"{path}: unexpected closed workload in {key}")
        if row["cpu_affinity"] != affinity or int(row["batches"]) <= 0:
            raise ValueError(f"{path}: different CPU mask or invalid sample count")
        insert(index, key, int(row["round"]), row)
    result = {}
    for letter, group in GROUPS.items():
        for batch in BUCKETS:
            routes = [rounds(index, (group, batch, route), 7) for route in CUPQC_CLOSED]
            if any(len({row["batches"] for row in trial}) != 1 for trial in zip(*routes)):
                raise ValueError(f"{path}: unmatched batch counts for {group}, B={batch}")
            if batch == 128:
                for label, samples in zip(CUPQC_ROUTES, routes):
                    result[letter, label] = mid(samples, "requests_per_s", positive=True), mid(samples, "p99_us"), None
    return result


def cupqc_open(path, arch, affinity):
    fields = ("arch", "group", "scenario", "sla_us", "policy", "target_rate", "round", "sustainable",
              "goodput", "p99_us", "cpu_affinity")
    index = defaultdict(dict)
    rates = defaultdict(set)
    for row in read_csv(path, fields):
        group, scene, sla, policy = row["group"], row["scenario"], int(row["sla_us"]), row["policy"]
        key = group, scene, sla, policy
        if (row["arch"] != arch or group not in GROUPS.values() or scene not in SCENARIOS
                or sla not in SLAS or policy not in CUPQC_POLICIES):
            raise ValueError(f"{path}: unexpected open-loop workload in {key}")
        if row["cpu_affinity"] != affinity:
            raise ValueError(f"{path}: different CPU mask in {key}")
        rate = int(row["target_rate"])
        if rate <= 0 or row["sustainable"] not in ("0", "1") or (row["sustainable"] == "1"
                and (number(row, "p99_us", positive=True) > sla or number(row, "goodput") <= 0)):
            raise ValueError(f"{path}: inconsistent sustainability result in {row}")
        rates[key].add(rate)
        insert(index, (*key, rate), int(row["round"]), row)
    result = {}
    for letter, group in GROUPS.items():
        for scene in SCENARIOS:
            for sla in SLAS:
                grid = rates[group, scene, sla, CPU]
                if not grid:
                    raise ValueError(f"{path}: missing offered-rate grid for {group}, {scene}, {sla} µs")
                for label, policy in zip(CUPQC_ROUTES, CUPQC_POLICIES):
                    key = group, scene, sla, policy
                    if rates[key] != grid:
                        raise ValueError(f"{path}: non-matching offered-rate grid for {key}")
                    best = None
                    for rate in sorted(grid):
                        samples = rounds(index, (*key, rate), 3)
                        if all(row["sustainable"] == "1" for row in samples):
                            best = mid(samples, "goodput"), mid(samples, "p99_us"), rate
                    result[letter, scene, sla, label] = best
    return result


def cupqc_tls(path, affinity):
    fields = ("group", "mode", "round", "concurrency", "connections", "cpu_affinity", "workers",
              "handshakes_per_s", "p99_us")
    index = defaultdict(dict)
    for row in read_csv(path, fields):
        key = row["group"], int(row["concurrency"]), row["mode"]
        if key[0] not in GROUPS.values() or key[1] not in CONCURRENCIES or key[2] not in CUPQC_TLS:
            raise ValueError(f"{path}: unexpected TLS workload in {key}")
        if int(row["connections"]) < key[1] or row["cpu_affinity"] != affinity or int(row["workers"]) != 4:
            raise ValueError(f"{path}: different CPU budget or invalid connection count for {key}")
        insert(index, key, int(row["round"]), row)
    result = {}
    for letter, group in GROUPS.items():
        for concurrency in (64, 128):
            routes = [rounds(index, (group, concurrency, mode), 5) for mode in CUPQC_TLS]
            if len({row["connections"] for route in routes for row in route}) != 1:
                raise ValueError(f"{path}: unmatched TLS connection counts for {group}, C={concurrency}")
            if concurrency == 128:
                for label, samples in zip(CUPQC_ROUTES, routes):
                    result[letter, label] = mid(samples, "handshakes_per_s", positive=True), mid(samples, "p99_us"), None
    return result


def bootstrap(pair, rng):
    cpu, candidate = pair
    data = np.array([
        [number(gpu, "requests_per_s", True) / number(host, "requests_per_s", True),
         number(host, "p50_us", True) / number(gpu, "p50_us", True)]
        for host, gpu in zip(cpu, candidate)
    ])
    indices = rng.integers(0, len(data), size=(20_000, len(data)))
    draws = np.median(data[indices], axis=1)
    lower, upper = np.quantile(draws, (0.025, 0.975), axis=0)
    return np.stack((np.median(data, axis=0), lower, upper), axis=1)


def booktabs(headers, rows):
    spec = "l" + "r" * (len(headers) - 1)
    return "\n".join([rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule",
                      *(" & ".join(map(str, row)) + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}"])


def axes_style(ax, both=False):
    ax.set_axisbelow(True)
    ax.grid(axis="both" if both else "y", color="#C9CFD4", linewidth=0.65, alpha=0.65)


def legend_panel(ax, handles, ncols):
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncols=ncols, frameon=False)


def save(figure, destination, text, title, tag):
    figure.savefig(destination.with_suffix(".pdf"), metadata={"Title": title, "Subject": tag})
    figure.savefig(destination.with_suffix(".png"), dpi=360)
    destination.with_suffix(".tex").write_text(
        f"% {title}\n% HyKEM inputs {tag}. In the preamble use \\usepackage{{booktabs}}.\n{text}\n", encoding="utf-8"
    )
    plt.close(figure)


def figure_stages(out, tag, closed, events, batches, diagnostic_batch):
    title = "Hybrid Graph phase intervals"
    figure = plt.figure(figsize=(12.1, 6.9), layout="constrained")
    grid = figure.add_gridspec(4, 3, height_ratios=(2.4, 0.28, 1.43, 0.28))
    figure.suptitle(title)
    host_table, gpu_table = [], []
    for i, (letter, group) in enumerate(GROUPS.items()):
        ax = figure.add_subplot(grid[0, i])
        axes_style(ax)
        counts = np.arange(len(batches))
        values = [closed[group, batch][1] for batch in batches]
        stages = np.array([[mid(rows, field) for field in STAGE_FIELDS] for rows in values])
        p50 = [mid(rows, "p50_us", True) for rows in values]
        bottom = np.zeros(len(counts))
        for data, label, color in zip(stages.T / 1000, STAGE_LABELS, STAGE_COLORS):
            ax.bar(counts, data, bottom=bottom, width=0.65, color=color, label=label)
            bottom += data
        ax.scatter(counts, np.array(p50) / 1000, marker="D", s=26, color="#182228",
                   edgecolor="white", linewidth=0.45, label="Wall p50", zorder=5)
        ax.set(title=f"Group {letter} · {group}", xlabel="Batch size", ylabel="Interval (ms)")
        ax.set_xticks(counts, batches)
        for batch, row, latency in zip(batches, stages, p50):
            host_table.append([letter, batch, *(f"{val:.2f}" for val in row), f"{latency:.2f}"])
    handles, _ = ax.get_legend_handles_labels()
    legend_panel(figure.add_subplot(grid[1, :]), handles, 6)

    gpu = figure.add_subplot(grid[2, :])
    axes_style(gpu, True)
    intervals = np.array([events[letter][2] for letter in GROUPS])
    shares = intervals / intervals.sum(axis=1, keepdims=True) * 100
    left = np.zeros(len(GROUPS))
    for share, label, color in zip(shares.T, GPU_LABELS, (*STAGE_COLORS[:4], STAGE_COLORS[4])):
        gpu.barh(list(GROUPS), share, left=left, color=color, height=0.58, label=label)
        left += share
    gpu.invert_yaxis()
    gpu.set(xlim=(0, 100), xlabel="Share of CUDA Event interval (%)", ylabel="Group",
            title=f"Fused stages · independent CUDA Event replays at B={diagnostic_batch}")
    gpu.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    handles, _ = gpu.get_legend_handles_labels()
    legend_panel(figure.add_subplot(grid[3, :]), handles, 5)
    figure.supxlabel(tag + r" · $T_x$ and $T_g$ overlap. Host stacks sum measured phase intervals.", fontsize=9)
    for letter, share in zip(GROUPS, shares):
        count, total, phases = events[letter]
        gpu_table.append([letter, diagnostic_batch, count, *(f"{value:.2f} ({pct:.1f})" for value, pct in zip(phases, share)),
                          f"{total:.2f}"])
    host_tex = booktabs(["Group", "$B$", "$T_{pre}$", "$T_x$", "$T_g$", "$T_k$", "$T_{post}$", "Wall p50"], host_table)
    gpu_tex = booktabs(["Group", "$B$", "Replays", "Hash", "MatrixGen", "Noise", "NTT-Fused", "Remainder", "Total"], gpu_table)
    save(figure, out / "fig1_stage_breakdown", "% First table uses microseconds. T_x and T_g overlap.\n" + host_tex
         + "\n\n% GPU values are microseconds (percent of device interval).\n" + gpu_tex, title, tag)


def figure_speedup(out, tag, closed, full):
    title = "Closed-batch speedup relative to CPU"
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
    figure.suptitle(title)
    rng = np.random.default_rng(10024)
    table = []
    for name, data, marker, style in (("Graph", closed, "o", "-"), ("Full offload", full, "s", "--")):
        if data is None:
            continue
        for (letter, group), color in zip(GROUPS.items(), GROUP_COLORS):
            if (group, BUCKETS[0]) not in data:
                continue
            measures = np.array([bootstrap(data[group, batch], rng) for batch in BUCKETS])
            for j, ax in enumerate(axes):
                point, lower, upper = measures[:, j, :].T
                ax.plot(BUCKETS, point, label=f"{name} · Group {letter}", color=color,
                        linestyle=style, marker=marker, linewidth=1.7, markersize=4.4)
                ax.fill_between(BUCKETS, lower, upper, color=color, alpha=0.12, linewidth=0)
            for batch, item in zip(BUCKETS, measures):
                table.append([letter, batch, name, *(f"{m:.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in item)])
    for ax, metric in zip(axes, ("Throughput", "Latency p50")):
        axes_style(ax, True)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUCKETS, BUCKETS)
        ax.set(title=metric, xlabel="Batch size", ylabel="Speedup (×)", xlim=(0.88, 146))
        ax.axhline(1, color="#424B51", linestyle=":", linewidth=1)
    axes[0].legend(frameon=False, loc="best", ncols=2 if full else 1)
    footnote = f"{tag} · 95% percentile intervals from 20,000 bootstrap resamples of seven round pairs."
    if full is not None:
        footnote += " Full offload uses the CPU control from its independent experiment."
    figure.supxlabel(footnote, fontsize=9)
    save(figure, out / "fig2_closed_speedup", "% Median paired speedup [95% percentile-bootstrap interval].\n"
         + booktabs(["Group", "$B$", "Route", "Throughput speedup", "p50 speedup"], table), title, tag)


def figure_open(out, tag, best):
    title = "Open-loop SLA capacity"
    figure = plt.figure(figsize=(12.2, 10.5), layout="constrained")
    grid = figure.add_gridspec(6, 3, height_ratios=(1, 1, 0.20, 1, 1, 0.20))
    figure.suptitle(title)
    fields = ((1, "Goodput (k req/s)"), (2, "p99 latency (ms)"))
    overview_axes, focus_axes = {}, {}
    group_positions = [np.arange(3) + 4 * i for i in range(3)]
    for column, scene in enumerate(SCENARIOS):
        for row, (index, label) in enumerate(fields):
            ax = figure.add_subplot(grid[row, column], sharey=overview_axes.get(row))
            axes_style(ax)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda tick, _: f"{tick:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            for letter, positions in zip(GROUPS, group_positions):
                for kind, color, marker in zip(("CPU", "SLA"), POLICY_COLORS, ("o", "s")):
                    values = [best[letter, scene, sla, kind] for sla in SLAS]
                    data = [point[index] if point else np.nan for point in values]
                    ax.plot(positions, data, marker=marker, color=color, label=kind if letter == "A" else "_nolegend_")
                if index == 2:
                    ax.plot(positions, np.asarray(SLAS) / 1000, color="#596169", linewidth=0.9, linestyle=":",
                            label="SLA limit" if letter == "A" else "_nolegend_")
            ax.set_xticks(np.concatenate(group_positions), [f"{group}·{sla // 1000}" for group in GROUPS for sla in SLAS])
            if column == 0:
                overview_axes[row] = ax
                ax.set_ylabel(label)
                if row == 1:
                    overview_handles, _ = ax.get_legend_handles_labels()
            if row == 0:
                ax.set_title(scene)
            else:
                ax.set_xlabel("Group · SLA (ms)")

        for row, (index, label) in enumerate(fields):
            ax = figure.add_subplot(grid[3 + row, column], sharey=focus_axes.get(row))
            axes_style(ax)
            positions = np.arange(len(SLAS))
            width = 0.30
            for kind, color, offset, plot_label in (("Control", POLICY_COLORS[2], -width / 2, "Reuse A cost table"),
                                                    ("SLA", POLICY_COLORS[1], width / 2, "Calibrated B cost table")):
                values = [best["B", scene, sla, kind] for sla in SLAS]
                ax.bar(positions + offset, [point[index] if point else np.nan for point in values],
                       width=width, color=color, label=plot_label)
            if row == 0:
                ax.set_title(f"Group B · {scene}")
            if column == 0:
                focus_axes[row] = ax
                ax.set_ylabel(label)
                if row == 1:
                    focus_handles, _ = ax.get_legend_handles_labels()
            ax.set_xticks(positions, [str(sla // 1000) for sla in SLAS])
            if row == 1:
                ax.plot(positions, np.asarray(SLAS) / 1000, color="#596169", linewidth=0.9, linestyle=":")
                ax.set_xlabel("SLA (ms)")
    for ax in focus_axes.values():
        ax.set_ylim(bottom=0)
    legend_panel(figure.add_subplot(grid[2, :]), overview_handles, 3)
    legend_panel(figure.add_subplot(grid[5, :]), focus_handles, 2)
    figure.supxlabel(f"{tag} · Medians at the highest offered rate passing all three rounds. "
                     "Missing marks indicate no passing rate.", fontsize=9)
    table = []
    for group in GROUPS:
        for scene in SCENARIOS:
            for sla in SLAS:
                row = [best[group, scene, sla, kind] for kind in ("CPU", "SLA", "Control")]
                visible = row if group == "B" else row[:2] + [None]
                cells = ["{:.2f} / {:.2f} ({:.3f})".format(*point) if point else "--" for point in visible]
                table.append([group, scene, sla // 1000, *cells])
    save(figure, out / "fig3_open_loop", "% Each result gives offered / goodput (p99), in k req/s and milliseconds.\n"
         + booktabs(["Group", "Scenario", "SLA (ms)", "CPU", "SLA (calibrated)", "SLA (reuse A in B)"], table), title, tag)


def figure_tls(out, tag, data):
    title = "End-to-end TLS 1.3 handshakes"
    figure = plt.figure(figsize=(11.9, 8.2), layout="constrained")
    grid = figure.add_gridspec(4, 3, height_ratios=(1, 1, 1, 0.21))
    figure.suptitle(title)
    labels = ("Native OpenSSL", "Async fixed batch", "Async SLA")
    y_labels = ("Handshakes/s", "Negotiation / wall p50 (%)", "Worker CPU / handshake (µs)")
    colors = (POLICY_COLORS[0], POLICY_COLORS[2], POLICY_COLORS[1])
    for column, (letter, group) in enumerate(GROUPS.items()):
        for row, label in enumerate(y_labels):
            ax = figure.add_subplot(grid[row, column])
            axes_style(ax)
            for mode, text, marker, color in zip(TLS_MODES, labels, ("o", "^", "s"), colors):
                ax.plot(CONCURRENCIES, [data[letter, count, mode][row] for count in CONCURRENCIES],
                        label=text, color=color, marker=marker, linewidth=1.7, markersize=5)
            ax.set_xscale("log", base=2)
            ax.set_xticks(CONCURRENCIES, CONCURRENCIES)
            ax.set_xlim(57, 287)
            if row == 0:
                ax.set_title(f"Group {letter} · {group}")
            if row == 1:
                ax.set_ylim(0, 100)
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            if row == 2:
                ax.set_xlabel("Concurrent handshakes")
            if column == 0:
                ax.set_ylabel(label)
    handles, _ = ax.get_legend_handles_labels()
    legend_panel(figure.add_subplot(grid[3, :]), handles, 3)
    figure.supxlabel(f"{tag} · Five-round medians. Negotiation spans ClientHello through ServerHello.", fontsize=9)
    table = []
    for letter in GROUPS:
        for count in CONCURRENCIES:
            for mode, label in zip(TLS_MODES, labels):
                throughput, ratio, workers, process = data[letter, count, mode]
                table.append([letter, count, label, f"{throughput:.0f}", rf"{ratio:.2f}\%", f"{workers:.2f}", f"{process:.2f}"])
    save(figure, out / "fig4_tls_handshakes", "% CPU times are microseconds per handshake. Negotiation share uses the ratio of medians.\n"
         + booktabs(["Group", "Concurrent", "Route", "Handshake/s", "Negotiation share", "Worker CPU", "Process CPU"], table), title, tag)


def figure_cupqc(out, tag, events, closed, arrivals, tls, affinity):
    title = "HyKEM CUDA and NVIDIA cuPQC"
    figure = plt.figure(figsize=(12.0, 9.2), layout="constrained")
    grid = figure.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.17), width_ratios=(1, 1.35))
    figure.suptitle(title)
    kernel_table, end_to_end_table = [], []
    figure_has_gaps = False
    for i, (letter, group) in enumerate(GROUPS.items()):
        kernel = figure.add_subplot(grid[i, 0])
        axes_style(kernel)
        for impl, marker, color in zip(CUPQC_IMPLS, ("o", "s"), POLICY_COLORS[1:]):
            values = [events[letter, batch, impl][0] for batch in BUCKETS]
            kernel.plot(BUCKETS, values, marker=marker, markersize=4, color=color)
        for batch in BUCKETS:
            custom, vendor = (events[letter, batch, impl] for impl in CUPQC_IMPLS)
            kernel_table.append([letter, batch, custom[2], f"{custom[0]:.2f}", f"{vendor[0]:.2f}",
                                 f"{custom[1]:g}", f"{vendor[1]:g}"])
        workspaces = [events[letter, 128, impl][1] / 1024 for impl in CUPQC_IMPLS]
        rank = 1024 if group.endswith("1024") else 768
        kernel.set_title(f"Group {letter} · ML-KEM-{rank}\n"
                         f"Workspace at B=128: {workspaces[0]:.2f} / {workspaces[1]:.2f} KiB per request",
                         loc="left", fontsize=9.5)
        kernel.set(xscale="log", ylabel="CUDA Event kernel interval (µs)")
        kernel.set_xticks(BUCKETS, BUCKETS)
        kernel.xaxis.set_minor_formatter(NullFormatter())
        if i == len(GROUPS) - 1:
            kernel.set_xlabel("Batch size")

        workload = figure.add_subplot(grid[i, 1])
        axes_style(workload)
        positions = np.arange(len(CUPQC_WORKLOADS))
        width = 0.24
        for j, (label, color) in enumerate(zip(CUPQC_ROUTES, POLICY_COLORS)):
            points = (closed[letter, label], arrivals[letter, "Steady", 5000, label],
                      arrivals[letter, "Burst", 5000, label], tls[letter, label])
            offsets = positions + (j - 1) * width
            throughput = [sample[0] / 1000 if sample else math.nan for sample in points]
            workload.bar(offsets, throughput, width=width * 0.94, color=color, label=label)
            unavailable = [x for x, sample in zip(offsets, points) if sample is None]
            if unavailable:
                figure_has_gaps = True
                workload.scatter(unavailable, np.zeros(len(unavailable)), marker="x", color=color,
                                 clip_on=False, zorder=4)
            for name, sample in zip(CUPQC_WORKLOADS, points):
                values = ["--", "--", "--"]
                if sample:
                    rate, p99, offered = sample
                    values = [f"{rate:.0f}", f"{p99:.1f}", str(offered) if offered else "--"]
                end_to_end_table.append([letter, name.replace("\n", " "), label.replace("_", r"\_"), *values])
        workload.set(title=f"Group {letter} · end-to-end", ylabel="Successful operations/s (×10³)", ylim=(0, None))
        workload.set_xticks(positions, CUPQC_WORKLOADS)

    handles, _ = workload.get_legend_handles_labels()
    legend_panel(figure.add_subplot(grid[-1, :]), handles, len(CUPQC_ROUTES))
    affinity_line = f"{tag} · CPU affinity {affinity}. Workspace lists cuda_v2 / cuPQC."
    open_method = "Open-loop bars use the highest tested offered rate passing all three trials."
    if figure_has_gaps:
        open_method += " × marks a route with no qualifying rate."
    figure.supxlabel(f"{affinity_line}\n{open_method}", fontsize=9)

    tex = "\n\n".join((
        "% CUDA Event kernel medians in microseconds. Workspace is device scratch bytes per request.",
        booktabs(["Group", "$B$", "Replays", r"cuda\_v2 ($\mu$s)", r"cuPQC ($\mu$s)", r"cuda\_v2 (B)", "cuPQC (B)"],
                 kernel_table),
        "% Closed-batch medians use seven rounds and TLS medians use five. Open-loop goodput and p99\n"
        "% use three rounds at the highest tested offered rate passing sustainability and the SLA in every round.",
        booktabs(["Group", "Workload", "Route", "Operations/s", r"p99 ($\mu$s)", "Offered/s"], end_to_end_table),
    ))
    save(figure, out / "fig5_cupqc_comparison", tex, title, tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--arch", choices=("sm_89", "sm_120"), required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--revision", help="exact revision prefix, e.g. v6 (defaults to latest complete results)")
    parser.add_argument("--cupqc-only", action="store_true",
                        help="render Fig 5 from the four paired cuPQC CSVs without requiring Figs 1–4 inputs")
    parser.add_argument("--full-offload-csv", type=Path, help="independent full-offload run with its paired CPU rows")
    parser.add_argument("--batches", type=int, choices=BUCKETS, nargs="+", default=(16, 64, 128),
                        help="representative batches for the host stages in Fig 1")
    parser.add_argument("--diagnostic-batch", type=int, choices=BUCKETS, default=128,
                        help="batch size present in all three per-group CUDA Event CSVs")
    args = parser.parse_args()
    if args.revision and not re.fullmatch(r"v\d+", args.revision):
        parser.error("--revision requires v followed by a number")
    if len(set(args.batches)) != len(args.batches):
        parser.error("--batches must be distinct")
    if args.cupqc_only and args.full_offload_csv:
        parser.error("--full-offload-csv applies to Fig 2")

    if args.cupqc_only:
        tag = (f"{args.revision}_{args.arch.replace('_', '')}" if args.revision
               else latest_cupqc_tag(args.results_dir, args.arch))
    else:
        tag, inputs = input_files(args.results_dir, args.arch, args.revision)
        closed, affinity = closed_data(inputs["closed"])
        events = stages_data(inputs, args.diagnostic_batch)
        arrivals = open_data(inputs["open"], args.arch)
        tls = tls_data(inputs["tls"])
        full = None
        if args.full_offload_csv:
            match = re.search(r"(?:^|_)sm_?(\d+)(?:_|\.|$)", args.full_offload_csv.name)
            if match and f"sm_{match[1]}" != args.arch:
                raise ValueError("full-offload CSV architecture differs from --arch")
            full, full_affinity = closed_data(args.full_offload_csv, main_run=False)
            if len(affinity.split(",")) != len(full_affinity.split(",")):
                raise ValueError("full-offload CPU core budget differs from the main run")
    paired_inputs = cupqc_inputs(args.results_dir, tag, required=args.cupqc_only)
    if paired_inputs:
        paired_events, paired_affinity = cupqc_events(paired_inputs["events"])
        paired_closed = cupqc_closed(paired_inputs["closed"], paired_affinity)
        paired_arrivals = cupqc_open(paired_inputs["open"], args.arch, paired_affinity)
        paired_tls = cupqc_tls(paired_inputs["tls"], paired_affinity)

    out = args.out_dir or args.results_dir / ("figures_" + args.arch.replace("_", ""))
    out.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                                "pdf.fonttype": 42, "axes.titleweight": "bold", "legend.fontsize": 8.5})
    if not args.cupqc_only:
        figure_stages(out, tag, closed, events, tuple(sorted(args.batches)), args.diagnostic_batch)
        figure_speedup(out, tag, closed, full)
        figure_open(out, tag, arrivals)
        figure_tls(out, tag, tls)
    if paired_inputs:
        figure_cupqc(out, tag, paired_events, paired_closed, paired_arrivals, paired_tls, paired_affinity)
    count = "Fig 5" if args.cupqc_only else ("Figs 1–5" if paired_inputs else "Figs 1–4")
    print(f"{tag} → {out} ({count}, PDF, PNG, and LaTeX)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"HyKEM figures: {error}") from error
