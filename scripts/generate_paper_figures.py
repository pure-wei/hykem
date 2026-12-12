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
from matplotlib.lines import Line2D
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
LEGACY_IMPL = "cuda_v2_legacy"
SYSTEM_FILES = {
    "open": "system_open_loop.csv",
    "tls": "system_tls.csv",
    "rtt": "tls_rtt.csv",
    "colocation": "gpu_colocation.csv",
}
SYSTEM_GROUPS = {letter: GROUPS[letter] for letter in ("A", "B")}
SYSTEM_SCENARIOS = ("Steady", "Burst")
SYSTEM_POLICIES = (CPU, "raw_cupqc_fixed", "hykem_sla_cupqc", "hykem_sla_cuda_v2")
SYSTEM_TLS = (CUPQC_TLS[0], "raw_cupqc_tls", CUPQC_TLS[2], CUPQC_TLS[1])
SYSTEM_LABELS = ("CPU / native TLS", "Raw cuPQC", "HyKEM (cuPQC)", "HyKEM (cuda_v2)")
SYSTEM_COLORS = (POLICY_COLORS[0], "#8C60A3", POLICY_COLORS[2], POLICY_COLORS[1])
SYSTEM_CONCURRENCIES = (64, 128)
COLOCATION_BATCHES = (16, 32)
STREAM_COUNTS = (1, 2, 4, 8)
RTTS = (0, 1, 10)

V9_BATCHES = (16, 32, 64, 128)
V9_RTTS = (0, 1)
V9_SCALAR, V9_REVERSE = "cpu_scalar_mt", "reverse_split_graph"
V9_POLICIES = (CPU, "sla_hybrid", "reverse_split_sla")
V9_TLS_MODES = (CUPQC_TLS[0], CUPQC_TLS[1], "hykem_async_tls_reverse_split")
V9_ROUTE_LABELS = ("CPU / native TLS", "Forward split", "Reverse split")
V9_SERVICE_FIELDS = ("t_pre_us", "t_x_us", "t_cpu_kem_us", "t_k_us", "t_post_us")
V9_ROUTES = (
    (V9_SCALAR, "Scalar CPU", SYSTEM_COLORS[1], ":", "D"),
    (CPU, "AVX2 CPU", POLICY_COLORS[0], "-", "o"),
    (GRAPH, "Forward split", POLICY_COLORS[1], "-", "s"),
    (V9_REVERSE, "Reverse split", POLICY_COLORS[2], "-", "^"),
    (FULL, "Full offload", GROUP_COLORS[0], "--", "v"),
)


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


def system_inputs(results, tag, required=False):
    paths = {key: results / f"{tag}_{name}" for key, name in SYSTEM_FILES.items()}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if not missing:
        return paths
    if required or len(missing) < len(paths):
        raise ValueError(f"missing {tag} V8 inputs: {', '.join(missing)}")
    return None


def latest_cupqc_tag(results, arch, require_system=False):
    suffix = arch.replace("_", "")
    pattern = re.compile(rf"(v(\d+)_{suffix})_cupqc_events\.csv")
    matches = [pattern.fullmatch(path.name) for path in results.glob(f"v*_{suffix}_cupqc_events.csv")]
    tags = sorted((match for match in matches if match), key=lambda match: int(match[2]), reverse=True)
    for match in tags:
        tag = match[1]
        files = list(CUPQC_FILES.values())
        if require_system:
            files.extend(SYSTEM_FILES.values())
        if all((results / f"{tag}_{name}").is_file() for name in files):
            return tag
    stage = "V8 system-stack" if require_system else "cuPQC"
    raise ValueError(f"no complete {arch} {stage} comparison in {results}")


def read_csv(path, fields, nullable=()):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        missing = set(fields) - set(headers)
        if missing or len(headers) != len(set(headers)):
            raise ValueError(f"{path}: missing required fields {sorted(missing)} or repeated headers")
        rows = list(reader)
    if not rows or any(None in row or any(row[field] is None or (row[field] == "" and field not in nullable)
                                          for field in fields) for row in rows):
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
    registers = defaultdict(set)
    rows = read_csv(path, fields)
    trial_numbers = range(1, 8) if "round" in rows[0] else (1,)
    implementations = CUPQC_IMPLS
    if any(row["implementation"] == LEGACY_IMPL for row in rows):
        implementations = (*CUPQC_IMPLS, LEGACY_IMPL)
    for row in rows:
        key = row["group"], int(row["batch"]), row["implementation"]
        trial = int(row.get("round", 1))
        if key[0] not in GROUPS.values() or key[1] not in BUCKETS or key[2] not in implementations or trial not in trial_numbers:
            raise ValueError(f"{path}: unexpected CUDA Event workload in {key}")
        masks.add(row["cpu_affinity"])
        insert(index, (*key, trial), int(row["replay"]), row)
        if key[2] in CUPQC_IMPLS and row.get("peak_registers_per_thread"):
            registers[key[0], key[2]].add(int(row["peak_registers_per_thread"]))
    if len(masks) != 1 or len(next(iter(masks)).split(",")) != 4:
        raise ValueError(f"{path}: cuPQC comparison requires one four-core mask")
    result, effects = {}, []
    rng = np.random.default_rng(2028)
    for letter, group in GROUPS.items():
        for batch in BUCKETS:
            count = len(index[group, batch, CUPQC_IMPLS[0], 1])
            if count < 2:
                raise ValueError(f"{path}: expected multiple CUDA Event replays for {group}, B={batch}")
            kernel_round_medians = {}
            for impl in implementations:
                samples = [rounds(index, (group, batch, impl, trial), count) for trial in trial_numbers]
                workspace = {number(row, "workspace_bytes_per_request") for trial in samples for row in trial}
                if len(workspace) != 1:
                    raise ValueError(f"{path}: varying workspace for {group}, B={batch}, {impl}")
                medians = [mid(trial, "kernel_us", positive=True) for trial in samples]
                kernel_round_medians[impl] = medians
                result[letter, batch, impl] = median(medians), workspace.pop(), count * len(trial_numbers)
            if len(trial_numbers) > 1:
                native, vendor = CUPQC_IMPLS
                fixed = np.asarray(kernel_round_medians[native])
                for label, implementation in (("cuPQC", vendor), (r"Legacy cuda\_v2", LEGACY_IMPL)):
                    if implementation in kernel_round_medians:
                        values = np.asarray(kernel_round_medians[implementation]) / fixed
                        estimate, low, high = bootstrap_medians(values[:, None], rng)[0]
                        effects.append([letter, batch, label, f"{estimate:.3f} [{low:.3f}, {high:.3f}]"])
    if any(len(values) != 1 for values in registers.values()):
        raise ValueError(f"{path}: peak register usage varies within a group/backend")
    peaks = {(letter, impl): next(iter(registers[group, impl]))
             for letter, group in GROUPS.items() for impl in CUPQC_IMPLS if (group, impl) in registers}
    return result, masks.pop(), peaks, effects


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


def open_comparison(path, arch, affinity, groups, scenarios, policies, trials):
    fields = ("arch", "group", "scenario", "sla_us", "policy", "target_rate", "round", "sustainable",
              "goodput", "p99_us", "cpu_affinity")
    index = defaultdict(dict)
    rates = defaultdict(set)
    for row in read_csv(path, fields):
        group, scene, sla, policy = row["group"], row["scenario"], int(row["sla_us"]), row["policy"]
        key = group, scene, sla, policy
        if (row["arch"] != arch or group not in groups.values() or scene not in scenarios
                or sla not in SLAS or policy not in policies):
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
    for letter, group in groups.items():
        for scene in scenarios:
            for sla in SLAS:
                grid = rates[group, scene, sla, CPU]
                if not grid:
                    raise ValueError(f"{path}: missing offered-rate grid for {group}, {scene}, {sla} µs")
                for policy in policies:
                    key = group, scene, sla, policy
                    if rates[key] != grid:
                        raise ValueError(f"{path}: non-matching offered-rate grid for {key}")
                    result[letter, scene, sla, policy] = {
                        rate: rounds(index, (*key, rate), trials) for rate in sorted(grid)
                    }
                for rate in grid:
                    routes = [result[letter, scene, sla, policy][rate] for policy in policies]
                    if any(len({row.get("arrivals") for row in trial}) != 1 for trial in zip(*routes)):
                        raise ValueError(f"{path}: unmatched arrival counts for {group}, {scene}, {sla} µs, {rate}/s")
    return result


def passing_rates(grid):
    return {rate for rate, samples in grid.items() if all(row["sustainable"] == "1" for row in samples)}


def highest_sustainable(grid):
    rates = passing_rates(grid)
    if rates:
        rate = max(rates)
        return mid(grid[rate], "goodput"), mid(grid[rate], "p99_us"), rate
    return None


def cupqc_open(path, arch, affinity):
    raw = open_comparison(path, arch, affinity, GROUPS, SCENARIOS, CUPQC_POLICIES, 3)
    labels = dict(zip(CUPQC_POLICIES, CUPQC_ROUTES))
    return {(*key[:-1], labels[key[-1]]): highest_sustainable(grid) for key, grid in raw.items()}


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


def system_tls_data(path, affinity, rtt=False):
    fields = ("group", "mode", "round", "concurrency", "connections", "cpu_affinity", "workers",
              "handshakes_per_s", "p50_us", "p99_us", "cpu_us_per_handshake", "process_cpu_us_per_handshake")
    if rtt:
        fields += ("rtt_ms", "server_negotiation_p50_us", "server_negotiation_share_p50_pct",
                   "server_negotiation_rtt_p50_pct", "injected_link_p50_us")
    modes = CUPQC_TLS if rtt else SYSTEM_TLS
    concurrencies = (128,) if rtt else SYSTEM_CONCURRENCIES
    delays = RTTS if rtt else (0,)
    rtt_ratio = "server_negotiation_rtt_p50_pct"
    index = defaultdict(dict)
    for row in read_csv(path, fields, nullable=(rtt_ratio,) if rtt else ()):
        count, delay = int(row["concurrency"]), int(row.get("rtt_ms", 0))
        key = row["group"], count, delay, row["mode"]
        if key[0] not in SYSTEM_GROUPS.values() or count not in concurrencies or delay not in delays or key[-1] not in modes:
            raise ValueError(f"{path}: unexpected V8 TLS workload in {key}")
        if int(row["connections"]) < count or row["cpu_affinity"] != affinity or int(row["workers"]) != 4:
            raise ValueError(f"{path}: different CPU budget or invalid connection count for {key}")
        if rtt and (number(row, "server_negotiation_share_p50_pct") > 100
                    or (delay == 0 and number(row, "injected_link_p50_us") != 0)):
            raise ValueError(f"{path}: invalid simulated link measurements for {key}")
        if rtt and delay > 0:
            number(row, rtt_ratio)
        insert(index, key, int(row["round"]), row)
    result = {}
    for letter, group in SYSTEM_GROUPS.items():
        for count in concurrencies:
            expected_workload = {(row["connections"], row["workers"], row["cpu_affinity"])
                                 for delay in delays for mode in modes
                                 for row in rounds(index, (group, count, delay, mode), 5)}
            if len(expected_workload) != 1:
                raise ValueError(f"{path}: unmatched TLS connection counts for {group}, C={count}")
            for delay in delays:
                for mode in modes:
                    result[letter, count, delay, mode] = rounds(index, (group, count, delay, mode), 5)
    return result


def colocation_data(path, affinity):
    fields = ("group", "implementation", "streams", "batch", "round", "order", "batches", "requests_per_s",
              "p50_us", "p95_us", "p99_us", "workspace_bytes_per_request", "cpu_affinity")
    index = defaultdict(dict)
    letters = {name: letter for letter, name in GROUPS.items()}
    for row in read_csv(path, fields):
        name, batch, streams, impl = row["group"], int(row["batch"]), int(row["streams"]), row["implementation"]
        if name not in letters or batch not in COLOCATION_BATCHES or streams not in STREAM_COUNTS or impl not in CUPQC_IMPLS:
            raise ValueError(f"{path}: unexpected co-location workload in {row}")
        if row["cpu_affinity"] != affinity or int(row["batches"]) <= 0:
            raise ValueError(f"{path}: different CPU mask or invalid batch count in {row}")
        insert(index, (letters[name], batch, streams, impl), int(row["round"]), row)
    groups = {key[0] for key in index}
    if not groups.intersection(SYSTEM_GROUPS) or "C" not in groups:
        raise ValueError(f"{path}: co-location requires both ML-KEM-768 and ML-KEM-1024")
    result = {}
    for letter in sorted(groups):
        for batch in COLOCATION_BATCHES:
            for streams in STREAM_COUNTS:
                keys = [(letter, batch, streams, impl) for impl in CUPQC_IMPLS]
                routes = [rounds(index, key, 7) for key in keys]
                for trial in zip(*routes):
                    if len({row["batches"] for row in trial}) != 1 or len({row["order"] for row in trial}) != len(trial):
                        raise ValueError(f"{path}: unmatched co-location batch count or order at {keys[0][:-1]}")
                result.update(zip(keys, routes))
    return result


def bootstrap_medians(data, rng):
    indices = rng.integers(0, len(data), size=(20_000, len(data)))
    draws = np.median(data[indices], axis=1)
    lower, upper = np.quantile(draws, (0.025, 0.975), axis=0)
    return np.stack((np.median(data, axis=0), lower, upper), axis=1)


def bootstrap(pair, rng):
    cpu, candidate = pair
    data = np.array([
        [number(gpu, "requests_per_s", True) / number(host, "requests_per_s", True),
         number(host, "p50_us", True) / number(gpu, "p50_us", True)]
        for host, gpu in zip(cpu, candidate)
    ])
    return bootstrap_medians(data, rng)


def paired_intervals(control, candidate, rate_field, rng):
    data = np.array([
        [number(active, rate_field, True) / number(raw, rate_field, True),
         number(raw, "p99_us", True) / number(active, "p99_us", True)]
        for raw, active in zip(control, candidate)
    ])
    return bootstrap_medians(data, rng)


def format_intervals(estimates):
    return [f"{value:.3f} [{low:.3f}, {high:.3f}]" for value, low, high in estimates]


def paired_effect(control, candidate, rate_field, rng):
    return format_intervals(paired_intervals(control, candidate, rate_field, rng))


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


def save_images(figure, destination, title, tag):
    figure.savefig(destination.with_suffix(".pdf"), metadata={"Title": title, "Subject": tag})
    figure.savefig(destination.with_suffix(".png"), dpi=360)


def save(figure, destination, text, title, tag):
    save_images(figure, destination, title, tag)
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


def figure_cupqc(out, tag, events, closed, arrivals, tls, affinity, colocation=None, event_effects=()):
    title = "HyKEM CUDA and NVIDIA cuPQC"
    figure = plt.figure(figsize=(12.0, 9.2), layout="constrained")
    grid = figure.add_gridspec(4, 2, height_ratios=(1, 1, 1, 0.17), width_ratios=(1, 1.35))
    figure.suptitle(title)
    kernel_table, end_to_end_table = [], []
    has_legacy = ("A", BUCKETS[0], LEGACY_IMPL) in events
    figure_has_gaps = False
    for i, (letter, group) in enumerate(GROUPS.items()):
        kernel = figure.add_subplot(grid[i, 0])
        axes_style(kernel)
        for impl, marker, color in zip(CUPQC_IMPLS, ("o", "s"), POLICY_COLORS[1:]):
            values = [events[letter, batch, impl][0] for batch in BUCKETS]
            kernel.plot(BUCKETS, values, marker=marker, markersize=4, color=color)
        if has_legacy:
            values = [events[letter, batch, LEGACY_IMPL][0] for batch in BUCKETS]
            kernel.plot(BUCKETS, values, marker="^", markersize=3.5, color="#6B7280", linestyle=":")
        for batch in BUCKETS:
            custom, vendor = (events[letter, batch, impl] for impl in CUPQC_IMPLS)
            row = [letter, batch, custom[2], f"{custom[0]:.2f}", f"{vendor[0]:.2f}", f"{custom[1]:g}", f"{vendor[1]:g}"]
            if has_legacy:
                old_time, old_scratch, _ = events[letter, batch, LEGACY_IMPL]
                row.extend((f"{old_time:.2f}", f"{old_scratch:g}"))
            kernel_table.append(row)
        workspaces = [events[letter, 128, impl][1] / 1024 for impl in CUPQC_IMPLS]
        rank = 1024 if group.endswith("1024") else 768
        workspace_title = f"Workspace at B=128: {workspaces[0]:.2f} / {workspaces[1]:.2f} KiB per request"
        if has_legacy:
            workspace_title += f" (legacy {events[letter, 128, LEGACY_IMPL][1] / 1024:.2f})"
        kernel.set_title(f"Group {letter} · ML-KEM-{rank}\n{workspace_title}", loc="left", fontsize=9.5)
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
    if has_legacy:
        handles.append(Line2D([], [], color="#6B7280", linestyle=":", marker="^", label="Legacy cuda_v2"))
    legend_panel(figure.add_subplot(grid[-1, :]), handles, len(handles))
    affinity_line = f"{tag} · CPU affinity {affinity}. Workspace lists cuda_v2 / cuPQC."
    open_method = "Open-loop bars use the highest tested offered rate passing all three trials."
    if figure_has_gaps:
        open_method += " × marks a route with no qualifying rate."
    footnotes = [affinity_line, open_method]
    coloc_summary = []
    if colocation:
        for letter in GROUPS:
            if (letter, 32, 8, CUPQC_IMPLS[0]) in colocation:
                rates = [mid(colocation[letter, 32, 8, impl], "requests_per_s", True) for impl in CUPQC_IMPLS]
                coloc_summary.append((letter, *rates))
        detail = " · ".join(f"Group {letter} {native / 1000:.1f} / {vendor / 1000:.1f}"
                            for letter, native, vendor in coloc_summary)
        footnotes.append(f"Co-location, 8 streams × 32 requests, k req/s (cuda_v2 / cuPQC) · {detail}")
    figure.supxlabel("\n".join(footnotes), fontsize=8.5)

    kernel_headers = ["Group", "$B$", "Replays", r"cuda\_v2 ($\mu$s)", r"cuPQC ($\mu$s)", r"cuda\_v2 (B)", "cuPQC (B)"]
    if has_legacy:
        kernel_headers.extend((r"Legacy ($\mu$s)", "Legacy (B)"))
    tex = [
        "% CUDA Event kernel medians in microseconds. Workspace is device scratch bytes per request.",
        booktabs(kernel_headers, kernel_table),
        "% Closed-batch medians use seven rounds and TLS medians use five. Open-loop goodput and p99\n"
        "% use three rounds at the highest tested offered rate passing sustainability and the SLA in every round.",
        booktabs(["Group", "Workload", "Route", "Operations/s", r"p99 ($\mu$s)", "Offered/s"], end_to_end_table),
    ]
    if event_effects:
        tex.extend(("% Median of seven round medians. Each pair uses the same group's batch and round.\n"
                    "% Kernel speedup is control/cuda_v2 with a 95\\% paired percentile interval.",
                    booktabs(["Group", "$B$", "Control", r"cuda\_v2 kernel speedup"], event_effects)))
    if coloc_summary:
        tex.extend(("% Co-location throughput median across seven paired rounds at eight streams, B=32.",
                    booktabs(["Group", r"cuda\_v2 (req/s)", "cuPQC (req/s)"],
                             [(letter, f"{native:.0f}", f"{vendor:.0f}") for letter, native, vendor in coloc_summary])))
    save(figure, out / "fig5_cupqc_comparison", "\n\n".join(tex), title, tag)


def stack_bars(axes, categories, routes, scales, labels):
    positions = np.arange(len(categories))
    width = 0.2
    for metric, (ax, scale, label) in enumerate(zip(axes, scales, labels)):
        axes_style(ax)
        for index, (legend, color, samples) in enumerate(zip(SYSTEM_LABELS, SYSTEM_COLORS, routes)):
            offsets = positions + (index - 1.5) * width
            values = [sample[metric] / scale if sample else math.nan for sample in samples]
            ax.bar(offsets, values, width=0.92 * width, color=color, label=legend)
            missing = [offset for offset, sample in zip(offsets, samples) if sample is None]
            if missing:
                ax.scatter(missing, np.zeros(len(missing)), color=color, marker="x", clip_on=False, zorder=4)
        ax.set(ylabel=label, ylim=(0, None))
        ax.set_xticks(positions, categories if metric == len(axes) - 1 else [])


def system_tables(arrivals, tls, colocation, coloc_intervals, rtt):
    rng = np.random.default_rng(2026)
    open_rows, open_effects = [], []
    for letter in SYSTEM_GROUPS:
        for scenario in SYSTEM_SCENARIOS:
            for sla in SLAS:
                key = letter, scenario, sla
                grids = [arrivals[(*key, policy)] for policy in SYSTEM_POLICIES]
                for label, grid in zip(SYSTEM_LABELS, grids):
                    point = highest_sustainable(grid)
                    cells = (f"{point[2]}", f"{point[0]:.0f}", f"{point[1] / 1000:.3f}") if point else ("--", "--", "--")
                    open_rows.append([letter, scenario, sla // 1000, label.replace("_", r"\_"), *cells])
                raw = grids[1]
                for label, grid in zip(SYSTEM_LABELS[2:], grids[2:]):
                    common = passing_rates(raw) & passing_rates(grid)
                    offered = max(common) if common else None
                    estimate = paired_effect(raw[offered], grid[offered], "goodput", rng) if offered else ("--", "--")
                    open_effects.append([letter, scenario, sla // 1000, label.replace("_", r"\_"),
                                         offered or "--", *estimate])
    tls_rows, tls_effects = [], []
    for letter in SYSTEM_GROUPS:
        for count in SYSTEM_CONCURRENCIES:
            raw = tls[letter, count, 0, SYSTEM_TLS[1]]
            for index, (mode, label) in enumerate(zip(SYSTEM_TLS, SYSTEM_LABELS)):
                rows = tls[letter, count, 0, mode]
                throughput = f"{mid(rows, 'handshakes_per_s', True):.0f}"
                wall = [f"{mid(rows, field, True) / 1000:.3f}" for field in ("p50_us", "p99_us")]
                cpu = [f"{mid(rows, field, True):.1f}" for field in ("cpu_us_per_handshake", "process_cpu_us_per_handshake")]
                tls_rows.append([letter, count, label.replace("_", r"\_"), throughput, *wall, *cpu])
                if index >= 2:
                    tls_effects.append([letter, count, label.replace("_", r"\_"),
                                        *paired_effect(raw, rows, "handshakes_per_s", rng)])
    coloc_rows, coloc_effects = [], []
    for letter, batch, streams, impl in colocation:
        rows = colocation[letter, batch, streams, impl]
        throughput = f"{mid(rows, 'requests_per_s', True):.0f}"
        tails = [f"{mid(rows, field, True):.1f}" for field in ("p50_us", "p95_us", "p99_us")]
        name = r"cuda\_v2" if impl == "cuda_v2" else "cuPQC"
        coloc_rows.append([letter, batch, streams, name, throughput, *tails])
        if impl == "cuda_v2":
            coloc_effects.append([letter, batch, streams, *format_intervals(coloc_intervals[letter, batch, streams])])
    rtt_rows = []
    rtt_labels = dict(zip(SYSTEM_TLS, SYSTEM_LABELS))
    for (letter, count, delay, mode), samples in rtt.items():
        throughput = f"{mid(samples, 'handshakes_per_s', True):.0f}"
        wall = [f"{mid(samples, field, True) / 1000:.3f}" for field in ("p50_us", "p99_us")]
        cpu = [f"{mid(samples, field, True):.1f}" for field in ("cpu_us_per_handshake", "process_cpu_us_per_handshake")]
        link = f"{mid(samples, 'injected_link_p50_us') / 1000:.3f}"
        negotiation = f"{mid(samples, 'server_negotiation_p50_us') / 1000:.3f}"
        share = rf"{mid(samples, 'server_negotiation_share_p50_pct'):.1f}\%"
        rtt_share = rf"{mid(samples, 'server_negotiation_rtt_p50_pct'):.1f}\%" if delay else "--"
        rtt_rows.append([letter, count, delay, rtt_labels[mode].replace("_", r"\_"), throughput,
                         *wall, link, negotiation, share, rtt_share, *cpu])
    return "\n\n".join((
        "% Open-loop goodput and p99 are medians at each route's highest rate passing all seven trials.",
        booktabs(["Group", "Traffic", "SLA (ms)", "Route", "Offered/s", "Goodput/s", "p99 (ms)"], open_rows),
        "% Paired median ratios [95\\% percentile CI]. Largest common offered rate with all trials passing for both routes.\n"
        "% Reported ratios are candidate/raw for goodput and raw/candidate for p99. A dash means no common passing rate.",
        booktabs(["Group", "Traffic", "SLA (ms)", "Versus raw cuPQC", "Offered/s", "Goodput ratio", "p99 speedup"], open_effects),
        "% TLS and its stack ratios use five paired rounds per workload. CPU times are microseconds per handshake.",
        booktabs(["Group", "Concurrency", "Route", "TLS/s", "p50 (ms)", "p99 (ms)", "Worker CPU", "Process CPU"], tls_rows),
        booktabs(["Group", "Concurrency", "Versus raw cuPQC", "Throughput ratio", "p99 speedup"], tls_effects),
        "% Co-location medians and paired cuda_v2 versus cuPQC speedups use seven interleaved rounds.",
        booktabs(["Group", "Batch/stream", "Streams", "Backend", "Req/s", r"p50 ($\mu$s)",
                  r"p95 ($\mu$s)", r"p99 ($\mu$s)"], coloc_rows),
        booktabs(["Group", "Batch/stream", "Streams", "Throughput ratio", "p99 speedup"], coloc_effects),
        "% RTT metrics use five rounds. Server negotiation spans ClientHello processing through ServerHello output.\n"
        "% It excludes artificial link time. Negot./wall is the median of per-handshake interval/time ratios.\n"
        "% Negot./RTT divides the server p50 interval by the configured RTT.",
        booktabs(["Group", "Concurrency", "RTT (ms)", "Route", "TLS/s", "p50 (ms)", "p99 (ms)",
                  "Link (ms)", "Negot. (ms)", "Negot./wall", "Negot./RTT", "Worker CPU", "Process CPU"], rtt_rows),
    ))


def figure_system_stack(out, tag, arrivals, tls, colocation, rtt, affinity, registers):
    title = "HyKEM system stack, GPU co-location and simulated RTT"
    figure = plt.figure(figsize=(15.1, 12.2), layout="constrained")
    grid = figure.add_gridspec(5, 2, height_ratios=(1, 1, 1, 1, 0.18))
    figure.suptitle(title, fontsize=15)

    open_axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[1, 0]))
    workloads = [(letter, scenario) for letter in SYSTEM_GROUPS for scenario in SYSTEM_SCENARIOS]
    open_routes = [[highest_sustainable(arrivals[letter, scenario, 5000, policy])
                    for letter, scenario in workloads] for policy in SYSTEM_POLICIES]
    stack_bars(open_axes, [f"{letter} · {scenario}" for letter, scenario in workloads], open_routes, (1000, 1000),
               ("Goodput (k req/s)", "p99 latency (ms)"))
    open_axes[0].set_title("Open-loop capacity · 5 ms SLA")
    open_axes[1].axhline(5, color="#596169", linestyle=":", linewidth=1)
    open_axes[1].set_ylim(0, 5.25)

    tls_axes = (figure.add_subplot(grid[2, 0]), figure.add_subplot(grid[3, 0]))
    workloads = [(letter, count) for letter in SYSTEM_GROUPS for count in SYSTEM_CONCURRENCIES]
    tls_routes = [[tuple(mid(tls[letter, count, 0, mode], field, True)
                         for field in ("handshakes_per_s", "p99_us")) for letter, count in workloads]
                  for mode in SYSTEM_TLS]
    stack_bars(tls_axes, [f"{letter} · {count}" for letter, count in workloads], tls_routes, (1000, 1000),
               ("Throughput (k TLS/s)", "p99 latency (ms)"))
    tls_axes[0].set_title("Complete TLS 1.3 · system-stack comparison")
    tls_axes[-1].set_xlabel("Group · concurrent handshakes")

    coloc_grid = grid[:2, 1].subgridspec(2, 2)
    rank768 = "A" if any(key[0] == "A" for key in colocation) else "B"
    rng = np.random.default_rng(2026)
    coloc_intervals = {
        (letter, batch, streams): paired_intervals(colocation[letter, batch, streams, "cupqc_async"],
                                                  rows, "requests_per_s", rng)
        for (letter, batch, streams, impl), rows in colocation.items() if impl == "cuda_v2"
    }
    coloc_axes = {}
    for column, letter in enumerate((rank768, "C")):
        for row, label in enumerate(("Paired throughput ratio (×)", "Paired p99 speedup (×)")):
            ax = figure.add_subplot(coloc_grid[row, column], sharey=coloc_axes.get(row))
            axes_style(ax)
            ax.axhline(1, color="#596169", linestyle=":", linewidth=1)
            for batch, style, marker, color in zip(COLOCATION_BATCHES, ("-", "--"), ("o", "s"), ("#253849", "#6B5E83")):
                estimates = np.array([coloc_intervals[letter, batch, streams][row] for streams in STREAM_COUNTS])
                value, lower, upper = estimates.T
                ax.plot(STREAM_COUNTS, value, color=color, marker=marker, linestyle=style, markersize=4, linewidth=1.5)
                ax.fill_between(STREAM_COUNTS, lower, upper, color=color, alpha=0.15, linewidth=0)
            ax.set_xscale("log", base=2)
            ax.set_xticks(STREAM_COUNTS, STREAM_COUNTS if row else [])
            if row == 0:
                title_line = f"GPU co-location · Group {letter}"
                peaks = [registers.get((letter, impl)) for impl in CUPQC_IMPLS]
                if all(peaks):
                    title_line += f"\n{peaks[0]} / {peaks[1]} peak registers/thread"
                ax.set_title(title_line, fontsize=10)
            else:
                ax.set_xlabel("Concurrent CUDA streams")
            if column == 0:
                coloc_axes[row] = ax
                ax.set_ylabel(label)
            else:
                ax.tick_params(labelleft=False)

    rtt_grid = grid[2:4, 1].subgridspec(2, 2)
    colors = dict(zip(SYSTEM_TLS, SYSTEM_COLORS))
    rtt_axes = {}
    for column, letter in enumerate(SYSTEM_GROUPS):
        for row, (field, scale, label) in enumerate((("handshakes_per_s", 1000, "Throughput (k TLS/s)"),
                                                     ("server_negotiation_share_p50_pct", 1, "Server negotiation / wall (%)"))):
            ax = figure.add_subplot(rtt_grid[row, column], sharey=rtt_axes.get(row))
            axes_style(ax)
            for mode, marker in zip(CUPQC_TLS, ("^", "o", "s")):
                values = [mid(rtt[letter, 128, delay, mode], field) / scale for delay in RTTS]
                ax.plot(np.arange(len(RTTS)), values, color=colors[mode], marker=marker, markersize=4.5, linewidth=1.5)
            ax.set_xticks(np.arange(len(RTTS)), RTTS if row else [])
            if column == 0:
                rtt_axes[row] = ax
                ax.set_ylabel(label)
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(f"Simulated RTT · Group {letter}, C=128")
            else:
                ax.set_xlabel("Configured link RTT (ms)")
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))

    handles, _ = open_axes[0].get_legend_handles_labels()
    legend_panel(figure.add_subplot(grid[-1, :]), handles, len(SYSTEM_LABELS))
    figure.supxlabel(f"{tag} · CPU affinity {affinity}. Open loop uses each route's highest offered rate passing all seven trials. "
                     "× means no qualifying rate.\nCo-location shows paired cuda_v2 speedup vs cuPQC and 95% intervals "
                     "(solid B=16, dashed B=32). Registers are in cuda_v2 / cuPQC order. "
                     "Server negotiation excludes injected link time.", fontsize=9)
    tex = system_tables(arrivals, tls, colocation, coloc_intervals, rtt)
    save(figure, out / "fig6_system_stack_and_rtt", tex, title, tag)


def v9_closed_trials(path, modes, affinity):
    fields = ("group", "path", "batch", "round", "batches", "cpu_affinity", "p50_us", "requests_per_s",
              *V9_SERVICE_FIELDS)
    index = defaultdict(dict)
    for row in read_csv(path, fields):
        batch, mode = int(row["batch"]), row["path"]
        if batch in V9_BATCHES and mode in modes:
            if row["group"] != GROUPS["A"] or row["cpu_affinity"] != affinity or int(row["batches"]) != 64:
                raise ValueError(f"{path}: non-matching Group A closed-batch budget")
            insert(index, (mode, batch), int(row["round"]), row)
    return {(mode, batch): rounds(index, (mode, batch), 7) for mode in modes for batch in V9_BATCHES}


def v9_tls_trials(path, affinity):
    fields = ("group", "mode", "round", "concurrency", "rtt_ms", "connections", "cpu_affinity", "workers",
              "handshakes_per_s", "p99_us", "server_negotiation_share_p50_pct", "gpu_share_pct")
    index = defaultdict(dict)
    for row in read_csv(path, fields):
        mode, delay, concurrency = row["mode"], int(row["rtt_ms"]), int(row["concurrency"])
        if (row["group"] != GROUPS["A"] or mode not in V9_TLS_MODES or delay not in V9_RTTS
                or concurrency not in SYSTEM_CONCURRENCIES or int(row["connections"]) != 512
                or row["cpu_affinity"] != affinity or int(row["workers"]) != 4
                or number(row, "server_negotiation_share_p50_pct") > 100 or number(row, "gpu_share_pct") > 100):
            raise ValueError(f"{path}: unexpected V9 TLS workload or invalid share")
        insert(index, (concurrency, delay, mode), int(row["round"]), row)
    return {(delay, mode): rounds(index, (128, delay, mode), 7) for delay in V9_RTTS for mode in V9_TLS_MODES}


def v9_data(results, arch):
    folder = results / "exp_reverse_split"
    affinity = "0,2,4,6"
    scalar = v9_closed_trials(folder / "tier1_scalar_cpu.csv", (V9_SCALAR,), affinity)
    same_day = v9_closed_trials(folder / "tier4_closed_overlap.csv", (CPU,), affinity)
    phase_two = v9_closed_trials(folder / "tier4_v2_closed_overlap.csv", (CPU, GRAPH, V9_REVERSE), affinity)
    full = v9_closed_trials(folder / "tier5_full_offload.csv", (FULL,), affinity)
    stages = {
        key: (mid(trials, "t_cpu_kem_us", True),
              median(100 * number(row, "t_x_us") / sum(number(row, field) for field in V9_SERVICE_FIELDS)
                     for row in trials))
        for key, trials in (scalar | same_day).items()
    }
    closed = {key: (mid(trials, "p50_us", True), mid(trials, "requests_per_s", True) / 1_000)
              for key, trials in (scalar | phase_two | full).items()}
    paired = {batch: bootstrap((phase_two[CPU, batch], phase_two[V9_REVERSE, batch]),
                               np.random.default_rng(203)) for batch in V9_BATCHES}

    grid = open_comparison(folder / "tier4_v2_open_loop.csv", arch, affinity, {"A": GROUPS["A"]},
                           SCENARIOS, V9_POLICIES, 3)
    offered = {}
    for scenario in SCENARIOS:
        for policy in V9_POLICIES:
            trials = grid["A", scenario, 5_000, policy]
            best = highest_sustainable(trials)
            if best is None:
                raise ValueError(f"{folder}: no sustainable 5 ms run for {scenario}, {policy}")
            goodput, p99, rate = best
            share = mid(trials[rate], "gpu_success_ratio")
            if share > 1:
                raise ValueError(f"{folder}: invalid GPU success ratio for {scenario}, {policy}")
            offered[scenario, policy] = rate / 1_000, goodput / 1_000, p99 / 1_000, 100 * share

    tls_trials = v9_tls_trials(folder / "tier4_v3_tls_handshake.csv", affinity)
    tls = {key: (mid(trials, "handshakes_per_s", True) / 1_000, mid(trials, "p99_us", True) / 1_000,
                 mid(trials, "gpu_share_pct"))
           for key, trials in tls_trials.items()}
    amdahl = {}
    speedup = paired[V9_BATCHES[-1]][1, 0]
    for delay in V9_RTTS:
        share = mid(tls_trials[delay, V9_TLS_MODES[0]], "server_negotiation_share_p50_pct")
        fraction = share / 100
        amdahl[delay] = share, 1 / (1 - fraction + fraction / speedup)
    return stages, closed, paired, offered, tls, amdahl


def figure_v9_closed(out, tag, stages, closed, paired):
    title = "Group A CPU bottleneck and closed-batch ablation"
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4), sharex="col", layout="constrained")
    fig.suptitle(title, fontsize=15)
    for ax in axes.flat:
        axes_style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(V9_BATCHES, V9_BATCHES)
    for route, label, color, style, marker in V9_ROUTES[:2]:
        for metric in (0, 1):
            axes[metric, 0].plot(V9_BATCHES, [stages[route, batch][metric] for batch in V9_BATCHES],
                                 label=label, color=color, linestyle=style, marker=marker)
    for route, label, color, style, marker in V9_ROUTES:
        for metric in (0, 1):
            axes[metric, 1].plot(V9_BATCHES, [closed[route, batch][metric] for batch in V9_BATCHES],
                                 label=label, color=color, linestyle=style, marker=marker)
    axes[0, 0].set(title="(a) AVX2 shifts CPU service time", ylabel="ML-KEM service (µs)", ylim=(0, None))
    axes[0, 1].set(title="(b) Five execution paths", ylabel="Batch p50 (µs)", ylim=(0, None))
    axes[1, 0].set(xlabel="Batch size", ylabel="X25519 share of CPU service", ylim=(0, 100))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axes[1, 1].set(xlabel="Batch size", ylabel="Throughput (k req/s)", ylim=(0, None))
    for ax in axes[0]:
        ax.legend(loc="upper left", ncols=2, frameon=False)

    batch = V9_BATCHES[-1]
    kem_speed = stages[V9_SCALAR, batch][0] / stages[CPU, batch][0]
    axes[0, 0].text(0.05, 0.76, f"B={batch}: {kem_speed:.2f}× faster ML-KEM",
                    transform=axes[0, 0].transAxes)
    speedup, low, high = paired[batch][1]
    axes[0, 1].text(0.96, 0.05, f"B={batch}: {speedup:.3f}× paired p50  [{low:.3f}, {high:.3f}]",
                    transform=axes[0, 1].transAxes, ha="right")
    fig.supxlabel("Four physical cores on sm_89. Full offload uses an independent run. "
                  "Brackets show the paired 95% CI.", fontsize=9)
    save_images(fig, out / "fig7_v9_scalar_avx2_reverse_split", title, tag)
    plt.close(fig)


def figure_v9_service(out, tag, offered, tls, amdahl):
    title = "5 ms open-loop capacity and complete TLS 1.3"
    fig = plt.figure(figsize=(11.5, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    capacity = fig.add_subplot(grid[:, 0])
    rate = fig.add_subplot(grid[0, 1])
    latency = fig.add_subplot(grid[1, 1], sharex=rate)
    fig.suptitle(title, fontsize=15)
    categories = np.arange(len(SCENARIOS))
    rtts = np.arange(len(V9_RTTS))
    width = 0.23
    for j, (policy, mode, label, color) in enumerate(zip(V9_POLICIES, V9_TLS_MODES, V9_ROUTE_LABELS, POLICY_COLORS)):
        offset = (j - 1) * width
        samples = [offered[scenario, policy] for scenario in SCENARIOS]
        style = {"color": color, "hatch": ("", "//", "..")[j], "edgecolor": "#303842", "linewidth": 0.45}
        bars = capacity.bar(categories + offset, [item[0] for item in samples], width, label=label, **style)
        capacity.bar_label(bars, [f"{value:.0f}\n{share:.1f}%" for value, _, _, share in samples],
                           fontsize=8.5, padding=3)
        for metric, ax in enumerate((rate, latency)):
            ax.bar(rtts + offset, [tls[delay, mode][metric] for delay in V9_RTTS], width, **style)
    for ax in (capacity, rate, latency):
        axes_style(ax)
    capacity.set_xticks(categories, SCENARIOS)
    capacity.set(title="(a) Highest rate passing all three rounds", ylabel="Offered rate (k req/s)",
                 ylim=(0, max(item[0] for item in offered.values()) * 1.29))
    capacity.legend(loc="upper center", ncols=3, frameon=False)
    rate.set(title="(b) Complete TLS 1.3 · 128 concurrent handshakes", ylabel="Throughput (k TLS/s)")
    rate.tick_params(labelbottom=False)
    latency.set(ylabel="p99 latency (ms)")
    latency.set_xticks(rtts, [f"{delay} ms simulated RTT\n{share:.2f}% native negotiation\n{model:.4f}× Amdahl estimate"
                            for delay, (share, model) in amdahl.items()])
    reverse_share = " / ".join(f"{tls[delay, V9_TLS_MODES[-1]][2]:.1f}%" for delay in V9_RTTS)
    fig.supxlabel(f"Open-loop bar labels show the passing rate and successful GPU share. "
                  f"TLS reverse GPU share: {reverse_share}.", fontsize=9)
    save_images(fig, out / "fig8_v9_open_loop_5ms_and_tls", title, tag)
    plt.close(fig)


def v9_table(stages, closed, paired, offered, tls, amdahl):
    stage_rows = []
    for batch in V9_BATCHES:
        scalar, scalar_share = stages[V9_SCALAR, batch]
        avx2, avx2_share = stages[CPU, batch]
        stage_rows.append((batch, f"{scalar:.1f}", f"{avx2:.1f}", f"{scalar / avx2:.2f}",
                           f"{scalar_share:.1f}", f"{avx2_share:.1f}"))
    open_rows = []
    for scenario in SCENARIOS:
        for policy, label in zip(V9_POLICIES, ("CPU only", *V9_ROUTE_LABELS[1:])):
            rate, goodput, p99, share = offered[scenario, policy]
            open_rows.append((scenario, label, f"{rate:.0f}", f"{goodput:.2f}", f"{p99:.3f}", f"{share:.1f}"))
    tls_rows = []
    for delay in V9_RTTS:
        for mode, label in zip(V9_TLS_MODES, ("Native OpenSSL", *V9_ROUTE_LABELS[1:])):
            rate, p99, share = tls[delay, mode]
            tls_rows.append((delay, label, f"{rate:.3f}", f"{p99:.3f}", f"{share:.1f}"))

    tables = [
        ("CPU ML-KEM service time and X25519 share",
         booktabs(["$B$", r"Scalar ($\mu$s)", r"AVX2 ($\mu$s)", "Speedup", r"Scalar X25519 (\%)", r"AVX2 X25519 (\%)"], stage_rows)),
        ("Closed-batch medians with an independent full-offload run",
         booktabs(["Path", "$B$", r"Batch p50 ($\mu$s)", "k req/s"],
                  [(label, batch, f"{closed[route, batch][0]:.1f}", f"{closed[route, batch][1]:.2f}")
                   for route, label, *_ in V9_ROUTES for batch in V9_BATCHES])),
        (r"Reverse split relative to same-round AVX2 CPU (95\% CI)",
         booktabs(["$B$", "p50 speedup", "Throughput speedup"],
                  [(batch, *format_intervals(paired[batch][::-1])) for batch in V9_BATCHES])),
        ("Open-loop capacity at a 5 ms SLA",
         booktabs(["Workload", "Path", "Offered (k/s)", "Goodput (k/s)", "p99 (ms)", r"GPU (\%)"], open_rows)),
        ("Complete TLS at 128 concurrent handshakes",
         booktabs(["Simulated RTT (ms)", "Path", "k TLS/s", "p99 (ms)", r"GPU (\%)"], tls_rows)),
        ("Amdahl estimate with other costs held fixed",
         booktabs(["RTT (ms)", r"Native negotiation (\%)", "Modeled speedup"],
                  [(delay, f"{share:.3f}", f"{model:.4f}") for delay, (share, model) in amdahl.items()])),
    ]
    preamble = "% HyKEM V9 sm_89. In the preamble use \\usepackage{booktabs}.\n"
    sections = [rf"\noindent\textbf{{{title}}}" + "\n\\par\\smallskip\n" + table
                for title, table in tables]
    return preamble + "\n\n\\par\\medskip\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--arch", choices=("sm_89", "sm_120"), required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--revision", help="exact result revision, e.g. v6, or v9 with sm_89 for Figs 7–8")
    partial = parser.add_mutually_exclusive_group()
    partial.add_argument("--cupqc-only", action="store_true",
                         help="render Fig 5 from the four paired cuPQC CSVs without requiring Figs 1–4 inputs")
    partial.add_argument("--v8-only", action="store_true",
                         help="render Figs 5–6 from the paired cuPQC and V8 system-stack CSVs")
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
    partial_figures = args.cupqc_only or args.v8_only
    if partial_figures and args.full_offload_csv:
        parser.error("--full-offload-csv applies to Fig 2")

    out = args.out_dir or args.results_dir / ("figures_" + args.arch.replace("_", ""))
    matplotlib.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                                "pdf.fonttype": 42, "axes.titleweight": "bold", "legend.fontsize": 8.5})
    if args.arch == "sm_89" and args.revision == "v9":
        if partial_figures or args.full_offload_csv:
            parser.error("V9 renders the standalone sm_89 archive from exp_reverse_split")
        stages, closed, paired, offered, tls, amdahl = v9_data(args.results_dir, args.arch)
        out.mkdir(parents=True, exist_ok=True)
        table_dir = out.parent / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        figure_v9_closed(out, "v9_sm89", stages, closed, paired)
        figure_v9_service(out, "v9_sm89", offered, tls, amdahl)
        table = table_dir / "table_v9_ablation.tex"
        table.write_text(v9_table(stages, closed, paired, offered, tls, amdahl), encoding="utf-8")
        print(f"v9_sm89 → {out} (Figs 7–8, PDF and PNG) · {table}")
        return

    if partial_figures:
        tag = (f"{args.revision}_{args.arch.replace('_', '')}" if args.revision
               else latest_cupqc_tag(args.results_dir, args.arch, require_system=args.v8_only))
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
    paired_inputs = cupqc_inputs(args.results_dir, tag, required=partial_figures)
    v8_inputs = None if args.cupqc_only else system_inputs(args.results_dir, tag, required=args.v8_only)
    if v8_inputs and not paired_inputs:
        raise ValueError(f"{tag} V8 figures require the paired cuPQC comparison")
    colocation = None
    if paired_inputs:
        paired_events, paired_affinity, paired_registers, event_effects = cupqc_events(paired_inputs["events"])
        paired_closed = cupqc_closed(paired_inputs["closed"], paired_affinity)
        paired_arrivals = cupqc_open(paired_inputs["open"], args.arch, paired_affinity)
        paired_tls = cupqc_tls(paired_inputs["tls"], paired_affinity)
        coloc_path = args.results_dir / f"{tag}_{SYSTEM_FILES['colocation']}"
        if coloc_path.is_file():
            colocation = colocation_data(coloc_path, paired_affinity)
    if v8_inputs:
        stack_open = open_comparison(v8_inputs["open"], args.arch, paired_affinity, SYSTEM_GROUPS,
                                     SYSTEM_SCENARIOS, SYSTEM_POLICIES, 7)
        stack_tls = system_tls_data(v8_inputs["tls"], paired_affinity)
        stack_rtt = system_tls_data(v8_inputs["rtt"], paired_affinity, rtt=True)

    out.mkdir(parents=True, exist_ok=True)
    if not partial_figures:
        figure_stages(out, tag, closed, events, tuple(sorted(args.batches)), args.diagnostic_batch)
        figure_speedup(out, tag, closed, full)
        figure_open(out, tag, arrivals)
        figure_tls(out, tag, tls)
    if paired_inputs:
        figure_cupqc(out, tag, paired_events, paired_closed, paired_arrivals, paired_tls, paired_affinity,
                     colocation, event_effects)
    if v8_inputs:
        figure_system_stack(out, tag, stack_open, stack_tls, colocation, stack_rtt, paired_affinity, paired_registers)
    last = 6 if v8_inputs else 5 if paired_inputs else 4
    count = "Fig 5" if args.cupqc_only else f"Figs {'5' if args.v8_only else '1'}–{last}"
    print(f"{tag} → {out} ({count}, PDF, PNG, and LaTeX)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"HyKEM figures: {error}") from error
