#!/usr/bin/env python3
"""Build, verify, calibrate and measure HyKEM V8 on Linux."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
GROUPS = dict(zip("abc", ("X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024")))
BUCKETS = (1, 4, 8, 16, 32, 64, 128)
SCENARIOS = ("Steady", "Burst", "Load-Shift")
SLAS = (1000, 2000, 5000)


def run(*args, log=None, env=None):
    cmd = list(map(str, args))
    print(f"+ {shlex.join(cmd)}", flush=True)
    if log is None:
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    else:
        with log.open("w") as file:
            try:
                subprocess.run(cmd, stdout=file, stderr=subprocess.STDOUT, check=True, cwd=ROOT, env=env)
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"{cmd[0]} exited {error.returncode}. See {log}") from error


def output(*args, env=None):
    return subprocess.check_output(list(map(str, args)), cwd=ROOT, env=env, text=True).strip()


def physical_core(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple((topology / name).read_text().strip() for name in ("physical_package_id", "core_id"))


def affinity(cpus):
    if not re.fullmatch(r"\d+(,\d+){3}", cpus):
        raise ValueError("--cpus requires four comma-separated CPU numbers")
    ids = list(map(int, cpus.split(",")))
    if len(set(ids)) != 4 or not set(ids) <= os.sched_getaffinity(0):
        raise ValueError("--cpus must identify four different CPUs available to this process")
    if len({physical_core(cpu) for cpu in ids}) != 4:
        raise ValueError("--cpus must identify one hardware thread per physical core")
    return ",".join(map(str, sorted(ids)))


def budget_masks(cpus, budgets):
    if not budgets:
        return {}
    base = list(map(int, cpus.split(",")))
    chosen = {physical_core(cpu) for cpu in base}
    for cpu in sorted(os.sched_getaffinity(0)):
        if len(base) >= max(budgets):
            break
        core = physical_core(cpu)
        if core not in chosen:
            chosen.add(core)
            base.append(cpu)
    if max(budgets) > len(base):
        raise ValueError(f"{max(budgets)} physical cores requested, {len(base)} available")
    return {budget: ",".join(map(str, sorted(base[:budget]))) for budget in sorted(budgets)}


def device_environment(arch):
    gpu_rows = list(csv.reader(output("nvidia-smi",
        "--query-gpu=uuid,name,compute_cap,driver_version", "--format=csv,noheader").splitlines(),
        skipinitialspace=True))
    env = os.environ.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        first = visible.split(",", 1)[0]
        if first.isdecimal() and len(gpu_rows) > 1:
            raise ValueError("use a GPU UUID in CUDA_VISIBLE_DEVICES on a multi-GPU host")
        if first != "0":
            gpu_rows = [r for r in gpu_rows if r[0].startswith(first)] if first else []
    device = next((r for r in gpu_rows if r[2] in ("8.9", "12.0") and
                   (arch == "auto" or arch == "sm_" + r[2].replace(".", ""))), None)
    if not device:
        raise ValueError(f"no selected visible GPU for {arch}; select an sm_89 or sm_120 device")
    env["CUDA_VISIBLE_DEVICES"] = device[0]
    return "sm_" + device[2].replace(".", ""), device, env


def pin_config(original, cpus, destination):
    effective, count = re.subn(r"(?m)^cpu_affinity\s+[^#\n]+", f"cpu_affinity {cpus}", original.read_text())
    if count != 1:
        raise ValueError(f"expected one cpu_affinity setting in {original}")
    destination.write_text(effective)
    return destination


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))



def migration_config(overlap, base, destination):
    # A 12k minimum would saturate C's P-384 ECDHE before either policy
    # can demonstrate a stable regime. Fix the B/C grid from closed CPU
    # capacity before observing any open-loop results.
    rows = [r for r in read_rows(overlap) if r["path"] == "cpu_avx2_mt" and int(r["batch"]) == 16]
    if len(rows) != 7:
        raise ValueError(f"missing B=16 CPU calibration in {overlap}")
    capacity = mid(rows, "requests_per_s")
    grid = []
    for fraction in (0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.20):
        floor = grid[-1] + 50 if grid else 100
        grid.append(max(floor, round(capacity * fraction / 50) * 50))
    content, count = re.subn(r"(?m)^rates [^#\n]+", "rates " + " ".join(map(str, grid)), base.read_text())
    if count != 1:
        raise ValueError(f"expected one rates row in {base}")
    destination.write_text(f"# Eight rates bracket closed B=16 CPU capacity ({capacity:.1f} requests/s).\n" + content)
    return destination

def merge(sources, destination, expected_per_group, groups=None):
    group_rows = [read_rows(source) for source in sources]
    if any(len(rows) != expected_per_group for rows in group_rows):
        raise ValueError(f"expected {expected_per_group} rows per group for {destination}")
    rows = [row for group in group_rows for row in group]
    if not rows or any(row.keys() != rows[0].keys() or None in row.values() for row in rows):
        raise ValueError(f"incomplete rows or differing CSV schemas for {destination}")
    if {r["group"] for r in rows} != set(groups or GROUPS.values()):
        raise ValueError(f"unexpected groups in {destination}")
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def concat_rows(sources, destination):
    """Concatenate produced CSVs, requiring one identical, complete schema."""
    rows = [row for source in sources if source.is_file() for row in read_rows(source)]
    if not rows:
        raise ValueError(f"no rows to write for {destination}")
    fields = list(rows[0])
    if any(list(row) != fields or None in row.values() for row in rows):
        raise ValueError(f"incomplete rows or differing CSV schemas for {destination}")
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def cupqc_comparison(build, out, costs, tag, arch, cpus, certs, closed_config, open_config, frozen, env):
    pinned = ("taskset", "-c", cpus)
    python = (sys.executable, ROOT / "scripts" / "calibrate_v3_costs.py")
    files = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix=f"hykem-{tag}-cupqc-", dir=out) as work:
        scratch = Path(work)
        for key, group in GROUPS.items():
            paths = {name: scratch / f"{key}_{name}.csv" for name in ("events", "overlap", "open_loop", "tls", "colocation")}
            common = (*pinned, build / "bench_hybrid_overlap", "--group", group, "--config", closed_config,
                      "--backend", "cuda_v2", "--compare", "cupqc_async")
            run(*common, "--workspace-comparison", "--output", paths["events"], env=env)
            run(*pinned, build / "bench_gpu_colocation", "--group", group, "--cpus", cpus,
                "--output", paths["colocation"], env=env)
            run(*common, "--graph-only", "--output", paths["overlap"], env=env)
            models = {}
            for backend in ("cuda_v2", "cupqc_async"):
                models[backend] = costs / f"cost_model_{tag}_group_{key}_{backend}.yaml"
                run(*python, "--arch", arch, "--group", group, "--backend", backend,
                    "--input", paths["overlap"], "--output", models[backend], env=env)
            effective_open = group_open_config(key, open_config, paths["overlap"],
                                               out / f"{tag}_cupqc_group_{key}_open.conf", frozen)
            model_args = ("--model", models["cuda_v2"], "--cupqc-model", models["cupqc_async"])
            open_loop = (*pinned, build / "bench_open_loop", "--group", group, "--config", effective_open, *model_args)
            tls = (*pinned, build / "bench_tls_handshake", "--group", group, *model_args, "--certs", certs, "--cpus", cpus)
            if key != "c":
                paths.update({name: scratch / f"{key}_{name}.csv" for name in ("system_open_loop", "system_tls", "tls_rtt")})
                run(*open_loop, "--system-stack", "--output", paths["system_open_loop"], env=env)
                run(*tls, "--system-stack", "--concurrency", "64,128", "--output", paths["system_tls"], env=env)
                samples = [scratch / f"{key}_rtt_{rtt}.csv" for rtt in (0, 1, 10)]
                for rtt, sample in zip((0, 1, 10), samples):
                    run(*tls, "--concurrency", 128, "--rtt-ms", rtt, "--output", sample, env=env)
                merge(samples, paths["tls_rtt"], 15, (group,))
            run(*open_loop, "--output", paths["open_loop"], env=env)
            run(*tls, "--concurrency", "64,128", "--output", paths["tls"], env=env)
            for name, path in paths.items():
                files[name].append(path)
        for name, size in (("events", 7056), ("overlap", 147), ("open_loop", 648), ("tls", 30)):
            merge(files[name], out / f"{tag}_cupqc_{name}.csv", size)
        merge(files["colocation"], out / f"{tag}_gpu_colocation.csv", 112)
        hybrid_groups = (GROUPS["a"], GROUPS["b"])
        for name, size in (("system_open_loop", 1344), ("system_tls", 40), ("tls_rtt", 45)):
            merge(files[name], out / f"{tag}_{name}.csv", size, hybrid_groups)
    archive = build / "libhykem_cupqc.a"
    raw = output("cuobjdump", "--gpu-architecture", arch, "--dump-resource-usage", archive, env=env)
    resource_log = out / f"{tag}_cupqc_cuda_resources.log"
    resource_log.write_text(subprocess.run(["c++filt"], input=raw + "\n", text=True, stdout=subprocess.PIPE,
                                           check=True).stdout.replace(str(build) + "/", ""))
    record_event_resources(out, tag)


def group_open_config(key, base, overlap, destination, frozen):
    if key == "a":
        return base
    if not frozen:
        return migration_config(overlap, base, destination)
    old_config = (ROOT / "results" / f"v4_sm89_group_{key}_open.conf").read_text()
    rates = re.search(r"(?m)^rates [^\n]+", old_config).group(0)
    destination.write_text(re.sub(r"(?m)^rates [^\n]+", rates, base.read_text()))
    return destination


def mid(rows, field):
    return median(float(row[field]) for row in rows)


def rel(path, directory):
    return os.path.relpath(path, directory)


def resource_rows(log, layout=3):
    """Extract launched SoA kernel shapes, with the original symbol in the raw log."""
    names = {
        "mlkem_warp_hash": "Hash",
        "mlkem_matrix_gen_fused": "MatrixGen",
        "mlkem_noise_decode_fused": "NoiseDecode",
        "mlkem_ntt_fused": "NTT-Fused",
    }
    result = []
    current = ""
    for line in log.read_text().splitlines():
        if " Function " in line:
            current = line.strip().removeprefix("Function ")
        match = re.search(r"\bREG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", line)
        if not match:
            continue
        kind = next((name for name in names if name in current), None)
        specialization = re.search(r"WorkspaceLayout\)(\d+),\s*([34])(?:u|ul)?\s*>", current)
        if not kind or not specialization or int(specialization[1]) != layout:
            continue
        rank = specialization[2]
        reg, stack, shared, local = match.groups()
        result.append((rank, names[kind], reg, stack, local, shared))
    return sorted(set(result), key=lambda row: (row[0], list(names.values()).index(row[1])))


def cupqc_resource_rows(log):
    return [("3" if category == "3" else "4", "Encaps", reg, stack, local, shared)
            for category, reg, stack, shared, local in re.findall(
                r"encapsulate_kernel[^\n]*?SecurityCategory(?:ILj|<)([35])[^\n]*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
                log.read_text())]


def record_event_resources(out, tag):
    fields = ("peak_registers_per_thread", "peak_stack_bytes", "peak_local_bytes_per_thread", "peak_shared_bytes_per_block")
    resources = defaultdict(list)
    native = out / f"{tag}_cuda_resources.log"
    for backend, records in (("cuda_v2", resource_rows(native)), ("cuda_v2_legacy", resource_rows(native, layout=1)),
                             ("cupqc_async", cupqc_resource_rows(out / f"{tag}_cupqc_cuda_resources.log"))):
        for rank, _, *shape in records:
            resources[rank, backend].append(tuple(map(int, shape)))
    if set(resources) != {(rank, impl) for rank in ("3", "4") for impl in ("cuda_v2", "cuda_v2_legacy", "cupqc_async")}:
        raise ValueError("missing cuobjdump records for a compared ML-KEM variant")
    peaks = {key: dict(zip(fields, map(max, zip(*shapes)))) for key, shapes in resources.items()}
    path = out / f"{tag}_cupqc_events.csv"
    rows = read_rows(path)
    for row in rows:
        rank = "4" if row["group"] == GROUPS["c"] else "3"
        row.update(peaks[rank, row["implementation"]])
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sustainable_points(index, group, scenario, sla, policy):
    return sorted((k[-1], rows) for k, rows in index.items() if k[:-1] == (group, scenario, sla, policy)
                  and len(rows) == 3 and all(r["sustainable"] == "1" for r in rows))


def cupqc_report_lines(out, tag):
    events, closed, arrivals, tls = (read_rows(out / f"{tag}_cupqc_{name}.csv")
                                    for name in ("events", "overlap", "open_loop", "tls"))
    lines = ["## NVIDIA cuPQC-PK matched comparison", "",
             "Both GPU routes use the same AVX2 public-key check, host RNG, compact slot transfers, Graph replay and cleanup. "
             "The closed and TLS treatments share a CPU control and rotate the run order.", "",
             "| Group | Batch | Native kernel µs | cuPQC kernel µs | Native workspace B/request | cuPQC workspace B/request |",
             "|---|---:|---:|---:|---:|---:|"]
    backends = ("cuda_v2", "cupqc_async")
    for label, group in GROUPS.items():
        for batch in BUCKETS:
            rows = [[r for r in events if (r["group"], int(r["batch"]), r["implementation"]) == (group, batch, backend)]
                    for backend in backends]
            kernel = [f"{mid(r, 'kernel_us'):.2f}" for r in rows]
            workspace = [f"{mid(r, 'workspace_bytes_per_request'):.0f}" for r in rows]
            lines.append("| " + " | ".join((label.upper(), str(batch), *kernel, *workspace)) + " |")
    lines.extend(["", "The kernel column is the median CUDA Event interval over seven rounds of 48 isolated Graph replays. "
                  "Workspace excludes transfers and counts global scratch allocated per bucket entry.", "",
                  "| Variant | Stage | REG/thread | STACK B | LOCAL B | SHARED B/block |",
                  "|---|---|---:|---:|---:|---:|"])
    native_resource = out / f"{tag}_cuda_resources.log"
    if native_resource.exists():
        for rank, stage, reg, stack, local, shared in resource_rows(native_resource):
            lines.append(f"| cuda_v2 ML-KEM-{768 if rank == '3' else 1024} | {stage} | {reg} | {stack} | {local} | {shared} |")
    sdk_resource = out / f"{tag}_cupqc_cuda_resources.log"
    for rank, stage, reg, stack, local, shared in cupqc_resource_rows(sdk_resource):
        lines.append(f"| cuPQC ML-KEM-{768 if rank == '3' else 1024} | {stage} | {reg} | {stack} | {local} | {shared} |")
    lines.extend(["", "### Closed batches", "",
                  "Absolute cells give throughput in k requests/s and p50 / p99 in µs. Speedup cells give the "
                  "throughput, p50 and p99 speedups in that order. Bounds are paired percentile bootstrap 95% CIs "
                  "from 20,000 resamples of seven rounds.", "",
                  "| Group | Batch | CPU | cuda_v2 | cuPQC | cuda_v2 / CPU | cuPQC / CPU |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    rng = Random(10024)
    for label, group in GROUPS.items():
        for batch in BUCKETS:
            routes = ("liboqs_avx2", *backends)
            rows = [sorted((r for r in closed if (r["group"], int(r["batch"]), r["implementation"]) == (group, batch, route)),
                           key=lambda r: int(r["round"])) for route in routes]
            cells = [f"{mid(r,'requests_per_s')/1000:.2f} · {mid(r,'p50_us'):.0f}/{mid(r,'p99_us'):.0f}" for r in rows]
            for gpu_rows in rows[1:]:
                intervals = []
                for metric, numerator, denominator in (("requests_per_s", gpu_rows, rows[0]),
                                                       ("p50_us", rows[0], gpu_rows), ("p99_us", rows[0], gpu_rows)):
                    paired = [float(top[metric]) / float(bottom[metric]) for top, bottom in zip(numerator, denominator)]
                    draws = sorted(median(rng.choices(paired, k=7)) for _ in range(20_000))
                    intervals.append(f"{median(paired):.3f}× [{draws[499]:.3f}, {draws[19_499]:.3f}]")
                cells.append("<br>".join(intervals))
            lines.append("| " + " | ".join((label.upper(), str(batch), *cells)) + " |")
    index = defaultdict(list)
    for r in arrivals:
        index[r["group"], r["scenario"], int(r["sla_us"]), r["policy"], int(r["target_rate"])].append(r)
    policies = ("cpu_avx2_mt", "sla_hybrid_cuda_v2", "sla_hybrid_cupqc")
    lines.extend(["", "### Open-loop SLA", "",
                  "Cells give the highest tested offered load with 3/3 passing, median goodput in k requests/s, "
                  "p99 in µs and successful GPU share. A dash marks no tested load passing every round.", "",
                  "| Group | Scenario | SLA ms | CPU | cuda_v2 | cuPQC |", "|---|---|---:|---:|---:|---:|"])
    for label, group in GROUPS.items():
        for scene in SCENARIOS:
            for sla in SLAS:
                cells = []
                for policy in policies:
                    points = sustainable_points(index, group, scene, sla, policy)
                    if not points:
                        cells.append("—")
                        continue
                    rate, rows = points[-1]
                    cells.append(f"{rate/1000:g}/{mid(rows, 'goodput')/1000:.2f} · {mid(rows,'p99_us'):.0f} · "
                                 f"{mid(rows,'gpu_success_ratio'):.1%}")
                lines.append("| " + " | ".join((label.upper(), scene, str(sla//1000), *cells)) + " |")
    lines.extend(["", "### Complete TLS 1.3", "",
                  "Medians over five interleaved rounds, including certificate, exporter and application-record checks.", "",
                  "| Group | Connections in flight | Path | Handshakes/s | p50 / p99 µs | Negotiation / p50 | CPU µs/handshake | GPU share |",
                  "|---|---:|---|---:|---:|---:|---:|---:|"])
    for label, group in GROUPS.items():
        for concurrent in (64, 128):
            for mode in ("native_openssl_tls", "hykem_async_tls_sla_cuda_v2", "hykem_async_tls_sla_cupqc"):
                rows = [r for r in tls if (r["group"], int(r["concurrency"]), r["mode"]) == (group, concurrent, mode)]
                p50 = mid(rows, "p50_us")
                share = median(float(r["gpu_requests"]) / float(r["connections"]) for r in rows)
                lines.append(f"| {label.upper()} | {concurrent} | {mode} | {mid(rows,'handshakes_per_s'):.0f} | "
                             f"{p50:.0f}/{mid(rows,'p99_us'):.0f} | {mid(rows,'negotiation_p50_us')/p50:.1%} | "
                             f"{mid(rows,'cpu_us_per_handshake'):.1f} | {share:.1%} |")
    return lines + ["", " · ".join(f"[{name} CSV]({tag}_cupqc_{name}.csv)"
                                  for name in ("events", "overlap", "open_loop", "tls")),
                    f"[cuPQC resource log]({sdk_resource.name})", ""]


def compare_open_loop(old, current):
    previous = defaultdict(list)
    for r in old:
        previous[r["group"], r["scenario"], int(r["sla_us"]), r["policy"], int(r["target_rate"])].append(r)
    lines = ["### V6 / V8 matched arrival grids", "",
             "Highest sustainable offered rate / successful throughput in k requests/s, and p99 in µs. "
             "A dash means all tested points missed a gate in at least one round.", "",
             "| Group | Scenario | SLA ms | V6 CPU | V6 SLA | V8 CPU | V8 SLA |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for group in GROUPS.values():
        hybrid = "sla_hybrid" if group == GROUPS["a"] else "sla_hybrid_calibrated"
        for scenario in SCENARIOS:
            for sla in SLAS:
                cells = []
                for data in (previous, current):
                    for policy in ("cpu_avx2_mt", hybrid):
                        passed = sustainable_points(data, group, scenario, sla, policy)
                        if passed:
                            rate, rows = passed[-1]
                            cells.append(f"{rate/1000:g}/{mid(rows, 'goodput')/1000:.2f} · {mid(rows, 'p99_us'):.0f}")
                        else:
                            cells.append("—")
                lines.append(f"| {group} | {scenario} | {sla//1000} | " + " | ".join(cells) + " |")
    return lines + [""]


def write_report(path, arch, cpus, device, closed, arrivals, tls, resources, models, profiles, controls, certs,
                 v4_control=False, stress_rounds=20):
    parent = path.parent
    tag = path.stem.removesuffix("_report")
    lines = [
        f"# HyKEM V8 · {arch}", "",
        f"GPU **{device[1]}**, driver {device[3]}, four physical CPU cores `{cpus}`. "
        f"Source `{output('git', 'rev-parse', '--short', 'HEAD')}` and the measured working tree. "
        "Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.",
        f"Server certificate PEM SHA-256 `{hashlib.sha256((certs / 'server.pem').read_bytes()).hexdigest()}`.",
        f"CTest and {stress_rounds} repeated scheduler/TLS stress runs completed before timing.",
        f"[Environment]({tag}_env.json) · [CTest]({tag}_ctest.log) · [Stress CTest]({tag}_stress_ctest.log) · "
        f"[Device resources]({resources.name})", "",
        "## Default CUDA kernels", "",
    ]
    records = resource_rows(resources)
    if records:
        lines.extend(["| k | Kernel | Registers/thread | Stack B | Local B | Shared B/block |",
                      "|---:|---|---:|---:|---:|---:|"])
        lines.extend("| " + " | ".join(record) + " |" for record in records)
    else:
        lines.append("See the demangled cuobjdump log for rank-specific kernel resources.")
    lines.extend(["", "Group A/B use ML-KEM-768. Group C uses ML-KEM-1024.", "",
        "## Closed batches", "",
        "Seven paired rounds per bucket. End-to-end p50 and p99 cover CPU ECDHE, GPU transport, KEM and cleanup. "
        "Speedup is the median of same-round ratios. A crossover requires both p50 and throughput to improve.", "",
        "| Group | B | CPU p50/p99 µs | Graph p50/p99 µs | CPU/Graph k req/s | Graph p50/throughput speedup | Graph Tx/Tg/kernel µs |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    index = defaultdict(list)
    for row in closed:
        index[row["group"], int(row["batch"]), row["path"]].append(row)
    crossovers = []
    rng = Random(10024)
    for group in GROUPS.values():
        passing = []
        confirmed = []
        for b in BUCKETS:
            cpu = sorted(index[group, b, "cpu_avx2_mt"], key=lambda r: int(r["round"]))
            gpu = sorted(index[group, b, "gpu_overlap_graph"], key=lambda r: int(r["round"]))
            if len(cpu) != 7 or len(gpu) != 7:
                raise ValueError(f"missing seven paired rounds for {group} B={b}")
            latency_ratios = [float(c["p50_us"]) / float(g["p50_us"]) for c, g in zip(cpu, gpu)]
            rate_ratios = [float(g["requests_per_s"]) / float(c["requests_per_s"]) for c, g in zip(cpu, gpu)]
            latency, rate = median(latency_ratios), median(rate_ratios)
            if latency > 1 and rate > 1:
                passing.append(b)
                lower = [sorted(median(rng.choices(ratios, k=7)) for _ in range(20_000))[499]
                         for ratios in (latency_ratios, rate_ratios)]
                if min(lower) > 1:
                    confirmed.append(b)
            lines.append(
                f"| {group} | {b} | {mid(cpu, 'p50_us'):.1f}/{mid(cpu, 'p99_us'):.1f} "
                f"| {mid(gpu, 'p50_us'):.1f}/{mid(gpu, 'p99_us'):.1f} "
                f"| {mid(cpu, 'requests_per_s')/1000:.1f}/{mid(gpu, 'requests_per_s')/1000:.1f} "
                f"| {latency:.3f}×/{rate:.3f}× "
                f"| {mid(gpu, 't_x_us'):.1f}/{mid(gpu, 't_g_us'):.1f}/{mid(gpu, 'kernel_us'):.1f} |")
        point = f"B={min(passing)}" if passing else "outside the measured matrix"
        interval = f"B={min(confirmed)}" if confirmed else "none"
        crossovers.append(f"- {group} first point-estimate crossover {point}. First bucket with both paired 95% lower bounds above 1× {interval}.")
    lines.extend(["", "Confidence bounds use 20,000 bootstrap resamples of the seven paired rounds.", "", *crossovers, "", f"[Closed CSV]({tag}_groups_overlap.csv) · "
                  + " · ".join(f"[Group {k.upper()} profile]({profile.name})" for k, profile in profiles.items()), ""])
    if controls:
        lines.extend(["### Same-key-size Group A control", "",
            "The pre-V4 and V8 Group A binaries ran the same closed matrix sequentially. "
            "This check measures potential implementation regressions with identical parameters.", "",
            "| B | V3/V8 Graph p50 µs | V3/V8 Graph kernel µs |",
            "|---:|---:|---:|"])
        for b in BUCKETS:
            old = [r for r in controls if int(r["batch"]) == b and r["path"] == "gpu_overlap_graph"]
            new = index[GROUPS["a"], b, "gpu_overlap_graph"]
            lines.append(f"| {b} | {mid(old, 'p50_us'):.1f}/{mid(new, 'p50_us'):.1f} | "
                         f"{mid(old, 'kernel_us'):.1f}/{mid(new, 'kernel_us'):.1f} |")
        lines.extend(["", f"[Group A implementation control]({tag}_group_a_v3_control.csv)", ""])

    lines.extend(["## Open-loop migration", "",
        "A sustainable test point passes the pre-set success, p99, timeout and queue growth gates in all three repetitions. "
        "Each cell shows the highest sustainable offered rate / goodput in k req/s, then p99 in ms and median successful GPU share. "
        "Policies share each offered trace and the configured thresholds. Group A uses its original load grid. "
        + ("This native control uses the measured V4 cost tables and the exact V4 arrival grids. " if v4_control else
           "B/C grids bracket each group's measured B=16 CPU throughput. ") +
        f"[B arrivals]({tag}_group_b_open.conf) · [C arrivals]({tag}_group_c_open.conf)",
        "", "| Group | Scenario | SLA ms | CPU | Fixed (A) / Reuse A (B/C) | Group calibration |",
        "|---|---|---:|---:|---:|---:|"])
    index = defaultdict(list)
    for r in arrivals:
        index[r["group"], r["scenario"], int(r["sla_us"]), r["policy"], int(r["target_rate"])].append(r)
    effective = []
    for group in GROUPS.values():
        group_a = group == GROUPS["a"]
        secondary = "fixed_batch_gpu" if group_a else "sla_hybrid_reuse_a"
        calibrated = "sla_hybrid" if group_a else "sla_hybrid_calibrated"
        for scenario in SCENARIOS:
            for sla in SLAS:
                row = [group, scenario, str(sla // 1000)]
                rates = {}
                for policy in ("cpu_avx2_mt", secondary, calibrated):
                    passed = sustainable_points(index, group, scenario, sla, policy)
                    rates[policy] = [rate for rate, v in passed if all(float(r["gpu_success_ratio"]) > 0 for r in v)]
                    if not passed:
                        row.append("—")
                        continue
                    target, v = passed[-1]
                    row.append(f"{target/1000:g}/{mid(v,'goodput')/1000:.2f} · {mid(v,'p99_us')/1000:.3f} · "
                               f"{mid(v,'gpu_success_ratio'):.1%}")
                lines.append("| " + " | ".join(row) + " |")
                fmt = lambda name: ", ".join(f"{rate/1000:g}" for rate in rates[name]) or "—"
                effective.append(f"| {group} | {scenario} | {sla//1000} | {fmt(secondary)} | {fmt(calibrated)} |")
    lines.extend(["", "Effective GPU offload points had positive successful GPU share in all three passing rounds.",
        "Values are tested offered rates in k req/s.", "",
        "| Group | Scenario | SLA ms | Fixed (A) / Reuse A (B/C) | Group calibration |", "|---|---|---:|---:|---:|", *effective, "",
        f"[Open-loop CSV]({tag}_open_loop.csv) · "
        + " · ".join(f"[Group {k.upper()} costs]({rel(model, parent)})" for k, model in models.items()), ""])
    if v4_control:
        old = read_rows(ROOT / "results" / "v6_sm89_open_loop.csv")
        lines.extend(compare_open_loop(old, index))
    lines.extend(["## Complete TLS 1.3 handshake", "",
        "Medians across five interleaved rounds. Four pinned workers run the same original certificate validation, "
        "exporter and application-record checks on all paths. Each async worker owns its paused OpenSSL jobs. "
        "Negotiation spans ClientHello through ServerHello and the percentage divides phase p50 by verified session p50. "
        "TLS uses a 5 ms soft KEM routing target and an independent 10 s failure timeout.",
        "", "| Group | Concurrent | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs "
        "| Negotiation p50 µs (% of wall) | Scheduler CPU µs/handshake | GPU share |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    old_tls = read_rows(ROOT / "results" / "v5_sm89_tls_handshake.csv") if v4_control else []
    modes = ("native_openssl_tls", "hykem_async_tls_fixed", "hykem_async_tls_sla")
    for group in GROUPS.values():
        for concurrency in (64, 128, 256):
            selections = [(mode, [r for r in tls if r["group"] == group and r["mode"] == mode
                                    and int(r["concurrency"]) == concurrency]) for mode in modes]
            if concurrency == 64 and old_tls:
                selections[:0] = [("V5 " + mode, [r for r in old_tls if r["group"] == group and r["mode"] == mode
                                                   and int(r["concurrency"]) == concurrency]) for mode in modes]
            for mode, rows in selections:
                wall = mid(rows, "p50_us")
                cert, negotiation = mid(rows, "cert_verify_p50_us"), mid(rows, "negotiation_p50_us")
                share = median(float(r["gpu_requests"]) / float(r["connections"]) for r in rows)
                scheduler_cpu = f"{mid(rows, 'scheduler_cpu_us_per_handshake'):.1f}" if "scheduler_cpu_us_per_handshake" in rows[0] else "—"
                lines.append(f"| {group} | {concurrency} | {mode} | {mid(rows,'handshakes_per_s'):.0f} "
                             f"| {wall:.0f}/{mid(rows,'p95_us'):.0f}/{mid(rows,'p99_us'):.0f} "
                             f"| {mid(rows,'cpu_us_per_handshake'):.1f} | {cert:.1f} "
                             f"| {negotiation:.1f} ({negotiation/wall:.1%}) | {scheduler_cpu} | {share:.1%} |")
    lines.extend(["", f"[Full TLS CSV]({tag}_tls_handshake.csv)", "",
        "## RTX 5090 reproduction", "",
        "Use CUDA 12.8 or later on the sm_120 host. An optional cuPQC package must support the selected toolkit "
        "and device targets. [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)",
        "", "```bash",
        "python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap",
        '# Optional dual-architecture binary with the same sm_120 measurements',
        "python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --cuda-architectures '89;120'",
        "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize_budget(group, budget, mask, hybrid, closed, offered):
    summaries = []
    index = defaultdict(list)
    for r in offered:
        index[r["group"], r["scenario"], int(r["sla_us"]), r["policy"], int(r["target_rate"])].append(r)
    closed_crossing = None
    for batch in BUCKETS:
        cpu, gpu = ([r for r in closed if r["group"] == group and int(r["batch"]) == batch and r["path"] == path]
                    for path in ("cpu_avx2_mt", "gpu_overlap_graph"))
        if len(cpu) != 7 or len(gpu) != 7:
            raise ValueError(f"missing paired B={batch} measurements at {budget} cores")
        pairs = zip(sorted(cpu, key=lambda r: int(r["round"])), sorted(gpu, key=lambda r: int(r["round"])))
        ratios = [(float(c["p50_us"]) / float(g["p50_us"]),
                   float(g["requests_per_s"]) / float(c["requests_per_s"])) for c, g in pairs]
        if all(median(x) > 1 for x in zip(*ratios)):
            closed_crossing = batch
            break
    for sla in SLAS:
        cpu, gpu = (sustainable_points(index, group, "Steady", sla, policy)
                    for policy in ("cpu_avx2_mt", hybrid))
        active = [rate for rate, rows in gpu if all(float(r["gpu_success_ratio"]) > 0 for r in rows)]
        cpu_points = dict(cpu)
        crossings = [rate for rate, rows in gpu if rate in active and rate in cpu_points
                     and mid(rows, "goodput") > mid(cpu_points[rate], "goodput")
                     and mid(rows, "p99_us") < mid(cpu_points[rate], "p99_us")]
        summary = dict(group=group, cores=budget, affinity=mask, sla_us=sla,
                       first_closed_gpu_batch=closed_crossing,
                       first_steady_offload_rate=min(active, default=None),
                       first_steady_cpu_gpu_crossover=min(crossings, default=None))
        for label, passing in (("cpu", cpu), ("sla", gpu)):
            rate, rows = passing[-1] if passing else (None, None)
            summary.update({f"{label}_max_rate": rate,
                            f"{label}_goodput": round(mid(rows, "goodput"), 3) if rows else None,
                            f"{label}_p99_us": round(mid(rows, "p99_us"), 3) if rows else None,
                            f"{label}_gpu_share": mid(rows, "gpu_success_ratio") if rows else None})
        summaries.append(summary)
    return summaries


def core_budget_experiment(masks, selected_groups, arch, build, out, tag, overlap, arrivals,
                           closed_config, open_configs, env):
    """Keep a common arrival grid while profiling and calibrating each physical CPU budget."""
    summaries = []
    for budget, mask in masks.items():
        if budget != 4:
            directory = out / f"{tag}_cores{budget}"
            directory.mkdir(parents=True, exist_ok=True)
            config = pin_config(closed_config, mask, directory / "bench_v1.conf")
        for key in selected_groups:
            group = GROUPS[key]
            if budget == 4:
                closed, offered = read_rows(overlap[key]), read_rows(arrivals[key])
            else:
                closed_csv = directory / f"{key}_overlap.csv"
                cost = directory / f"{key}_cost.yaml"
                open_cfg = pin_config(open_configs[key], mask, directory / f"{key}_open.conf")
                arrivals_csv = directory / f"{key}_open_loop.csv"
                run("taskset", "-c", mask, build / "bench_hybrid_overlap", "--group", group,
                    "--backend", "cuda_v2", "--config", config, "--output", closed_csv, env=env)
                run(sys.executable, ROOT / "scripts" / "calibrate_v3_costs.py", "--arch", arch,
                    "--group", group, "--input", closed_csv, "--output", cost, env=env)
                run("taskset", "-c", mask, build / "bench_open_loop", "--group", group, "--config", open_cfg,
                    "--model", cost, "--core-budget", budget, "--scenario", "Steady", "--output", arrivals_csv, env=env)
                closed, offered = read_rows(closed_csv), read_rows(arrivals_csv)
            hybrid = "sla_hybrid_calibrated" if budget == 4 and key != "a" else "sla_hybrid"
            summaries.extend(summarize_budget(group, budget, mask, hybrid, closed, offered))
    path = out / f"{tag}_core_budgets.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    return path


def append_timing_report(report, timing_result, timing_alarm, timing, audit, figures, budget_summary):
    timing_csv = timing.with_suffix(".csv")
    with report.open("a") as file:
        file.write("\n## Timing and paper output\n\n")
        verdict = "formal timing gate raised an alarm" if timing_alarm else "formal timing gate passed"
        file.write(f"{timing_result['samples_per_panel']:,} samples per timing panel. The {verdict}. "
                   "An absence of detected timing differences is not a formal side-channel proof.\n\n")
        file.write("| Group | Panel | Peak absolute t | Crop | Peak checkpoint | Diverging |\n"
                   "|---|---|---:|---|---:|---|\n")
        for panel in timing_result["panels"]:
            peak = panel["peak_abs_t"]
            peak_text = f"{peak:.3f}" if peak is not None else "invalid"
            file.write(f"| {panel['group']} | {panel['experiment']} | {peak_text} | {panel['peak_crop']} "
                       f"| {panel['peak_sample_count']:,} | {panel['diverging']} |\n")
        file.write(f"\n[Timing JSON]({timing.name}) · [Timing CSV]({timing_csv.name}) · [CUDA audit]({audit.name}) · "
                   f"[Paper figures]({figures.name}/)\n")
        if budget_summary:
            file.write(f"\n[Physical CPU budgets]({budget_summary.name})\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_89", "sm_120", "auto"), required=True)
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--cuda-architectures", help="override the CMake target list, e.g. '89;120'")
    parser.add_argument("--cuda-compiler", type=Path, help="nvcc path if it is outside PATH")
    parser.add_argument("--cupqc-root", type=Path, help="compatible SDK root, defaults to CUPQC_ROOT or CUPQC_SDK_DIR")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--cost-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--certs", type=Path, default=ROOT / "configs" / "certs")
    parser.add_argument("--bootstrap", action="store_true", help="build pinned OpenSSL and liboqs if absent")
    counters = parser.add_mutually_exclusive_group()
    counters.add_argument("--skip-ncu", action="store_true", help="collect CUDA Events only")
    counters.add_argument("--require-ncu", action="store_true", help="fail if actual counter tables are unavailable")
    parser.add_argument("--core-budgets", help="optional comma-separated physical core budgets, e.g. 2,4,8")
    parser.add_argument("--budget-groups", default="a,b,c", help="groups for the separate Steady ablation: a,b,c")
    parser.add_argument("--timing-samples", type=int, default=200_000, help="formal timing samples per test panel")
    parser.add_argument("--baseline-sass", type=Path, help="optional matching-architecture cuobjdump SASS control")
    parser.add_argument("--full-offload-csv", type=Path, help="optional independent closed full-offload figure overlay")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--freeze-v4-sm89", action="store_true", help="preserve the V4 sm_89 cost tables and rate grids")
    parser.add_argument("--stress-rounds", type=int, default=20, help="repeat the scheduler and parallel TLS CTest")
    parser.add_argument("--v3-control-bench", type=Path, help="optional pre-V4 overlap binary for a same-host Group A control")
    parser.add_argument("--probe-batches", default="",
                        help="exploratory batch sizes outside the frozen matrix, e.g. 256")
    parser.add_argument("--ncu-fallback", action="store_true",
                        help="record unavailable counter tables as a warning instead of failing")
    args = parser.parse_args()
    sdk_root = args.cupqc_root or os.environ.get("CUPQC_ROOT") or os.environ.get("CUPQC_SDK_DIR")
    sdk_root = Path(sdk_root).expanduser().resolve() if sdk_root else None
    if args.jobs < 1 or args.stress_rounds < 1:
        raise ValueError("--jobs and --stress-rounds must be positive")
    if args.timing_samples < 200_000 or args.timing_samples % 2:
        raise ValueError("formal timing requires an even sample count of at least 200,000 per panel")
    if importlib.util.find_spec("matplotlib") is None:
        raise ValueError("install requirements.txt with this Python interpreter before the suite")
    cpus = affinity(args.cpus)
    budgets = args.core_budgets.split(",") if args.core_budgets else []
    if not set(budgets) <= {"2", "4", "8"} or len(set(budgets)) != len(budgets):
        raise ValueError("--core-budgets requires distinct values from 2,4,8")
    masks = budget_masks(cpus, list(map(int, budgets)))
    budget_groups = args.budget_groups.split(",")
    if not set(budget_groups) <= set(GROUPS) or len(set(budget_groups)) != len(budget_groups):
        raise ValueError("--budget-groups requires distinct values from a,b,c")
    arch, device, env = device_environment(args.arch)
    if args.freeze_v4_sm89 and (arch != "sm_89" or cpus != "0,2,4,6"):
        raise ValueError("V4 controls use sm_89 and CPUs 0,2,4,6")
    target = arch.removeprefix("sm_")
    cuda_archs = args.cuda_architectures or target
    if not {target, f"{target}-real"}.intersection(cuda_archs.split(";")):
        raise ValueError(f"--cuda-architectures must include native {target} code")
    nvcc = args.cuda_compiler or shutil.which("nvcc")
    if not nvcc:
        raise ValueError("nvcc missing. Install the CUDA Toolkit or use --cuda-compiler")
    nvcc = Path(nvcc).resolve()
    env["PATH"] = str(nvcc.parent) + os.pathsep + env.get("PATH", "")
    version = re.search(r"release (\d+)\.(\d+)", output(nvcc, "--version", env=env))
    if not version or (re.search(r"(?:^|;)120(?:-(?:real|virtual))?(?:;|$)", cuda_archs)
                       and tuple(map(int, version.groups())) < (12, 8)):
        raise ValueError("sm_120 compilation requires CUDA Toolkit 12.8 or newer")
    out = args.output_dir.resolve()
    costs = args.cost_dir.resolve()
    certs = args.certs.resolve()
    tag = "v8_" + arch.replace("_", "")
    build = (args.build_dir or ROOT / ("build-" + tag.replace("_", "-"))).resolve()
    for directory in (out, costs):
        directory.mkdir(parents=True, exist_ok=True)

    deps = ROOT / "third_party" / "install"
    openssl = deps / "openssl" / "bin" / "openssl"
    if args.bootstrap and (not openssl.is_file() or not (deps / "liboqs" / "include" / "oqs" / "oqs.h").is_file()):
        run("bash", ROOT / "scripts" / "build_dependencies.sh", "all", log=out / f"{tag}_deps.log", env=env)
    if not all((certs / name).is_file() for name in ("ca.pem", "server.pem", "server.key")):
        cert_env = env.copy()
        if openssl.is_file():
            cert_env["OPENSSL"] = str(openssl)
        run("bash", ROOT / "scripts" / "gen_test_certs.sh", certs, env=cert_env)

    configure = ["cmake", "-S", ROOT, "-B", build, "-DHYKEM_TEST_CUDA=ON", "-DHYKEM_ENABLE_CUDA=ON",
                 "-DBUILD_TESTING=ON", "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
                 f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCUDAToolkit_ROOT={nvcc.parent.parent}",
                 f"-DHYKEM_CERT_DIR={certs}",
                 f"-DPython3_EXECUTABLE={sys.executable}"]
    if not (build / "CMakeCache.txt").is_file() and shutil.which("ninja"):
        configure.extend(["-G", "Ninja"])
    configure.extend([f"-DCUPQC_ROOT={sdk_root or ''}", f"-DHYKEM_HAVE_CUPQC={'ON' if sdk_root else 'OFF'}"])
    run(*configure, log=out / f"{tag}_configure.log", env=env)
    # A build directory that was configured with a different nvcc path can be
    # re-detected and silently fall back to CMake's default architecture, which
    # then JITs foreign PTX instead of running native code. Refuse that state.
    cached = (build / "CMakeCache.txt").read_text()
    match = re.search(r"^CMAKE_CUDA_ARCHITECTURES:[A-Z]+=(.+)$", cached, re.M)
    resolved = match.group(1).strip() if match else ""
    if resolved != cuda_archs:
        raise RuntimeError(
            f"CMake resolved CMAKE_CUDA_ARCHITECTURES to '{resolved}', expected '{cuda_archs}'. "
            "Reconfigure a clean build directory; a stale one falls back to a default "
            "architecture and JITs foreign PTX instead of native code.")
    run("cmake", "--build", build, "--parallel", args.jobs, log=out / f"{tag}_build.log", env=env)
    snapshot = [sys.executable, ROOT / "scripts" / "collect_env_snapshot.py",
                "--build-dir", build, "--output", out / f"{tag}_env.json"]
    if openssl.is_file():
        snapshot.extend(["--openssl", openssl])
    pinned = ("taskset", "-c", cpus)
    run(*pinned, *snapshot, env=env)
    gates = out / f"{tag}_ctest.log"
    run(*pinned, "ctest", "--test-dir", build, "--output-on-failure", "-V", log=gates, env=env)
    run(*pinned, "ctest", "--test-dir", build, "--output-on-failure", "-V", "-R", "^scheduler_and_pipeline$",
        "--repeat", f"until-fail:{args.stress_rounds}", log=out / f"{tag}_stress_ctest.log", env=env)
    resource_log = out / f"{tag}_cuda_resources.log"
    raw = output("cuobjdump", "--gpu-architecture", arch, "--dump-resource-usage", build / "libhykem_gpu.a", env=env)
    resource_log.write_text(subprocess.run(["c++filt"], input=raw + "\n", text=True,
                                           stdout=subprocess.PIPE, check=True).stdout)
    resource_log.write_text(resource_log.read_text().replace(str(build) + "/", ""))

    audit = out / f"{tag}_constant_time_audit.md"
    audit_control = ["--baseline-sass", args.baseline_sass.resolve()] if args.baseline_sass else []
    run(sys.executable, ROOT / "scripts" / "audit_constant_time.py", "--build-dir", build, "--arch", arch,
        "--cuobjdump", nvcc.parent / "cuobjdump", "--output", audit, *audit_control, env=env)

    overlap, arrivals, tls, models, profiles, open_configs = {}, {}, {}, {}, {}, {}
    counter_failures = []
    budget_summary = None
    closed_config = pin_config(ROOT / "configs" / "bench_v1.conf", cpus, out / f"{tag}_bench_v1.conf")
    open_config = pin_config(ROOT / "configs" / "bench_open_loop.conf", cpus, out / f"{tag}_bench_open_loop.conf")
    if sdk_root:
        cupqc_comparison(build, out, costs, tag, arch, cpus, certs, closed_config, open_config, args.freeze_v4_sm89, env)
    with tempfile.TemporaryDirectory(prefix=f"hykem-{tag}-", dir=out) as work:
        scratch = Path(work)
        for key, group in GROUPS.items():
            overlap[key] = scratch / f"{tag}_group_{key}_overlap.csv"
            models[key] = costs / f"cost_model_{tag}_group_{key}.yaml"
            run(*pinned, build / "bench_hybrid_overlap", "--group", group, "--backend", "cuda_v2",
                "--config", closed_config, "--output", overlap[key], env=env)
            if args.freeze_v4_sm89:
                models[key] = ROOT / "configs" / f"cost_model_sm89_group_{key}.yaml"
            else:
                run(sys.executable, ROOT / "scripts" / "calibrate_v3_costs.py",
                    "--arch", arch, "--group", group, "--input", overlap[key], "--output", models[key], env=env)
        closed = merge(overlap.values(), out / f"{tag}_groups_overlap.csv", 196)
        probes = [int(item) for item in args.probe_batches.split(",") if item]
        if probes:
            probe_sources = []
            for key, group in GROUPS.items():
                for size in probes:
                    probe = scratch / f"{tag}_group_{key}_probe_{size}.csv"
                    run(*pinned, build / "bench_hybrid_overlap", "--group", group, "--backend", "cuda_v2",
                        "--config", closed_config, "--probe-batch", str(size), "--output", probe, env=env)
                    probe_sources.append(probe)
            concat_rows(probe_sources, out / f"{tag}_probe_batches.csv")
        controls = []
        if args.v3_control_bench:
            control = out / f"{tag}_group_a_v3_control.csv"
            run(*pinned, args.v3_control_bench.resolve(), "--backend", "cuda_v2",
                "--config", closed_config, "--output", control, env=env)
            controls = read_rows(control)

        for key, group in GROUPS.items():
            arrivals[key] = scratch / f"open_{key}.csv"
            strategy = ["--reuse-model", models["a"]] if key != "a" else []
            group_config = group_open_config(key, open_config, overlap[key], out / f"{tag}_group_{key}_open.conf",
                                             args.freeze_v4_sm89)
            open_configs[key] = group_config
            run(*pinned, build / "bench_open_loop", "--group", group, "--config", group_config,
                "--model", models[key], *strategy, "--output", arrivals[key], env=env)
        open_loop = merge(arrivals.values(), out / f"{tag}_open_loop.csv", 648)

        for key, group in GROUPS.items():
            tls[key] = scratch / f"tls_{key}.csv"
            run(*pinned, build / "bench_tls_handshake", "--group", group, "--model", models[key],
                "--certs", certs, "--cpus", cpus, "--output", tls[key], env=env)
        handshakes = merge(tls.values(), out / f"{tag}_tls_handshake.csv", 45)
        if not sdk_root:
            rtt_sources = []
            for key in ("a", "b"):
                produced = []
                for rtt in (0, 1, 10):
                    sample = scratch / f"{tag}_rtt_{key}_{rtt}.csv"
                    run(*pinned, build / "bench_tls_handshake", "--group", GROUPS[key], "--model", models[key],
                        "--certs", certs, "--cpus", cpus, "--concurrency", "128", "--rtt-ms", str(rtt),
                        "--output", sample, env=env)
                    produced.append(sample)
                group_rtt = scratch / f"{tag}_rtt_{key}_all.csv"
                concat_rows(produced, group_rtt)
                rtt_sources.append(group_rtt)
            concat_rows(rtt_sources, out / f"{tag}_tls_rtt.csv")

        if masks:
            budget_summary = core_budget_experiment(masks, budget_groups, arch, build, out, tag, overlap, arrivals,
                                                     closed_config, open_configs, env)

        for key, group in GROUPS.items():
            profiles[key] = out / f"{tag}_group_{key}_ncu.md"
            try:
                event_csv = profiles[key].with_name(profiles[key].stem + "_events.csv")
                event_csv.unlink(missing_ok=True)
                run(sys.executable, ROOT / "scripts" / "profile_ncu.py", "--bench", build / "bench_hybrid_overlap",
                    "--config", closed_config, "--backend", "cuda_v2", "--group", group, "--batch", "128",
                    "--events", *(["--no-ncu"] if args.skip_ncu else []), "--output", profiles[key], env=env)
            except subprocess.CalledProcessError:
                # Counter availability is an optional diagnostic. A fresh
                # valid Event fallback is enough to close this stage.
                if not event_csv.is_file() or not read_rows(event_csv):
                    raise
            if args.require_ncu and "| Kernel |" not in profiles[key].read_text():
                counter_failures.append(group)
        stage_event_rows = []
        for key, group in GROUPS.items():
            source = out / f"{tag}_group_{key}_ncu_events.csv"
            if source.is_file():
                stage_event_rows.extend({"group": group, **row} for row in read_rows(source))
        if stage_event_rows:
            destination = out / f"{tag}_stage_events.csv"
            with destination.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(stage_event_rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(stage_event_rows)

    timing = out / f"v8_dudect_{arch.replace('_', '')}.json"
    timing_csv = timing.with_suffix(".csv")
    timing.unlink(missing_ok=True)
    timing_csv.unlink(missing_ok=True)
    timing_args = [item for key in GROUPS for item in (f"--model-{key}", models[key])]
    timing_alarm = False
    try:
        run(*pinned, build / "test_dudect_timing", "--samples", args.timing_samples, "--arch", arch,
            "--json", timing, "--csv", timing_csv, *timing_args, env=env)
    except subprocess.CalledProcessError:
        if not timing.is_file() or not timing_csv.is_file():
            raise
        timing_alarm = True

    timing_result = json.loads(timing.read_text())
    if timing_result["arch"] != arch or timing_result["samples_per_panel"] != args.timing_samples or len(timing_result["panels"]) != 12:
        raise ValueError("incomplete formal timing report")
    timing_alarm |= not timing_result["gate_passed"]
    report = out / f"{tag}_report.md"
    write_report(report, arch, cpus, device, closed, open_loop, handshakes, resource_log, models, profiles, controls, certs,
                 args.freeze_v4_sm89, args.stress_rounds)
    if sdk_root:
        from report_v8 import v8_sections

        with report.open("a") as file:
            file.write("\n" + "\n".join(cupqc_report_lines(out, tag) + v8_sections(out, tag)))
    figures = out / f"figures_{arch.replace('_', '')}"
    overlay = ["--full-offload-csv", args.full_offload_csv.resolve()] if args.full_offload_csv else []
    run(sys.executable, ROOT / "scripts" / "generate_paper_figures.py", "--results-dir", out, "--arch", arch,
        "--revision", "v8", "--out-dir", figures, *overlay, env=env)
    append_timing_report(report, timing_result, timing_alarm, timing, audit, figures, budget_summary)
    print(report)
    if counter_failures and args.ncu_fallback:
        note = out / f"{tag}_ncu_fallback.md"
        note.write_text(
            "# Counter fallback\n\n"
            "Nsight Compute could not expose hardware counters for: "
            + ", ".join(counter_failures)
            + ".\n\nEach per-group report keeps the CUDA Event stages and the recorded\n"
            "`ERR_NVGPUCTRPERM` reason. See `scripts/profile_ncu.py`.\n")
        print(f"warning: counters unavailable for {', '.join(counter_failures)}; see {note}")
        counter_failures = []
    if timing_alarm or counter_failures:
        failures = (["see the formal timing gate results"] if timing_alarm else [])
        if counter_failures:
            failures.append("NCU counter table missing for " + ", ".join(counter_failures))
        raise RuntimeError("; ".join(failures))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"HyKEM suite: {error}") from error
