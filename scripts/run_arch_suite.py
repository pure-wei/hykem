#!/usr/bin/env python3
"""Build, verify, calibrate and measure HyKEM V4 on four Linux CPU cores."""

import argparse
import csv
import hashlib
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


def affinity(cpus):
    if not re.fullmatch(r"\d+(,\d+){3}", cpus):
        raise ValueError("--cpus requires four comma-separated CPU numbers")
    ids = list(map(int, cpus.split(",")))
    if len(set(ids)) != 4 or not set(ids) <= os.sched_getaffinity(0):
        raise ValueError("--cpus must identify four different CPUs available to this process")
    siblings = [Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") for cpu in ids]
    if all(path.is_file() for path in siblings) and len({path.read_text().strip() for path in siblings}) != 4:
        raise ValueError("--cpus must identify one hardware thread per physical core")
    return ",".join(map(str, sorted(ids)))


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


def effective_config(name, cpus, scratch):
    original = ROOT / "configs" / name
    content = original.read_text()
    effective, count = re.subn(r"(?m)^cpu_affinity\s+[^#\n]+", f"cpu_affinity {cpus}", content)
    if count != 1:
        raise ValueError(f"expected one cpu_affinity setting in {original}")
    if content == effective:
        return original
    path = scratch / name
    path.write_text(effective)
    return path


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

def merge(sources, destination, expected_per_group):
    group_rows = [read_rows(source) for source in sources]
    if any(len(rows) != expected_per_group for rows in group_rows):
        raise ValueError(f"expected {expected_per_group} rows per group for {destination}")
    rows = [row for group in group_rows for row in group]
    if not rows or any(row.keys() != rows[0].keys() or None in row.values() for row in rows):
        raise ValueError(f"incomplete rows or differing CSV schemas for {destination}")
    if {r["group"] for r in rows} != set(GROUPS.values()):
        raise ValueError(f"expected data from all three groups in {destination}")
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def mid(rows, field):
    return median(float(row[field]) for row in rows)


def rel(path, directory):
    return os.path.relpath(path, directory)


def resource_rows(log):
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
        if not kind or "WorkspaceLayout)1" not in current:
            continue
        if re.search(r"\b[34](?:u|ul)?\s*[,>]", current):
            rank = re.search(r"\b([34])(?:u|ul)?\s*[,>]", current).group(1)
        else:
            rank = "3"
        reg, stack, shared, local = match.groups()
        result.append((rank, names[kind], reg, stack, local, shared))
    return sorted(set(result), key=lambda row: (row[0], list(names.values()).index(row[1])))


def write_report(path, arch, cpus, device, closed, arrivals, tls, resources, models, profiles, controls, certs):
    parent = path.parent
    tag = path.stem.removesuffix("_report")
    lines = [
        f"# HyKEM V4 · {arch}", "",
        f"GPU **{device[1]}**, driver {device[3]}, four physical CPU cores `{cpus}`. "
        f"Source `{output('git', 'rev-parse', '--short', 'HEAD')}` and the measured working tree. "
        "Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.",
        f"Server certificate PEM SHA-256 `{hashlib.sha256((certs / 'server.pem').read_bytes()).hexdigest()}`.",
        f"[Environment]({tag}_env.json) · [CTest]({tag}_ctest.log) · [Device resources]({resources.name})", "",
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
            "The Group A binary built from the pre-V4 revision and the V4 binary ran the same closed matrix sequentially. "
            "This check measures potential implementation regressions with identical parameters.", "",
            "| B | V3/V4 Graph p50 µs | V3/V4 Graph kernel µs |",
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
        "The policies reuse each workload trace and scheduler thresholds. Reuse consumes the Group A table from the same suite. "
        "Group A uses the original load grid. Each B/C grid samples 5%, 10%, 20%, 35%, 50%, 70%, 90% and 120% of "
        "that group's measured B=16 CPU throughput, rounded to 50 req/s. This brackets the CPU capacity before open-loop timing. "
        f"[B arrivals]({tag}_group_b_open.conf) · [C arrivals]({tag}_group_c_open.conf)",
        "", "| Group | Scenario | SLA ms | CPU | Reuse A | Recalibrated |",
        "|---|---|---:|---:|---:|---:|"])
    index = defaultdict(list)
    for r in arrivals:
        index[r["group"], r["scenario"], int(r["sla_us"]), r["policy"], int(r["target_rate"])].append(r)
    effective = []
    for group in (GROUPS["b"], GROUPS["c"]):
        for scenario in SCENARIOS:
            for sla in SLAS:
                row = [group, scenario, str(sla // 1000)]
                rates = {}
                for policy in ("cpu_avx2_mt", "sla_hybrid_reuse_a", "sla_hybrid_calibrated"):
                    passed = sorted((k[-1], v) for k, v in index.items() if k[:-1] == (group, scenario, sla, policy)
                                    and len(v) == 3 and all(r["sustainable"] == "1" for r in v))
                    rates[policy] = [rate for rate, v in passed if all(float(r["gpu_success_ratio"]) > 0 for r in v)]
                    if not passed:
                        row.append("—")
                        continue
                    target, v = passed[-1]
                    row.append(f"{target/1000:g}/{mid(v,'goodput')/1000:.2f} · {mid(v,'p99_us')/1000:.3f} · "
                               f"{mid(v,'gpu_success_ratio'):.1%}")
                lines.append("| " + " | ".join(row) + " |")
                fmt = lambda name: ", ".join(f"{rate/1000:g}" for rate in rates[name]) or "—"
                effective.append(f"| {group} | {scenario} | {sla//1000} | {fmt('sla_hybrid_reuse_a')} | "
                                 f"{fmt('sla_hybrid_calibrated')} |")
    lines.extend(["", "Effective GPU offload points had positive successful GPU share in all three passing rounds.",
        "Values are tested offered rates in k req/s.", "",
        "| Group | Scenario | SLA ms | Reuse A | Recalibrated |", "|---|---|---:|---:|---:|", *effective, "",
        f"[Open-loop CSV, including the Group A control]({tag}_groups_open_loop.csv) · "
        + " · ".join(f"[Group {k.upper()} costs]({rel(model, parent)})" for k, model in models.items()), ""])
    lines.extend(["## Complete TLS 1.3 handshake", "",
        "Medians across rounds. The certificate column is the client certificate verifier. "
        "Negotiation spans ClientHello emission through ServerHello emission, including state transitions and scheduling. "
        "Both paths charge exporter comparison and two post-handshake application record checks. "
        "Percentages divide phase p50 by the verified session p50. Round throughput charges one async provider context setup "
        "and shutdown. The fixed GPU batching policy is a controlled offload experiment.",
        "", "| Group | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs (% of wall) "
        "| Negotiation p50 µs (% of wall) | GPU share |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for group in GROUPS.values():
        for mode in ("native_openssl_tls", "hykem_async_tls"):
            rows = [r for r in tls if r["group"] == group and r["mode"] == mode]
            wall = mid(rows, "p50_us")
            cert, negotiation = mid(rows, "cert_verify_p50_us"), mid(rows, "negotiation_p50_us")
            share = median(float(r["gpu_requests"]) / float(r["connections"]) for r in rows)
            lines.append(f"| {group} | {mode} | {mid(rows,'handshakes_per_s'):.0f} "
                         f"| {wall:.0f}/{mid(rows,'p95_us'):.0f}/{mid(rows,'p99_us'):.0f} "
                         f"| {mid(rows,'cpu_us_per_handshake'):.1f} "
                         f"| {cert:.1f} ({cert/wall:.1%}) | {negotiation:.1f} ({negotiation/wall:.1%}) | {share:.1%} |")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_89", "sm_120", "auto"), required=True)
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--cuda-architectures", help="override the CMake target list, e.g. '89;120'")
    parser.add_argument("--cuda-compiler", type=Path, help="nvcc path if it is outside PATH")
    parser.add_argument("--cupqc-root", type=Path, help="optional compatible cuPQC SDK root")
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--cost-dir", type=Path, default=ROOT / "configs")
    parser.add_argument("--certs", type=Path, default=ROOT / "configs" / "certs")
    parser.add_argument("--bootstrap", action="store_true", help="build pinned OpenSSL and liboqs if absent")
    parser.add_argument("--skip-ncu", action="store_true", help="collect CUDA Events only")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--v3-control-bench", type=Path, help="optional pre-V4 overlap binary for a same-host Group A control")
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    cpus = affinity(args.cpus)
    arch, device, env = device_environment(args.arch)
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
    tag = "v4_" + arch.replace("_", "")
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
                 f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DHYKEM_CERT_DIR={certs}",
                 f"-DPython3_EXECUTABLE={sys.executable}"]
    if not (build / "CMakeCache.txt").is_file() and shutil.which("ninja"):
        configure.extend(["-G", "Ninja"])
    if args.cupqc_root:
        configure.append(f"-DCUPQC_ROOT={args.cupqc_root.resolve()}")
    run(*configure, log=out / f"{tag}_configure.log", env=env)
    run("cmake", "--build", build, "--parallel", args.jobs, log=out / f"{tag}_build.log", env=env)
    snapshot = [sys.executable, ROOT / "scripts" / "collect_env_snapshot.py",
                "--build-dir", build, "--output", out / f"{tag}_env.json"]
    if openssl.is_file():
        snapshot.extend(["--openssl", openssl])
    pinned = ("taskset", "-c", cpus)
    run(*pinned, *snapshot, env=env)
    gates = out / f"{tag}_ctest.log"
    run(*pinned, "ctest", "--test-dir", build, "--output-on-failure", "-V", log=gates, env=env)
    resource_log = out / f"{tag}_cuda_resources.log"
    raw = output("cuobjdump", "--gpu-architecture", arch, "--dump-resource-usage", build / "libhykem_gpu.a", env=env)
    resource_log.write_text(subprocess.run(["c++filt"], input=raw + "\n", text=True,
                                           stdout=subprocess.PIPE, check=True).stdout)
    resource_log.write_text(resource_log.read_text().replace(str(build) + "/", ""))

    overlap, arrivals, tls, models, profiles = {}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory(prefix=f"hykem-{tag}-", dir=out) as work:
        scratch = Path(work)
        closed_config = effective_config("bench_v1.conf", cpus, scratch)
        open_config = effective_config("bench_open_loop.conf", cpus, scratch)
        if closed_config.parent == scratch:
            shutil.copyfile(closed_config, out / f"{tag}_bench_v1.conf")
        if open_config.parent == scratch:
            shutil.copyfile(open_config, out / f"{tag}_bench_open_loop.conf")
        for key, group in GROUPS.items():
            overlap[key] = scratch / f"{tag}_group_{key}_overlap.csv"
            models[key] = costs / f"cost_model_{arch.replace('_', '')}_group_{key}.yaml"
            run(*pinned, build / "bench_hybrid_overlap", "--group", group, "--backend", "cuda_v2",
                "--config", closed_config, "--output", overlap[key], env=env)
            run(sys.executable, ROOT / "scripts" / "calibrate_v3_costs.py",
                "--arch", arch, "--group", group, "--input", overlap[key], "--output", models[key], env=env)
        closed = merge(overlap.values(), out / f"{tag}_groups_overlap.csv", 196)
        controls = []
        if args.v3_control_bench:
            control = out / f"{tag}_group_a_v3_control.csv"
            run(*pinned, args.v3_control_bench.resolve(), "--backend", "cuda_v2",
                "--config", closed_config, "--output", control, env=env)
            controls = read_rows(control)

        for key, group in GROUPS.items():
            arrivals[key] = scratch / f"open_{key}.csv"
            strategy = ["--reuse-model", models["a"]] if key != "a" else []
            group_config = migration_config(overlap[key], open_config, out / f"{tag}_group_{key}_open.conf") if strategy else open_config
            run(*pinned, build / "bench_open_loop", "--group", group, "--config", group_config,
                "--model", models[key], *strategy, "--output", arrivals[key], env=env)
        open_loop = merge(arrivals.values(), out / f"{tag}_groups_open_loop.csv", 648)

        for key, group in GROUPS.items():
            tls[key] = scratch / f"tls_{key}.csv"
            run(*pinned, build / "bench_tls_handshake", "--group", group, "--model", models[key],
                "--certs", certs, "--cpus", cpus, "--output", tls[key], env=env)
        handshakes = merge(tls.values(), out / f"{tag}_tls_handshake.csv", 10)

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


    report = out / f"{tag}_report.md"
    write_report(report, arch, cpus, device, closed, open_loop, handshakes, resource_log, models, profiles, controls, certs)
    print(report)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"HyKEM suite: {error}") from error
