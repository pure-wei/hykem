#!/usr/bin/env python3
"""Run interleaved, pinned phase-1 CPU and TLS benchmarks."""

import argparse
from collections import defaultdict
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from analyze_stats import STAGES, analyze


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_CPUS = Path("/sys/devices/system/cpu")
# Keep only native BMI1, AVX2, BMI2, and ADX in LV1, while preserving LV0.
# The effective values from the library that each benchmark loads are recorded.
CAP_MASKS = {"openssl_generic": "0:0:0:0:0", "openssl_avx2": ":~0xfffffffffff7fed7:0:0:0"}
AVX2_PROFILE = "openssl_avx2"
LIBOQS_PROFILE = "liboqs_native"
TARGETS = {
    "bench_primitives": ("mlkem_client_keygen", "mlkem_server_encaps", "mlkem_client_decaps", "mlkem_complete_exchange",
                         "ecdhe_ephemeral_keygen", "ecdhe_shared_secret"),
    "bench_hybrid_cpu": ("hybrid_server_complete",),
    "bench_tls_bio": ("tls13_memory_bio_verified",),
}
CONFIG_FIELDS = ("group", "backend", "threads", "batch", "round", "order_in_pair", "cpu_ids")
STAGE_MEANS = tuple(f"{stage}_mean_ns" for stage in STAGES)
STAGE_SAMPLES = tuple(f"{stage}_ns" for stage in STAGES)
RUN_FIELDS = CONFIG_FIELDS + ("timing_scope", "include_rng", "requests", "wall_ns", "cpu_ns", "cpu_ns_per_request",
                             "throughput_rps", "goodput_rps", "p50_ns", "p95_ns", "p99_ns", "p99_limit_ns",
                             "request_timeout_ns", "request_timeouts", "within_limits", "openssl_cpu_settings") + STAGE_MEANS
SAMPLE_FIELDS = CONFIG_FIELDS + ("timing_scope", "include_rng", "sample", "latency_ns", "request_timed_out") + STAGE_SAMPLES


def profile_order(round_id):
    order = tuple(CAP_MASKS)
    return order if round_id % 2 else order[::-1]


def parse_cpu_list(text):
    cpus = set()
    for item in text.split(","):
        first, _, last = item.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def physical_cpus(available, topology_root=SYSTEM_CPUS):
    seen = set()
    representatives = []
    for cpu in sorted(available):
        if cpu in seen:
            continue
        topology = topology_root / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        siblings = parse_cpu_list(topology.read_text().strip())
        if cpu not in siblings:
            raise ValueError(f"Inconsistent sibling topology in {topology}")
        seen.update(siblings)
        representatives.append(cpu)
    return representatives


def host_has_avx2():
    flags = [line.split(":", 1)[1].split() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("flags")]
    return bool(flags) and all("avx2" in cpu for cpu in flags)


def load_yaml(path):
    import yaml

    with path.open() as handle:
        return yaml.safe_load(handle)


def certificate_hashes(directory):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("ca.pem", "server.pem")}


def expected_scopes(target, profile):
    scopes = TARGETS[target]
    return scopes[:4] if profile == LIBOQS_PROFILE and target == "bench_primitives" else scopes


def validate_capabilities(profile, settings):
    if profile == LIBOQS_PROFILE:
        return
    match = re.search(r"OPENSSL_ia32cap=((?:0x[0-9a-f]+:){4}0x[0-9a-f]+)", settings, re.I)
    if not match:
        raise ValueError(f"Could not verify OpenSSL CPU settings for {profile}: {settings}")
    lv0, lv1, *higher = (int(vector, 16) for vector in match[1].split(":"))
    # LV0 bit 10 is OpenSSL's internal initialization flag.
    valid = not (lv0 & ~0x400 or lv1 or any(higher)) if profile == "openssl_generic" else (
        bool(lv1 & 0x20) and not (lv1 & ~0x80128 or any(higher)))
    if not valid:
        raise ValueError(f"Unexpected OpenSSL CPU settings for {profile}: {settings}")


def parse_samples(output, target, metadata, expected_count):
    profile = metadata["backend"]
    expected_parameters = {field: str(metadata[field]) for field in ("group", "threads", "batch")}
    expected_parameters["backend"] = "liboqs" if profile == LIBOQS_PROFILE else "openssl"
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(output)):
        if any(row[field] != value for field, value in expected_parameters.items()):
            raise ValueError(f"Unexpected workload parameters from {target}")
        groups[row["timing_scope"]].append(row)
    if set(groups) != set(expected_scopes(target, profile)):
        raise ValueError(f"Unexpected timing scopes from {target}: {sorted(groups)}")
    for rows in groups.values():
        first = rows[0]
        fields = ("include_rng", "wall_ns", "cpu_ns", "openssl_cpu_settings")
        if len(rows) != expected_count or any(row[field] != first[field] for row in rows for field in fields):
            raise ValueError(f"Inconsistent timed-run data for {first['timing_scope']}")
        validate_capabilities(profile, first["openssl_cpu_settings"])
    return groups


def write_scope(run_writer, sample_writer, metadata, rows, limits):
    import numpy as np

    p99_limit, request_timeout = limits
    first = rows[0]
    latency = [int(row["latency_ns"]) for row in rows]
    count = len(rows)
    wall_ns = int(first["wall_ns"])
    cpu_ns = int(first["cpu_ns"])
    if wall_ns <= 0 or cpu_ns <= 0 or min(latency) <= 0:
        raise ValueError(f"Non-positive timing data for {first['timing_scope']}")
    p50, p95, p99 = (float(value) for value in np.percentile(latency, [50, 95, 99]))
    timeouts = [int(value > request_timeout) for value in latency]
    timeout_count = sum(timeouts)
    scope = dict(metadata, timing_scope=first["timing_scope"], include_rng=int(first["include_rng"]))
    run_writer.writerow(dict(scope, requests=count, wall_ns=wall_ns, cpu_ns=cpu_ns,
                             cpu_ns_per_request=cpu_ns / count, throughput_rps=count * 1e9 / wall_ns,
                             goodput_rps=(count - timeout_count) * 1e9 / wall_ns, p50_ns=p50, p95_ns=p95,
                             p99_ns=p99, p99_limit_ns=p99_limit, request_timeout_ns=request_timeout,
                             request_timeouts=timeout_count, within_limits=int(p99 <= p99_limit and timeout_count == 0),
                             openssl_cpu_settings=first["openssl_cpu_settings"],
                             **{f"{stage}_mean_ns": np.mean([int(row[f"{stage}_ns"]) for row in rows]) for stage in STAGES}))
    for sample, (row, duration, timed_out) in enumerate(zip(rows, latency, timeouts), start=1):
        sample_writer.writerow(dict(scope, sample=sample, latency_ns=duration, request_timed_out=timed_out,
                                    **{field: row[field] for field in STAGE_SAMPLES}))


def bench_command(args, target, metadata, profile_cfg):
    backend = "liboqs" if metadata["backend"] == LIBOQS_PROFILE else "openssl"
    return ["taskset", "--cpu-list", metadata["cpu_ids"], str(args.build_dir / target),
            "--group", metadata["group"], "--backend", backend, "--threads", str(metadata["threads"]),
            "--batch", str(metadata["batch"]), "--requests", str(profile_cfg["requests"]),
            "--warmup-batches", str(profile_cfg["warmup_batches"]), "--cert-dir", str(args.cert_dir)]


def run_experiment(args, config, groups, cpus, avx2, staging):
    profile_cfg = config["quick" if args.quick else "full"]
    limits = int(config["p99_limit_ms"] * 1e6), int(config["request_timeout_ms"] * 1e6)
    if config["rounds"] < 7 or limits[0] <= 0 or limits[1] < limits[0] or config["process_timeout_s"] <= 0:
        raise ValueError("Expected at least seven rounds and positive limits with p99 limit <= request timeout")
    if config["cipher_suite"] != "TLS_AES_256_GCM_SHA384":
        raise ValueError("The TLS benchmark uses TLS_AES_256_GCM_SHA384 for every run")
    if (any(count <= 0 for count in profile_cfg["threads"]) or not profile_cfg["batches"]
            or any(batch <= 0 for batch in profile_cfg["batches"]) or profile_cfg["requests"] <= 0
            or profile_cfg["warmup_batches"] < 0):
        raise ValueError("Expected positive thread, batch and request counts and a nonnegative warmup count")
    if any(len(values) != len(set(values)) for values in (groups, profile_cfg["threads"], profile_cfg["batches"])):
        raise ValueError("Expected unique groups, thread counts, and batch sizes")
    thread_counts = [count for count in profile_cfg["threads"] if 0 < count <= len(cpus)]
    skipped = sorted(set(profile_cfg["threads"]) - set(thread_counts))
    if not thread_counts or not groups:
        raise ValueError("Benchmark needs at least one group and one usable physical core budget")
    if skipped:
        print(f"Unavailable physical core budgets: {skipped}", file=sys.stderr)
    if not avx2:
        print("AVX2 unavailable. Running generic and configured liboqs workloads.", file=sys.stderr)
    fingerprints = certificate_hashes(args.cert_dir)
    failures = []
    caps = defaultdict(set)
    with (staging / "runs.csv").open("w", newline="") as raw_runs, gzip.open(
            staging / "latency_samples.csv.gz", "wt", compresslevel=4, newline="") as raw_samples:
        run_writer = csv.DictWriter(raw_runs, fieldnames=RUN_FIELDS)
        sample_writer = csv.DictWriter(raw_samples, fieldnames=SAMPLE_FIELDS)
        run_writer.writeheader()
        sample_writer.writeheader()
        for group in groups:
            for threads in thread_counts:
                for batch in profile_cfg["batches"]:
                    print(f"{group} · {threads} worker(s) · batch {batch}", flush=True)
                    cpu_ids = ",".join(map(str, cpus[:threads]))
                    width = threads * batch
                    expected = ((profile_cfg["requests"] + width - 1) // width) * width
                    for target in TARGETS:
                        for round_id in range(1, config["rounds"] + 1):
                            profiles = [profile for profile in profile_order(round_id) if profile != AVX2_PROFILE or avx2]
                            if config["liboqs_reference"] and target != "bench_tls_bio":
                                profiles.append(LIBOQS_PROFILE)
                            for order, profile in enumerate(profiles, start=1):
                                metadata = dict(group=group, backend=profile, threads=threads, batch=batch,
                                                round=round_id, order_in_pair=order, cpu_ids=cpu_ids)
                                command = bench_command(args, target, metadata, profile_cfg)
                                environment = os.environ.copy()
                                environment.pop("OPENSSL_ia32cap", None)
                                if profile in CAP_MASKS:
                                    environment["OPENSSL_ia32cap"] = CAP_MASKS[profile]
                                try:
                                    completed = subprocess.run(command, check=True, capture_output=True, text=True,
                                                               env=environment, timeout=config["process_timeout_s"])
                                    scopes = parse_samples(completed.stdout, target, metadata, expected)
                                    for rows in scopes.values():
                                        write_scope(run_writer, sample_writer, metadata, rows, limits)
                                        caps[profile].add(rows[0]["openssl_cpu_settings"])
                                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError) as error:
                                    diagnostic = getattr(error, "stderr", "") or ""
                                    if isinstance(diagnostic, bytes):
                                        diagnostic = diagnostic.decode(errors="replace")
                                    failures.append(dict(metadata, target=target, error=str(error), stderr=diagnostic))
    if fingerprints != certificate_hashes(args.cert_dir):
        raise ValueError("The TLS certificate files changed during the benchmark")
    manifest = dict(mode="quick" if args.quick else "full", groups=groups, config=config,
                    physical_cpu_ids=cpus, used_thread_counts=thread_counts, skipped_thread_counts=skipped,
                    openssl_capability_masks=CAP_MASKS, observed_openssl_cpu_settings={profile: sorted(settings)
                                                                                     for profile, settings in caps.items()},
                    avx2_available=avx2, failed_runs=len(failures), profiler=None, build_dir=str(args.build_dir),
                    cert_dir=str(args.cert_dir), certificate_file_sha256=fingerprints)
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return failures


def publish(args, config, groups, cpus):
    # Lock the output directory itself so concurrent runs cannot mix reports.
    directory = os.open(args.output_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(prefix=".phase1-", dir=args.output_dir) as path:
            staging = Path(path)
            failures = run_experiment(args, config, groups, cpus, host_has_avx2(), staging)
            status = staging / "failed_runs.json"
            status.write_text(json.dumps(failures, indent=2) + "\n")
            if failures:
                status.replace(args.output_dir / status.name)
                print(f"{len(failures)} benchmark runs failed. See {args.output_dir / status.name}", file=sys.stderr)
                return 1
            os.environ.setdefault("MPLCONFIGDIR", str(staging / ".matplotlib"))
            analyze(staging / "runs.csv", staging)
            for artifact in staging.iterdir():
                if artifact.is_file():
                    artifact.replace(args.output_dir / artifact.name)
    finally:
        os.close(directory)
    print(f"Phase 1 outputs: {args.output_dir}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bench_phase1.yaml")
    parser.add_argument("--groups-config", type=Path, default=ROOT / "configs/groups.yaml")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--cert-dir", type=Path, default=ROOT / "configs/certs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase1_baseline")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.build_dir = args.build_dir.resolve()
    args.cert_dir = args.cert_dir.resolve()
    args.output_dir = args.output_dir.resolve()

    for target in TARGETS:
        if not os.access(args.build_dir / target, os.X_OK):
            parser.error(f"Benchmark executable missing: {args.build_dir / target}")
    if not args.cert_dir.is_dir():
        parser.error(f"Certificate directory missing: {args.cert_dir}")
    config = load_yaml(args.config)
    groups = [group["name"] for group in load_yaml(args.groups_config)["groups"]]
    cpus = physical_cpus(os.sched_getaffinity(0))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return publish(args, config, groups, cpus)


if __name__ == "__main__":
    sys.exit(main())
