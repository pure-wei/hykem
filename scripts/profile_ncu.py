#!/usr/bin/env python3
"""Collect Nsight Compute counters or CUDA Graph event diagnostics for Group A."""

import argparse
import csv
import shlex
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = {
    "SM throughput (%)": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "DRAM throughput (%)": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "L2 hit rate (%)": "lts__t_sector_hit_rate.pct",
    "Registers/thread": "launch__registers_per_thread",
    "Achieved occupancy (%)": "sm__warps_active.avg.pct_of_peak_sustained_active",
}
LOAD_SECTORS = "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"
LOAD_REQUESTS = "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"
STALL_PREFIX = "smsp__average_warps_issue_stalled_"
STALL_SUFFIX = "_per_issue_active.ratio"
STALL_REASONS = (
    "barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss",
    "lg_throttle", "long_scoreboard", "math_pipe_throttle", "membar",
    "mio_throttle", "misc", "no_instruction", "not_selected",
    "short_scoreboard", "sleeping", "tex_throttle", "wait",
)
COUNTER_FAILURES = ("ERR_NVGPUCTRPERM", "ERR_NVGPUCTR", "Profiling is not supported")
STAGES = {
    "SHA3/SHAKE": ("hash_us", "matrix_xof_us", "noise_xof_us"),
    "Matrix sampling": ("matrix_sample_us",),
    "NTT / multiplication / INTT": ("ntt_us", "multiply_us", "intt_us"),
    "CBD / decode / encode": ("noise_sample_decode_us", "encode_us"),
}


FUSED_STAGES = {
    "Hash": ("hash_us",),
    "MatrixGen": ("matrix_gen_us",),
    "Noise": ("noise_us",),
    "NTT-Fused": ("ntt_fused_us",),
}
SAMPLING_STAGES = {
    **{name: keys for name, keys in FUSED_STAGES.items() if name != "NTT-Fused"},
    "NTT / multiplication / INTT / encode": ("ntt_us", "multiply_us", "intt_us", "encode_us"),
}


def read_affinity(path):
    for line in path.read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if fields and fields[0] == "cpu_affinity":
            return fields[1]
    raise ValueError("bench config has no cpu_affinity")


def capture(command, log):
    log.write(f"$ {shlex.join(map(str, command))}\n")
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log.write(result.stdout)
    log.write(f"\n[exit {result.returncode}]\n\n")
    log.flush()
    return result


def numeric(text):
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def parse_ncu(output):
    lines = output.splitlines()
    try:
        start = next(i for i, line in enumerate(lines)
                     if '"Metric Name"' in line and '"Kernel Name"' in line)
    except StopIteration:
        return {}
    data = defaultdict(dict)
    for row in csv.DictReader(lines[start:]):
        if row.get("ID") and row.get("Kernel Name") and row.get("Metric Value") is not None:
            data[(row["ID"], row["Kernel Name"])][row["Metric Name"]] = row["Metric Value"]
    return data


def ncu_table(batch, data):
    rows = [f"### B={batch}", "",
            "| Kernel | " + " | ".join(METRICS) + " | Global load sectors/request | Leading stalls (cycles per issued instruction) |",
            "|---|" + "---:|" * (len(METRICS) + 1) + "---|"]
    for (_, kernel), metrics in data.items():
        timings = [metrics.get(name) or "N/A" for name in METRICS.values()]
        sectors = numeric(metrics.get(LOAD_SECTORS, ""))
        requests = numeric(metrics.get(LOAD_REQUESTS, ""))
        coalescing = f"{sectors / requests:.2f}" if sectors is not None and requests else "N/A"
        stalls = []
        for reason in STALL_REASONS:
            value = numeric(metrics.get(f"{STALL_PREFIX}{reason}{STALL_SUFFIX}", ""))
            if value is not None and value > 0:
                stalls.append((value, reason))
        top = ", ".join(f"{reason} ({value:g})" for value, reason in sorted(stalls, reverse=True)[:3])
        rows.append(f"| `{kernel.replace('|', chr(92) + '|')}` | " + " | ".join(timings) + f" | {coalescing} | {top or 'N/A'} |")
    return "\n".join(rows) + "\n"


def event_table(samples):
    grouped = defaultdict(list)
    for row in samples:
        grouped[int(row["batch"])].append({key: float(value) for key, value in row.items()})
    schema = samples[0]
    stages = FUSED_STAGES if "ntt_fused_us" in schema else SAMPLING_STAGES if "matrix_gen_us" in schema else STAGES
    rows = [
        "### CUDA Graph event intervals",
        "",
        "Each row uses arithmetic means across diagnostic batches. Percentages use "
        "the stage sum plus transfer and cleanup intervals as the denominator.",
        "",
        "| B | Samples | " + " | ".join(stages) + " | Transfer / device cleanup / event boundary | Total (µs) |",
        "|---:|---:|" + "---:|" * (len(stages) + 2),
    ]
    for batch, requests in sorted(grouped.items()):
        mean = {key: statistics.mean(row[key] for row in requests) for key in requests[0]}
        phases = [sum(mean[key] for key in stage) for stage in stages.values()]
        device_cleanup = mean.get("device_clean_us", 0)
        cleanup = device_cleanup if device_cleanup else mean["cleanse_us"]
        total = sum(mean[key] for key in ("h2d_us", "kernel_us", "d2h_us")) + cleanup
        phases.append(total - sum(phases))
        formatted = " | ".join(f"{part:.2f} µs ({part / total:.1%})" for part in phases)
        rows.append(f"| {batch} | {len(requests)} | {formatted} | {total:.2f} |")
    rows += [
        "",
        "Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. "
        "Stage intervals include each kernel's memory accesses and timing markers. "
        "The last category includes transfer, slot cleansing and the graph event boundary. "
        "CUDA Events do not expose hardware counters or isolate launch and memory stalls.",
    ]
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, action="append", type=int, choices=(1, 4, 8, 16, 32, 64, 128))
    parser.add_argument("--bench", type=Path, default=ROOT / "build" / "bench_hybrid_overlap")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "bench_v1.conf")
    parser.add_argument("--backend", choices=("cuda_baseline", "cupqc_async", "cuda_v2", "cuda_v2_transport",
                                              "cuda_v2_validate", "cuda_v2_hash", "cuda_v2_sampling",
                                              "cuda_v2_ntt", "cuda_v2_soa", "cuda_v2_aosoa"),
                        default="cuda_baseline")
    parser.add_argument("--output", type=Path, required=True, help="Markdown summary path")
    parser.add_argument("--group", choices=("X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024"))
    parser.add_argument("--no-ncu", action="store_true", help="collect only CUDA Event timings")
    parser.add_argument("--events", action="store_true", help="also collect CUDA Event samples when counters work")
    args = parser.parse_args()
    cpus = read_affinity(args.config)
    bench = [str(args.bench.resolve()), "--config", str(args.config.resolve()), "--backend", args.backend]
    if args.group:
        bench.extend(["--group", args.group])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".log")
    event_path = args.output.with_name(args.output.stem + "_events.csv")
    reasons = []
    sections = []
    event_rows = []
    failed = False
    with log_path.open("w") as log:
        ncu = None if args.no_ncu else shutil.which("ncu")
        for batch in dict.fromkeys(args.batch):
            if ncu:
                metric_names = [*METRICS.values(), LOAD_SECTORS, LOAD_REQUESTS, *(f"{STALL_PREFIX}{reason}{STALL_SUFFIX}" for reason in STALL_REASONS)]
                result = capture(
                    [ncu, "--profile-from-start", "off", "--kernel-name", "regex:mlkem_|encapsulate_kernel",
                     "--page", "details", "--csv", "--metrics", ",".join(metric_names),
                     "taskset", "-c", cpus, *bench, "--batch", str(batch), "--profile"], log,
                )
                data = parse_ncu(result.stdout)
                if result.returncode == 0 and data:
                    sections.append(ncu_table(batch, data))
                    if not args.events:
                        continue
                else:
                    error_line = next((line for line in result.stdout.splitlines() if "ERROR" in line), "")
                    reasons.append(f"B={batch}: {error_line or 'Nsight Compute returned no kernel metrics'}.")
                    permission_failure = any(marker in result.stdout for marker in COUNTER_FAILURES)
                    failed |= not permission_failure
            else:
                reasons.append(f"B={batch}: Nsight Compute disabled by --no-ncu." if args.no_ncu
                               else f"B={batch}: `ncu` was not found on PATH.")
            if args.backend != "cupqc_async":
                result = capture(["taskset", "-c", cpus, *bench, "--batch", str(batch), "--diagnose"], log)
                if result.returncode == 0:
                    event_rows.extend(csv.DictReader(result.stdout.splitlines()))
                else:
                    reasons.append(f"B={batch}: CUDA Event diagnostic failed with exit {result.returncode}.")
                    failed = True
            else:
                reasons.append(f"B={batch}: per-stage Event attribution is available for native CUDA backends.")
                failed = True

    if event_rows:
        with event_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(event_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(event_rows)

    summary = [
        f"# {args.group or 'Group A'} GPU profile", "",
        f"Backend `{args.backend}`, CPU set `{cpus}`. [Profiler log]({log_path.name})", "",
    ]
    if reasons:
        summary.extend(["## Counter availability", "", *(f"- {reason}" for reason in reasons), ""])
    summary.extend(sections)
    if event_rows:
        summary.extend([f"[CUDA Event samples]({event_path.name})", "", event_table(event_rows)])
    args.output.write_text("\n".join(summary).rstrip() + "\n")
    print(args.output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
