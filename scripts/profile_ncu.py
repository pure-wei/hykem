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
            "| Kernel | " + " | ".join(METRICS) + " | Leading stalls (cycles per issued instruction) |",
            "|---|" + "---:|" * len(METRICS) + "---|"]
    for (_, kernel), metrics in data.items():
        timings = [metrics.get(name) or "N/A" for name in METRICS.values()]
        stalls = []
        for reason in STALL_REASONS:
            value = numeric(metrics.get(f"{STALL_PREFIX}{reason}{STALL_SUFFIX}", ""))
            if value is not None and value > 0:
                stalls.append((value, reason))
        top = ", ".join(f"{reason} ({value:g})" for value, reason in sorted(stalls, reverse=True)[:3])
        rows.append(f"| `{kernel.replace('|', chr(92) + '|')}` | " + " | ".join(timings) + f" | {top or 'N/A'} |")
    return "\n".join(rows) + "\n"


def event_table(samples):
    grouped = defaultdict(list)
    for row in samples:
        grouped[int(row["batch"])].append({key: float(value) for key, value in row.items()})
    rows = [
        "### CUDA Graph event intervals",
        "",
        "Each row uses arithmetic means across diagnostic batches. Percentages use "
        "the stage sum plus transfer and cleanup intervals as the denominator.",
        "",
        "| B | Samples | SHA3/SHAKE | Matrix sampling | NTT/multiply/INTT | CBD/decode/encode | "
        "H2D/D2H/cleanup and graph boundary | Total (µs) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for batch, requests in sorted(grouped.items()):
        mean = {key: statistics.mean(row[key] for row in requests) for key in requests[0]}
        phases = [sum(mean[key] for key in stage) for stage in STAGES.values()]
        total = sum(mean[key] for key in ("h2d_us", "kernel_us", "d2h_us", "cleanse_us"))
        phases.append(total - sum(phases))
        formatted = " | ".join(f"{part:.2f} µs ({part / total:.1%})" for part in phases)
        rows.append(f"| {batch} | {len(requests)} | {formatted} | {total:.2f} |")
    rows += [
        "",
        "Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. "
        "Stage intervals include each kernel's memory accesses and timing markers. "
        "The last category includes wall-clock slot cleansing and the graph event boundary. "
        "CUDA Events do not expose hardware counters or isolate launch and memory stalls.",
    ]
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True, action="append", type=int, choices=(1, 4, 8, 16, 32, 64, 128))
    parser.add_argument("--bench", type=Path, default=ROOT / "build" / "bench_hybrid_overlap")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "bench_v1.conf")
    parser.add_argument("--backend", choices=("cuda_baseline", "cupqc_async"), default="cuda_baseline")
    parser.add_argument("--output", type=Path, required=True, help="Markdown summary path")
    args = parser.parse_args()
    cpus = read_affinity(args.config)
    bench = [str(args.bench.resolve()), "--config", str(args.config.resolve()), "--backend", args.backend]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".log")
    event_path = args.output.with_name(args.output.stem + "_events.csv")
    reasons = []
    sections = []
    event_rows = []
    failed = False
    with log_path.open("w") as log:
        ncu = shutil.which("ncu")
        for batch in dict.fromkeys(args.batch):
            if ncu:
                metric_names = [*METRICS.values(), *(f"{STALL_PREFIX}{reason}{STALL_SUFFIX}" for reason in STALL_REASONS)]
                result = capture(
                    [ncu, "--profile-from-start", "off", "--kernel-name", "regex:mlkem_|encapsulate_kernel",
                     "--page", "details", "--csv", "--metrics", ",".join(metric_names),
                     "taskset", "-c", cpus, *bench, "--batch", str(batch), "--profile"], log,
                )
                data = parse_ncu(result.stdout)
                if result.returncode == 0 and data:
                    sections.append(ncu_table(batch, data))
                    continue
                error_line = next((line for line in result.stdout.splitlines() if "ERROR" in line), "")
                reasons.append(f"B={batch}: {error_line or 'Nsight Compute returned no kernel metrics'}.")
                permission_failure = any(marker in result.stdout for marker in COUNTER_FAILURES)
                failed |= not permission_failure
            else:
                reasons.append(f"B={batch}: `ncu` was not found on PATH.")
            if args.backend == "cuda_baseline":
                result = capture(["taskset", "-c", cpus, *bench, "--batch", str(batch), "--diagnose"], log)
                if result.returncode == 0:
                    event_rows.extend(csv.DictReader(result.stdout.splitlines()))
                else:
                    reasons.append(f"B={batch}: CUDA Event diagnostic failed with exit {result.returncode}.")
                    failed = True
            else:
                reasons.append(f"B={batch}: per-stage Event attribution is available for cuda_baseline.")
                failed = True

    if event_rows:
        with event_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(event_rows[0]))
            writer.writeheader()
            writer.writerows(event_rows)

    summary = [
        "# Group A GPU profile", "",
        f"Backend `{args.backend}`, CPU set `{cpus}`. [Profiler log]({log_path.name})", "",
    ]
    if reasons:
        summary.extend(["## Counter availability", "", *(f"- {reason}" for reason in reasons), ""])
    summary.extend(sections)
    if event_rows:
        summary.extend([f"[CUDA Event samples]({event_path.name})", "", event_table(event_rows)])
    args.output.write_text("\n".join(summary) + "\n")
    print(args.output)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
