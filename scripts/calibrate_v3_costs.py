#!/usr/bin/env python3
"""Build a cost table for one architecture and group from seven closed rounds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


GROUP_A = "X25519MLKEM768"
GROUPS = (GROUP_A, "SecP256r1MLKEM768", "SecP384r1MLKEM1024")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("sm_89", "sm_120"))
    parser.add_argument("--group", choices=GROUPS, help="select a group from the closed results")
    parser.add_argument("--backend", choices=("cuda_v2", "cupqc_async", "reverse_split"), default="cuda_v2",
                        help="select GPU Graph rounds while retaining the shared CPU rounds")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reverse = args.backend == "reverse_split"
    gpu_path = "reverse_split_graph" if reverse else "gpu_overlap_graph"
    paths = defaultdict(list)
    groups = set()
    with args.input.open() as file:
        for row in csv.DictReader(file):
            group = row.get("group", GROUP_A)
            if args.group is not None and group != args.group:
                continue
            groups.add(group)
            if not reverse and row["path"] == gpu_path and row["implementation"] != args.backend:
                continue
            paths[int(row["batch"]), row["path"]].append(row)
    if not groups:
        raise ValueError("no closed rounds for calibration" if args.group is None
                         else f"no closed rounds for {args.group}")
    if len(groups) != 1:
        raise ValueError("input contains multiple groups, select one with --group")
    group = groups.pop()
    if group not in GROUPS:
        raise ValueError(f"unknown group in closed results: {group}")

    lines = ["# Calibrated from " + args.input.name + ". All costs are in microseconds."]
    if args.group is not None or group != GROUP_A:
        lines.append(f"# Group: {group}")
    if args.backend != "cuda_v2":
        lines.append(f"# Backend: {args.backend}")
    if reverse:
        if group != GROUP_A:
            raise ValueError("reverse split supports Group A")
        lines.append("# Tx stores measured overlapped CPU ML-KEM wall time for reverse split.")
    lines.extend([
        "# B: [Tpre, Tx, Tg, Tcpu_kem, Tk, CPU p95, GPU p95]",
        f"arch: {args.arch}",
        "batches:",
    ])
    for b in (1, 4, 8, 16, 32, 64, 128):
        cpu, gpu = paths[b, "cpu_avx2_mt"], paths[b, gpu_path]
        if any(len(rows) != 7 or {row["round"] for row in rows} != set("1234567")
               for rows in (cpu, gpu)):
            raise ValueError(f"incomplete seven-round calibration at B={b}")

        def stage(rows, name):
            return median(float(row[name]) for row in rows)

        fields = [
            stage(gpu, "t_pre_us"), stage(gpu, "cpu_kem_wall_us" if reverse else "t_x_us"), stage(gpu, "t_g_us"),
            stage(cpu, "t_cpu_kem_us"), stage(gpu, "t_k_us"),
            stage(cpu, "p95_us"), stage(gpu, "p95_us"),
        ]
        lines.append(f"  {b}: [" + ", ".join(f"{field:.3f}" for field in fields) + "]")
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
