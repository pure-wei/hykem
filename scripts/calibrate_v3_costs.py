#!/usr/bin/env python3
"""Build the architecture cost table from seven paired closed-batch rounds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=("sm_89", "sm_120"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu-path", choices=("gpu_overlap_graph", "gpu_full_graph"),
                        default="gpu_overlap_graph")
    args = parser.parse_args()
    with args.input.open() as file:
        paths = defaultdict(list)
        for row in csv.DictReader(file):
            if row["path"] == args.gpu_path and row["implementation"] != "cuda_v2":
                raise ValueError("calibration requires the default native V2 kernel")
            paths[int(row["batch"]), row["path"]].append(row)

    lines = [
        "# Calibrated from " + args.input.name + ". All costs are in microseconds.",
        "# B: [Tpre, Tx, Tg, Tcpu_kem, Tk, CPU p95, GPU p95]",
        f"arch: {args.arch}",
        "batches:",
    ]
    for b in (1, 4, 8, 16, 32, 64, 128):
        cpu, gpu = paths[b, "cpu_avx2_mt"], paths[b, args.gpu_path]
        if any(len(rows) != 7 or {row["round"] for row in rows} != set("1234567")
               for rows in (cpu, gpu)):
            raise ValueError(f"incomplete seven-round calibration at B={b}")

        def stage(rows, name):
            return median(float(row[name]) for row in rows)

        fields = [
            stage(gpu, "t_pre_us"), stage(gpu, "t_x_us"), stage(gpu, "t_g_us"),
            stage(cpu, "t_cpu_kem_us"), stage(gpu, "t_k_us"),
            stage(cpu, "p95_us"), stage(gpu, "p95_us"),
        ]
        lines.append(f"  {b}: [" + ", ".join(f"{field:.3f}" for field in fields) + "]")
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
