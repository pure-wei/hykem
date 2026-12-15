#!/usr/bin/env bash
# Run from the repository root after CTest. Never overwrite a measured point.
set -euo pipefail
b=${BUILD:-build-v10}
d=${1:-results/v11_sm89_replay}
old=results/v10_sm89
mkdir -p "$d"
for case in Load-Shift_72000 Steady_88000 Burst_72000; do
    prefix=$d/hol_$case
    [[ ! -e $prefix.csv ]] || { echo "$prefix.csv exists" >&2; exit 1; }
    cp "$old/long_$case.conf" "$prefix.conf"
    # 16 slots / 4 workers plus one quantum of 2. A safety margin,
    # not a lower bound on how fast one invocation can possibly finish.
    printf '\nshed_cpu_factor 6\n' >>"$prefix.conf"
    taskset -c 0,2,4,6 "$b/bench_open_loop" --group X25519MLKEM768 --scenario "${case%_*}" \
        --adaptive --hol-pairs --config "$prefix.conf" --warm-us 2000000 \
        --model "$old/cuda_v2.yaml" --reverse-model "$old/reverse_split.yaml" --output "$prefix.csv"
done
