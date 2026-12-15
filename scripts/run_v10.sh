#!/usr/bin/env bash
# Run from the repository root. Keep each measurement isolated and fail closed.
set -euo pipefail
d=${OUT:-results/v10_sm89_replay}
b=${BUILD:-build-v10}
scalar=${SCALAR_BUILD:-../hykem-reverse-split/build-scalar}
full=${FULL_BUILD:-../hykem-full-offload/build-full}
run() { taskset -c 0,2,4,6 "$@"; }
mkdir -p "$d"
if compgen -G "$d/*.csv" >/dev/null; then
 echo "Choose a fresh OUT directory for this run" >&2
 exit 2
fi
[[ -x $scalar/test_diff_backends && -x $full/bench_hybrid_overlap && -x $b/bench_tls_tcp ]] || {
 echo "Build the scalar, full-offload and primary controls first" >&2
 exit 1
}

# stage1
run ctest --test-dir $b --output-on-failure >$d/gates1.log || { tail -30 $d/gates1.log; exit 1; }
run $b/bench_hybrid_overlap --backend cuda_v2 --reverse-split --ifma --output $d/closed.csv
for mode in cuda_v2 reverse_split; do python3 scripts/calibrate_v3_costs.py --arch sm_89 --input $d/closed.csv --backend $mode --output $d/$mode.yaml; done
run $scalar/test_diff_backends >$d/scalar_check.log
run $scalar/bench_hybrid_overlap --cpu-only --output $d/scalar.csv
run ctest --test-dir $full --output-on-failure -R 'gpu_x25519|full|gpu_mlkem' >$d/full_check.log
run $full/bench_hybrid_overlap --backend cuda_v2 --full-offload --x25519 x25519_ladder4_fast --verify >>$d/full_check.log
run $full/bench_hybrid_overlap --backend cuda_v2 --full-offload --x25519 x25519_ladder4_fast --output $d/full.csv
wc -l $d/*.csv

# phase1b
run $b/bench_hybrid_overlap --backend cuda_v2 --reverse-split --ifma --batch 128 --output $d/closed_recheck.csv
for g in X25519MLKEM768 SecP256r1MLKEM768; do
run $b/bench_hybrid_overlap --group $g --backend cupqc_async --graph-only --output $d/cal_$g.csv
python3 scripts/calibrate_v3_costs.py --arch sm_89 --input $d/cal_$g.csv --backend cupqc_async --output $d/cupqc_$g.yaml
done

# phase2
run ctest --test-dir $b --output-on-failure >$d/gates2.log || { tail -20 $d/gates2.log; exit 1; }
for g in X25519MLKEM768 SecP256r1MLKEM768; do
rates="12000 40000"
if [[ "$g" = SecP* ]]; then rates="10450 36500"; fi
sed -e "s/^rates .*/rates $rates/" -e "s/^sla_us .*/sla_us 5000/" -e "s/^rounds .*/rounds 7/" configs/bench_open_loop.conf > $d/ablation_$g.conf
args=(--group $g --model $d/cuda_v2.yaml --cupqc-model $d/cupqc_$g.yaml --ablation)
run $b/bench_open_loop "${args[@]}" --config $d/ablation_$g.conf --output $d/stack_$g.csv
run $b/bench_tls_handshake "${args[@]}" --concurrency 64,128 --rounds 7 --output $d/tls_stack_$g.csv
done
wc -l $d/*stack*csv

# phase3
for pair in Burst:56000 Burst:72000 Load-Shift:72000 Steady:88000; do
 sc=${pair%:*}; rate=${pair#*:}; pref=$d/long_${sc}_$rate
 sed -e "s/^rates .*/rates $rate/" -e 's/^sla_us .*/sla_us 5000/' -e 's/^rounds .*/rounds 7/' -e 's/^duration_us .*/duration_us 10000000/' configs/bench_open_loop.conf > $pref.conf
 run $b/bench_open_loop --group X25519MLKEM768 --scenario $sc --config $pref.conf --warm-us 2000000 --model $d/cuda_v2.yaml --reverse-model $d/reverse_split.yaml --output $pref.csv
 wc -l $pref.csv
done

# phase4
run ctest --test-dir $b --output-on-failure >$d/gates4.log || { tail -40 $d/gates4.log; exit 1; }
tail -3 $d/gates4.log
for r in 0 1 10; do
 run $b/bench_tls_handshake --group X25519MLKEM768 --model $d/cuda_v2.yaml --reverse-model $d/reverse_split.yaml --route-profile --connections 1024 --concurrency 64,128,256,512,1024 --rounds 7 --rtt-ms $r --output $d/tls_rtt_$r.csv
 wc -l $d/tls_rtt_$r.csv
done
python3 scripts/run_v10_tcp.py --binary $b/bench_tls_tcp --directory $d --concurrency 128 512 --rounds 7 --connections 1024
wc -l $d/tcp.csv

# phase5
for sc in Steady Burst Load-Shift; do
 rates="12000 24000 40000 44000 48000 52000 56000 60000 64000 68000 72000 76000"
 if [[ "$sc" = Steady ]]; then rates="12000 40000 56000 64000 68000 72000 76000 80000 84000 88000 92000 96000"; fi
 pref=$d/adaptive_$sc
 sed -e "s/^rates .*/rates $rates/" -e 's/^sla_us .*/sla_us 5000/' -e 's/^rounds .*/rounds 7/' configs/bench_open_loop.conf > $pref.conf
 run $b/bench_open_loop --adaptive --group X25519MLKEM768 --scenario $sc --config $pref.conf --warm-us 120000 --model $d/cuda_v2.yaml --reverse-model $d/reverse_split.yaml --output $pref.csv
 wc -l $pref.csv
done
pref=$d/adaptive_tight
sed -e 's/^rates .*/rates 12000 24000 40000 72000/' -e 's/^sla_us .*/sla_us 1000 2000/' -e 's/^rounds .*/rounds 7/' configs/bench_open_loop.conf > $pref.conf
run $b/bench_open_loop --adaptive --group X25519MLKEM768 --config $pref.conf --warm-us 120000 --model $d/cuda_v2.yaml --reverse-model $d/reverse_split.yaml --output $pref.csv
wc -l $pref.csv

# Single diagnostic trial. Excluded from paired performance estimates.
pref=$d/diagnostic_shift
sed -e 's/^rounds .*/rounds 1/' $d/long_Load-Shift_72000.conf > $pref.conf
run $b/bench_open_loop --adaptive --group X25519MLKEM768 --scenario Load-Shift --config $pref.conf --warm-us 2000000 --model $d/cuda_v2.yaml --reverse-model $d/reverse_split.yaml --output $pref.csv
wc -l $pref.csv
python3 scripts/report_v10.py --directory "$d"

python3 scripts/plot_v10.py --directory "$d"
