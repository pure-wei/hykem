#!/usr/bin/env python3
"""Paired post-idle vs fixed-warmup B=128 reverse Graph diagnostics."""
import argparse
from pathlib import Path
import subprocess
from threading import Thread
import time

import numpy as np

from report_v11 import check, interval, read, write

FIELDS = ['pstate', 'clocks.sm', 'clocks.mem', 'power.draw', 'utilization.gpu']
SMI = ['nvidia-smi', '-i', '0', '--query-gpu=' + ','.join(FIELDS),
       '--format=csv,noheader,nounits']


def sample(pipe, rows):
    for line in pipe:
        vals = [x.strip() for x in line.split(',')]
        if len(vals) == len(FIELDS):
            rows.append(dict(host_us=time.time_ns() // 1000, **dict(zip(FIELDS, vals))))


def collect(directory, build, iterations):
    for filename in ('jitter_samples.csv', 'closed_warm.csv', 'jitter_clocks.csv', 'closed_device.csv'):
        if (directory / filename).exists():
            raise FileExistsError(directory / filename)
    command = [str(build.resolve() / 'bench_hybrid_overlap'), '--reverse-split', '--batch',
               '128', '--backend', 'cuda_v2', '--warmup-iters', str(iterations)]
    clocks = []
    monitor = subprocess.Popen(['stdbuf', '-oL', *SMI, '-lms', '10'], stdout=subprocess.PIPE, text=True)
    reader = Thread(target=sample, args=(monitor.stdout, clocks))
    reader.start()
    try:
        subprocess.run([*command, '--jitter-idle-ms', '2000', '--output',
                        directory / 'jitter_samples.csv'], check=True)
    finally:
        monitor.terminate()
        monitor.wait()
        reader.join()
    check(len(clocks) > 1, 'GPU telemetry unavailable')
    write(directory / 'jitter_clocks.csv', clocks)
    closed(directory, command)


def closed(directory, command):
    # No concurrent monitoring during the normal interleaved workload.
    snapshots = []
    sample(subprocess.check_output(SMI, text=True).splitlines(), snapshots)
    subprocess.run([*command, '--ifma', '--output', directory / 'closed_warm.csv'], check=True)
    sample(subprocess.check_output(SMI, text=True).splitlines(), snapshots)
    write(directory / 'closed_device.csv', snapshots)


def summarize(directory, iterations):
    raw = read(directory / 'jitter_samples.csv')
    clocks = read(directory / 'jitter_clocks.csv')
    stamps = np.array([int(c['host_us']) for c in clocks])
    check([int(x['graph_replay']) for x in raw] == list(range(1, 7*(128+iterations)+1)), 'incomplete trace')
    results = []
    for n in range(1, 8):
        for warm in (0, iterations):
            trial = [x for x in raw if int(x['round']) == n and int(x['warmup_iters']) == warm]
            check([int(x['repetition']) for x in trial] == [0]*warm + list(range(1, 65)), (n, warm))
            check(all(int(x['order']) == 1 + ((n + int(warm > 0) + 1) % 2)
                      and x['idle_ms'] == '2000' and x['cpu_affinity'] == '0,2,4,6'
                      for x in trial), 'order or config')
            measured = trial[warm:]
            first = measured[0]
            begin = int(first['begin_us'])
            near = clocks[np.argmin(abs(stamps-begin))]
            ks = [float(x['kernel_us']) for x in measured]
            row = dict(round=n, warmup=warm, first_replay=first['graph_replay'],
                       after_idle_us=trial[0]['kernel_us'], first_us=ks[0],
                       rest_mean_us=np.mean(ks[1:]), mean_us=np.mean(ks),
                       p50_us=np.median(ks), p99_us=np.percentile(ks, 99), max_us=max(ks),
                       nearest_delta_us=int(near['host_us'])-begin,
                       start_sm_mhz=near['clocks.sm'], start_state=near['pstate'])
            for field in ('submit_us', 'graph_front_us', 'wait_us', 'h2d_us', 'd2h_us', 'wall_us'):
                row[field] = np.mean([float(x[field]) for x in measured])
            for field in ('minor_faults', 'major_faults', 'voluntary_switches', 'involuntary_switches'):
                row[field] = sum(int(x[field]) for x in measured)
            results.append(row)
    write(directory / 'jitter_rounds.csv', results)
    # Clock samples are host receive times, not exact per-Graph timestamps.
    idle = results[::2]
    hz = np.array([float(x['start_sm_mhz']) for x in idle])
    means = [x['mean_us'] for x in idle]
    write(directory / 'jitter_clock_check.csv', [dict(
        idle_trials=len(hz), min_mhz=min(hz), max_mhz=max(hz),
        idle_correlation_inverse_mhz_mean_us=np.corrcoef(1/hz, means)[0, 1] if np.ptp(hz) and min(hz) > 0 else '',
        median_sample_gap_us=np.median(np.diff(stamps)),
        max_first_offset_us=max(abs(x['nearest_delta_us']) for x in results))])
    write(directory / 'jitter_paired.csv', [
        dict(warm_over_idle=k, **interval([b[k]/a[k] for a, b in zip(results[::2], results[1::2])]))
        for k in ('first_us', 'mean_us', 'rest_mean_us', 'p99_us', 'wall_us')])
    closed = read(directory / 'closed_warm.csv')
    check(len(closed) == 35 and all(r['batch'] == '128' and r['batches'] == '64'
          and r['cpu_affinity'] == '0,2,4,6' for r in closed), 'five paths x seven rounds')
    reverse = [r for r in closed if r['path'] == 'reverse_split_graph']
    check([int(r['round']) for r in reverse] == list(range(1, 8)), 'reverse run')
    print('Reverse Event means (us)', [r['kernel_us'] for r in reverse])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, default=Path('build-v10'))
    parser.add_argument('--directory', type=Path, default=Path('results/v11_sm89'))
    parser.add_argument('--warmup-iters', type=int, default=128)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.warmup_iters < 1:
        parser.error('positive number of iterations required')
    if not args.summarize_only:
        args.directory.mkdir(parents=True, exist_ok=True)
        collect(args.directory, args.build, args.warmup_iters)
    summarize(args.directory, args.warmup_iters)
