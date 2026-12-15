#!/usr/bin/env python3
"""Check V11 paired traces and summarize every round, including SLA failures."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROUNDS = 7
BOOT = np.random.default_rng(203).integers(0, ROUNDS, (20_000, ROUNDS))
HOL = ['cpu_avx2_mt', 'cpu_early', 'reverse_split_sla', 'reverse_slack',
       'adaptive_hybrid', 'adaptive_slack']
LOADS = [('Load-Shift', 72000), ('Steady', 88000), ('Burst', 72000)]
OPEN_FIELDS = ['goodput', 'on_time_pct', 'shed_pct', 'p50_us', 'p99_us', 'gpu_pct',
               'cpu_us_per_success', 'cpu_core_us_per_request', 'expired_queued',
               'expired_running', 'rejected_overload', 'shed_early', 'late_backlog_growth']


def check(condition, context):
    if not condition:
        raise ValueError(context)


def read(path):
    with path.open(newline='') as src:
        rows = list(csv.DictReader(src))
    check(rows and all(None not in r and None not in r.values() for r in rows), path)
    return rows


def write(path, rows):
    with path.open('w', newline='') as dst:
        w = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def interval(data):
    """Percentile bootstrap of paired ratios/differences, resampling rounds."""
    x = np.asarray(data, dtype=float)
    check(x.shape == (ROUNDS,) and np.isfinite(x).all(), x)
    lo, hi = np.quantile(np.median(x[BOOT], axis=1), [.025, .975])
    return dict(estimate=round(float(np.median(x)), 6), low=round(float(lo), 6), high=round(float(hi), 6))


def compare(group, meta, ref, trial, fields):
    for field, method in fields.items():
        a, b = (np.asarray([float(x[field]) for x in group[m]]) for m in [ref, trial])
        if method == 'ratio':
            value = b/a
        elif method == 'saved_pct':
            value = 100*(1-b/a)
        elif method == 'delta_pp':
            value = b-a
        else:
            raise ValueError(method)
        yield dict(**meta, reference=ref, candidate=trial, metric=field, statistic=method, **interval(value))


def validate_open(x, affinity, duration):
    n, ok, expired, shed, rejected, gpu, sent = (
        int(x['arrivals']), int(x['successes']), int(x['expired_queued'])+int(x['expired_running']),
        int(x['shed_early']), int(x['rejected_overload']),
        int(x['forward_requests'])+int(x['reverse_requests']), int(x['cpu_requests']))
    check(x['cpu_affinity']==affinity and x['group']=='X25519MLKEM768' and
          int(x['arrival_window_us'])==duration and int(x['sla_us'])==5000 and
          int(x['failed'])==0 and int(x['peak_gpu_in_flight'])<=2 and
          ok+expired+shed+rejected==n and ok>0 and
          sent+gpu==ok+int(x['expired_running']), x)
    expected = dict(gpu_offload_ratio=gpu/n, on_time_ratio=ok/n, shed_ratio=shed/n,
                    timeout_ratio=expired/n, overload_ratio=rejected/n,
                    goodput=ok*1e6/float(x['total_wall_us']),
                    cpu_us_per_success=float(x['cpu_core_us_per_request'])*n/ok)
    for k, v in expected.items():
        check(np.isclose(float(x[k]), v, rtol=2e-5, atol=1e-8), (k, v, x))
    check(0 <= float(x['p50_us']) <= float(x['p95_us']) <= float(x['p99_us']), x)
    passed = (ok/n >= .99 and expired/n <= .01 and float(x['late_backlog_growth']) <= 12
              and float(x['p99_us']) <= 5000)
    check(passed == bool(int(x['sustainable'])), x)
    x.update(on_time_pct=100*ok/n, shed_pct=100*shed/n, gpu_pct=100*gpu/n)
    if x['scenario']=='Load-Shift':
        for field, total in [('arrivals',n), ('success',ok), ('timeout',expired), ('shed',shed),
                             ('dispatched',sent+gpu), ('gpu',gpu)]:
            check(sum(int(x[f'{part}_{field}']) for part in ['low1','high','low2'])==total, (field,x))
        h = int(x['high_arrivals'])
        x.update(high_on_time_pct=100*int(x['high_success'])/h, high_gpu_pct=100*int(x['high_gpu'])/h,
                 high_shed_pct=100*int(x['high_shed'])/h,
                 high_tight_pct=100*int(x['high_inside_reserve'])/int(x['high_dispatched']))


def group_rows(rows, modes, order_key='policy'):
    by = defaultdict(list)
    for x in rows:
        by[x[order_key]].append(x)
    check(set(by)==set(modes), list(by))
    for m, series in by.items():
        check([int(x['round']) for x in series]==list(range(1,ROUNDS+1)),m)
    for i in range(ROUNDS):
        for k in ('arrivals','connections','target_rate','concurrency','scenario','high_arrivals'):
            check(len({by[m][i].get(k) for m in modes})==1, (k,i))
    return by


def median_row(rows, fields):
    return {k:round(float(np.median([float(x[k]) for x in rows])),6) for k in fields}


def open_levels(group, meta):
    for policy, rows in group.items():
        failures = [x['round'] for x in rows if not int(x['sustainable'])]
        yield dict(**meta, policy=policy, passed=ROUNDS-len(failures), failed_rounds=' '.join(failures),
                   **median_row(rows,OPEN_FIELDS))


def hol(d):
    levels, pairs, peak = [], [], []
    for sc, rate in LOADS:
        path = d/f'hol_{sc}_{rate}.csv'
        rows = read(path)
        for i, x in enumerate(rows):
            validate_open(x, '0,2,4,6', 10_000_000)
            mode = x['policy']
            check(x['scenario']==sc and int(x['target_rate'])==rate and
                  mode==HOL[(i//len(HOL)+i%len(HOL))%len(HOL)] and
                  bool(int(x['early_shed']))==(mode in HOL[1::2]) and
                  bool(int(x['slack_routing']))==(mode in HOL[3::2]) and
                  float(x['shed_cpu_factor'])==6 and (int(x['early_shed']) or not int(x['shed_early'])), x)
        group = group_rows(rows,HOL)
        meta = dict(source=path.name, scenario=sc, rate=rate)
        levels.extend(open_levels(group,meta))
        if sc=='Load-Shift':
            for m, series in group.items():
                peak.append(dict(policy=m, **median_row(series,['high_arrivals','high_dispatched','high_success',
                    'high_gpu','high_shed','high_timeout','high_on_time_pct','high_gpu_pct','high_shed_pct','high_tight_pct'])))
        for ref, trial in zip(HOL[::2],HOL[1::2]):
            pairs.extend(compare(group,meta,ref,trial,dict(goodput='ratio', on_time_pct='delta_pp',
                p50_us='ratio',p99_us='ratio',gpu_pct='delta_pp',cpu_us_per_success='saved_pct')))
    write(d/'hol_summary.csv',levels)
    write(d/'hol_paired.csv',pairs)
    write(d/'hol_peak.csv',peak)
    print(f'HoL verified {len(levels)*ROUNDS} rows, {len(pairs)} paired estimates')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('results/v11_sm89'))
    args=parser.parse_args()
    hol(args.directory)
