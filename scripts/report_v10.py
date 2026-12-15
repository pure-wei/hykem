#!/usr/bin/env python3
"""Validate V10 round-level controls, summarize levels and within-run paired ratios."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np

A, B = 'X25519MLKEM768', 'SecP256r1MLKEM768'
CPU, FWD, REV, AUTO = 'cpu_avx2_mt', 'sla_hybrid', 'reverse_split_sla', 'adaptive_hybrid'
IFMA, GRAPH, IG, RG = 'cpu_ifma_mb8', 'gpu_overlap_graph', 'forward_ifma_mb8', 'reverse_split_graph'
NATIVE, TR, TF = 'native_openssl_tls', 'hykem_async_tls_reverse_split', 'hykem_async_tls_sla_cuda_v2'
FIXED = ['async_eager_fixed', 'graph_fixed', 'pipeline_fixed']
OPEN = [CPU, 'raw_cupqc_fixed', *FIXED, 'hykem_sla_cupqc']
TLS = [NATIVE, 'raw_cupqc_tls', *FIXED, 'hykem_async_tls_sla_cupqc']
RTT = [NATIVE, TF, 'reverse_min16', 'reverse_min32', TR, 'reverse_min64', 'reverse_fixed64']
DIMS = ['group', 'scenario', 'sla_us', 'target_rate', 'batch', 'concurrency', 'rtt_ms']
READY = ['ready_1_3', 'ready_4_7', 'ready_8_15', 'ready_16_31', 'ready_32_47', 'ready_48_63', 'ready_64_plus']
WHY = ['cpu_short', 'cpu_budget', 'cpu_busy', 'cpu_cost_or_slack']
FIELDS = ['throughput', 'p50_us', 'p99_us', 'gpu_pct', 't_x_us', 't_cpu_kem_us', 'kernel_us',
          'timeout_ratio', 'gpu_success_ratio', 'late_backlog_growth', 'last_quarter_slope_per_s',
          'cpu_core_us_per_request', 'cpu_us_per_handshake', 'server_cpu_us', 'client_cpu_us',
          'server_negotiation_share_p50_pct', 'server_negotiation_p50_us', 'mean_dispatch_wait_us',
          'peak_queue', 'mean_gpu_batch', 'cpu_pct', 'forward_pct', 'reverse_pct', *READY, *WHY]
ROUNDS = 7
SAMPLES = np.random.default_rng(203).integers(0, ROUNDS, (20000, ROUNDS))


def inputs():
    yield 'closed', 7, [CPU, GRAPH, IFMA, IG, RG]
    yield 'closed_recheck', 1, [CPU, GRAPH, IFMA, IG, RG]
    yield 'scalar', 7, ['cpu_scalar_mt']
    yield 'full', 7, [CPU, GRAPH, 'gpu_full_graph']
    for group in [A, B]:
        yield 'stack_' + group, 4, OPEN
        yield 'tls_stack_' + group, 2, TLS
    for case in ['Burst_56000', 'Burst_72000', 'Load-Shift_72000', 'Steady_88000']:
        yield 'long_' + case, 1, [CPU, FWD, REV]
    for rtt in [0, 1, 10]:
        yield f'tls_rtt_{rtt}', 5, RTT
    yield 'tcp', 2, ['native', 'forward', 'reverse', 'fixed64']
    for scenario in ['Steady', 'Burst', 'Load-Shift', 'tight']:
        yield 'adaptive_' + scenario, 24 if scenario == 'tight' else 12, [CPU, FWD, REV, AUTO]


def require(test, info):
    if not test:
        raise ValueError(info)


def segments(row):
    for field, total in [('arrivals', 'arrivals'), ('success','successes')]:
        require(sum(int(row[p+'_'+field]) for p in ('low1','high','low2')) == int(row[total]), row)
    for field, routes in [('gpu',['forward','reverse']), ('dispatched',['cpu','forward','reverse'])]:
        actual = sum(int(row[p+'_'+field]) for p in ('low1','high','low2'))
        require(actual == sum(int(row[r+'_requests']) for r in routes), row)


def load(path, count, modes):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open(newline='') as src:
        for line, x in enumerate(csv.DictReader(src), 2):
            where = f'{path}:{line}'
            require(None not in x and None not in x.values(), where)
            mode = x.get('path') or x.get('mode') or x['policy']
            if 'server_cpus' in x:
                require((x['server_cpus'], x['client_cpus']) == ('0,2', '4,6'), where)
                x['group'] = A
            else:
                require(x['cpu_affinity'] == '0,2,4,6', where)
            if 'batches' in x:
                require(int(x['batches']) == 64, where)
            if 'arrivals' in x:
                require(int(x['failed']) == 0 and int(x['peak_gpu_in_flight']) <= 2, where)
                x['gpu_pct'] = 100*float(x['gpu_offload_ratio'])
                if 'reverse_requests' in x:
                    if x['scenario'] == 'Load-Shift':
                        segments(x)
                    n = int(x['arrivals'])
                    for way in ['cpu', 'forward', 'reverse']:
                        x[way + '_pct'] = 100*int(x[way+'_requests'])/n
                    require(sum(int(x[k+'_requests']) for k in ['cpu','forward','reverse']) <= n, where)
                    require(abs(x['forward_pct']+x['reverse_pct']-x['gpu_pct']) < .001, where)
                    require(mode in [AUTO,REV] or not x['reverse_pct'], where)
                    require(mode in [AUTO,FWD] or not x['forward_pct'], where)
            if 'connections' in x:
                n, gpu = int(x['connections']), int(x['gpu_requests'])
                x['gpu_pct'] = 100*gpu/n
                if mode not in [NATIVE,'native'] and 'provider_submissions' in x:
                    require(int(x['provider_submissions']) == n == int(x['cpu_kem_requests'])+gpu, where)
                    require(x['async_pauses'] == x['async_resumes'], where)
                    if 'ready_1_3' in x:
                        require(sum(int(x[k]) for k in READY) == n, where)
                        if mode != TF:
                            require(sum(int(x[k]) for k in WHY) == n-gpu, where)
                if mode in [*FIXED, 'raw_cupqc_tls', 'fixed64', 'reverse_fixed64']:
                    require(gpu == n, where)
            x['throughput'] = x.get('requests_per_s') or x.get('goodput') or x['handshakes_per_s']
            key = tuple(x.get(k,'') for k in DIMS)
            rows = groups[key][mode]
            r = int(x['round'])
            require(r not in rows, where)
            rows[r] = x
    require(len(groups) == count, f'incomplete matrix {path}: {len(groups)}/{count}')
    for key, series in groups.items():
        require(set(series) == set(modes), (path,key,list(series)))
        for rows in series.values():
            require(sorted(rows) == list(range(1,ROUNDS+1)), (path,key))
        for r in range(1, ROUNDS+1):
            for k in ['arrivals','connections','arrival_window_us','batches']:
                require(len({s[r].get(k) for s in series.values()}) == 1,(path,key,k))
        yield dict(source=path.name, **dict(zip(DIMS,key))), series


def values(series, key):
    return np.array([float(series[i][key]) for i in range(1,ROUNDS+1)])


def ratios(x):
    # Resample whole rounds together. Neither individual requests nor p99s
    # from different runs are paired.
    lo, hi = np.quantile(np.median(x[SAMPLES],axis=1), [.025,.975])
    return dict(ratio=round(median(x),6), ci_low=round(lo,6), ci_high=round(hi,6))


def summarize(path, count, modes, levels, paired):
    for dims, series in load(path,count,modes):
        for mode in modes:
            rows = series[mode]
            entry = dict(**dims, mode=mode, rounds=ROUNDS, passed='')
            if 'sustainable' in rows[1]:
                entry['passed'] = int(sum(values(rows,'sustainable')))
            for field in FIELDS:
                entry[field] = round(median(values(rows,field)),6) if field in rows[1] else ''
            levels.append(entry)
        references = [modes[0]]
        if 'boringssl' in modes:
            references += ['boringssl','aws_lc']
        if IFMA in modes:
            references += [IFMA]
        if AUTO in modes:
            references += [FWD, REV]
        pairs = [(ref,m) for ref in references for m in modes if m!=ref]
        if modes in [OPEN,TLS]:
            pairs.extend(zip(modes[1:-1],modes[2:]))
            pairs.extend((modes[1], m) for m in modes[3:])
        for ref, candidate in pairs:
            metrics = ['throughput','p50_us','p99_us']
            if 'cpu_core_us_per_request' in series[ref][1]:
                metrics.append('cpu_core_us_per_request')
            for field in metrics:
                base, trial = values(series[ref],field), values(series[candidate],field)
                num, den = (trial,base) if field == 'throughput' else (base,trial)
                if np.any(den == 0):
                    continue
                paired.append(dict(**dims, reference=ref, candidate=candidate, metric=field, **ratios(num/den)))


def save(path, rows):
    with path.open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('results/v10_sm89'))
    parser.add_argument('--external', action='store_true', help='summarize the separate six-server TCP experiment')
    opts = parser.parse_args()
    levels, paired = [], []
    if opts.external:
        modes = ['native','forward','reverse','fixed64','boringssl','aws_lc']
        source = opts.directory/'tcp_external.csv'
        with source.open() as inp:
            for row in csv.DictReader(inp):
                require(row['connections']=='1024' and row['concurrency'] in ('128','512'), row)
                require(modes[(int(row['round'])+int(row['order'])-1) % len(modes)] == row['mode']
                        and 1 <= int(row['order']) <= len(modes), row)
                if row['mode'] in ('boringssl','aws_lc','native'):
                    require(row['gpu_requests']==row['gpu_batches']=='0', row)
                require(0 < float(row['p50_us']) <= float(row['p95_us']) <= float(row['p99_us']), row)
        summarize(source, 2, modes, levels, paired)
        save(opts.directory/'tcp_external_summary.csv',levels)
        save(opts.directory/'tcp_external_paired.csv',paired)
        print(f'{len(levels)*ROUNDS} rows verified, {len(levels)} controls, {len(paired)} paired ratios')
        return
    for name, count, modes in inputs():
        summarize(opts.directory/(name+'.csv'), count, modes, levels, paired)
    with (opts.directory/'diagnostic_shift.csv').open() as src:
        trial = list(csv.DictReader(src))
        require(sorted(x['policy'] for x in trial) == sorted([CPU,FWD,REV,AUTO]), 'diagnostic matrix')
        require(len({x['arrivals'] for x in trial}) == 1, 'diagnostic arrivals')
        for x in trial:
            require(x['round']=='1' and x['failed']=='0' and x['cpu_affinity']=='0,2,4,6', x)
            segments(x)
    save(opts.directory/'controls.csv',levels)
    save(opts.directory/'paired.csv',paired)
    thresholds = defaultdict(list)
    for row in levels:
        if row['source'].startswith('adaptive_'):
            thresholds[row['scenario'],row['sla_us'],row['mode']].append(row)
    bounds = []
    for (sc,sla,mode),rows in thresholds.items():
        candidates = sorted(rows,key=lambda x:int(x['target_rate']))
        stable = [r for r in candidates if r['passed'] == ROUNDS]
        best = stable[-1] if stable else {}
        bounds.append(dict(scenario=sc,sla_us=sla,mode=mode,
                           **{k:best.get(k,'') for k in ['target_rate','throughput','p99_us','forward_pct','reverse_pct']},
                           rate_pass_counts=' '.join(f"{r['target_rate']}={r['passed']}" for r in candidates)))
    save(opts.directory/'boundaries.csv',bounds)
    print(f'{len(levels)*ROUNDS} rows verified, {len(levels)} controls, {len(paired)} paired ratios')


if __name__ == '__main__':
    main()
