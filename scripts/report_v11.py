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



CPU, MB8 = 'cpu_avx2_mt', 'cpu_ifma_mb8'
MODES = [CPU, MB8, 'sla_hybrid', 'reverse_split_sla', 'adaptive_hybrid']
NATIVE = 'native_openssl_tls'
TLS_MODES = [NATIVE,CPU,MB8,'hykem_async_tls_sla_cuda_v2','hykem_async_tls_reverse_split','adaptive_hybrid']


def validate_vector(x, n, mode, gpu):
    batches = int(x['mb8_batches'])
    if mode == MB8:
        check(0 < batches <= n <= batches*8 and gpu == 0, x)
    else:
        check(not batches, x)
    if mode in [CPU,NATIVE]:
        check(gpu == 0, x)
    if mode in ['sla_hybrid','hykem_async_tls_sla_cuda_v2']:
        check(int(x['reverse_requests'])==0, x)
    if mode in ['reverse_split_sla','hykem_async_tls_reverse_split']:
        check(int(x['reverse_requests'])==gpu, x)


def validate_order(rows, modes, key):
    for i, r in enumerate(rows):
        check(r[key]==modes[(i//len(modes)+i%len(modes))%len(modes)],r)


def budget(d, masks):
    levels, pairs, limits, tls, ratios = [], [], [], [], []
    accounting=[]
    def check_clocks(path, rows, cores, handshake):
        groups=defaultdict(list)
        for r in rows:
            if handshake:
                fraction=float(r['cpu_us_per_handshake'])*int(r['connections'])/(float(r['wall_us'])*cores)
                key=(r['concurrency'],r['mode'])
            else:
                fraction=float(r['cpu_core_us_per_request'])*int(r['arrivals'])/(float(r['total_wall_us'])*cores)
                key=(r['target_rate'],r['policy'])
            groups[key].append(fraction)
        for (point,mode), series in groups.items():
            accounting.append(dict(source=path.name,cores=cores,point=point,mode=mode,
                over_102pct=sum(x>1.02 for x in series), observations=len(series),
                median_fraction=round(float(np.median(series)),6),max_fraction=round(max(series),6)))
    for cores, mask in masks.items():
        cfg = (d/f'budget_{cores}c.conf').read_text().splitlines()
        rates = [int(v) for v in next(line for line in cfg if line.startswith('rates ')).split()[1:]]
        for scenario in ['Steady','Burst']:
            path=d/f'budget_{scenario}_{cores}c.csv'
            cells=defaultdict(list)
            extra=d/f'extra_{scenario}_{cores}c.csv'
            sources=[path]
            grid=rates.copy()
            if extra.exists():
                sources.append(extra)
                grid.extend([cores*k*1000 for k in (64,72,80,96)])
            for source in sources:
                check_clocks(source, read(source), cores, False)
            for x in (row for source in sources for row in read(source)):
                validate_open(x,mask,120000)
                check(x['scenario']==scenario and x['early_shed']==x['slack_routing']=='0',x)
                validate_vector(x,int(x['cpu_requests']),x['policy'],int(x['forward_requests'])+int(x['reverse_requests']))
                cells[int(x['target_rate'])].append(x)
            check(sorted(cells)==grid, path)
            for rate,rows in cells.items():
                validate_order(rows,MODES,'policy')
                group=group_rows(rows,MODES)
                meta=dict(source=path.name if rate in rates else extra.name,cores=cores,scenario=scenario,rate=rate)
                levels.extend(open_levels(group,meta))
                for ref in [CPU,MB8]:
                    for trial in MODES:
                        if trial==ref: continue
                        both=all(int(x['sustainable']) for k in [ref,trial] for x in group[k])
                        # Predefined tolerance for comparing useful work, round by round.
                        match=both and all(abs(float(b['goodput'])/float(a['goodput'])-1)<=.01
                                           for a,b in zip(group[ref],group[trial]))
                        pairs.extend(compare(group,dict(**meta,both_pass=int(both),matched=int(match)),
                                             ref,trial,dict(goodput='ratio',cpu_us_per_success='saved_pct',
                                                            p99_us='ratio',gpu_pct='delta_pp')))
            for m in MODES:
                series=[r for r in levels if r['cores']==cores and r['scenario']==scenario and r['policy']==m]
                top=max((r for r in series if r['passed']==ROUNDS),key=lambda r:r['rate'],default={})
                limits.append(dict(cores=cores, scenario=scenario, policy=m,
                    **{k:top.get(k,'') for k in ('rate','goodput','p99_us','cpu_us_per_success','gpu_pct')},
                    passes=' '.join(f"{r['rate']}={r['passed']}" for r in series)))
        path=d/f'tls_{cores}c.csv'
        cells=defaultdict(list)
        check_clocks(path,read(path),cores,True)
        for x in read(path):
            n=int(x['connections'])
            mode=x['mode']
            gpu=int(x['gpu_requests'])
            check(n==1024 and x['group']=='X25519MLKEM768' and x['cpu_affinity']==mask and
                  int(x['workers'])==cores and x['rtt_ms']=='0' and int(x['peak_gpu_in_flight'])<=2 and
                  x['async_pauses']==x['async_resumes'] and
                  int(x['provider_submissions'])==gpu+int(x['cpu_kem_requests'])==(0 if mode==NATIVE else n),x)
            validate_vector(x,n,mode,gpu)
            check(np.isclose(float(x['gpu_share_pct']),100*gpu/n,rtol=1e-5),x)
            cells[int(x['concurrency'])].append(x)
        check(sorted(cells)==[128,512],path)
        for concurrency,rows in cells.items():
            meta=dict(source=path.name,cores=cores,concurrency=concurrency)
            validate_order(rows,TLS_MODES,'mode')
            group=group_rows(rows,TLS_MODES,'mode')
            for mode,series in group.items():
                tls.append(dict(**meta,mode=mode,**median_row(series,[
                    'handshakes_per_s','p50_us','p99_us','cpu_us_per_handshake','process_cpu_us_per_handshake',
                    'server_negotiation_share_p50_pct','gpu_share_pct','reverse_requests','mb8_batches'])))
            for ref in [CPU,MB8,NATIVE]:
                for trial in TLS_MODES:
                    if trial!=ref:
                        ratios.extend(compare(group,meta,ref,trial,dict(handshakes_per_s='ratio',p99_us='ratio',
                             cpu_us_per_handshake='saved_pct',process_cpu_us_per_handshake='saved_pct')))
    # Select the highest matched point for all five implementations, not
    # the point showing the most favourable CPU saving for a given route.
    common=[]
    for cores in masks:
        for sc in ['Steady','Burst']:
            matched=defaultdict(list)
            for x in pairs:
                if (x['cores']==cores and x['scenario']==sc and x['metric']=='cpu_us_per_success'
                    and x['reference']==CPU and x['matched']):
                    matched[x['rate']].append(x)
            rate=max((k for k,v in matched.items() if len(v)==len(MODES)-1),default=None)
            if rate is None: continue
            for r in levels:
                if r['cores']!=cores or r['scenario']!=sc or r['rate']!=rate: continue
                item=next((x for x in matched[rate] if x['candidate']==r['policy']),{})
                common.append(dict(cores=cores,scenario=sc,rate=rate,policy=r['policy'],
                            goodput=r['goodput'],gpu_pct=r['gpu_pct'],cpu_us=r['cpu_us_per_success'],
                            saved_pct=item.get('estimate',''),low=item.get('low',''),high=item.get('high','')))
    if common: write(d/'budget_common.csv',common)
    write(d/'budget_summary.csv',levels)
    write(d/'budget_paired.csv',pairs)
    write(d/'budget_limits.csv',limits)
    write(d/'budget_clock_check.csv',accounting)
    write(d/'tls_summary.csv',tls)
    write(d/'tls_paired.csv',ratios)
    print(f'Validated {len(levels)*ROUNDS} open-loop rows and {len(tls)*ROUNDS} TLS rows')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('results/v11_sm89'))
    parser.add_argument('--budget',action='store_true',help='also validate the core-budget matrix')
    parser.add_argument('--cpus',default='0,2,4,6')
    args=parser.parse_args()
    hol(args.directory)
    if args.budget:
        budget(args.directory,{n:','.join(args.cpus.split(',')[:n]) for n in (1,2,4)})
