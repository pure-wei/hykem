#!/usr/bin/env python3
"""Sequential Group A, fixed V10 cost tables. Rotate all modes inside each process."""
import argparse
import csv
from pathlib import Path
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',type=Path,default=Path('build-v10'))
p.add_argument('--directory',type=Path,default=Path('results/v11_sm89_replay'))
p.add_argument('--cpus', default='0,2,4,6')
p.add_argument('--budgets',type=int,nargs='+',choices=(1,2,4),default=[1,2,4])
p.add_argument('--extend',action='store_true',help='extend saturated open-loop grids without changing previous measurements')
p.add_argument('--part',choices=['open','tls','both'],default='both')
args=p.parse_args()
cpus=args.cpus.split(',')
if len(cpus)!=4 or len(set(cpus))!=4 or not all(x.isdecimal() for x in cpus):
    p.error('expected four distinct physical CPU IDs')
d=args.directory
d.mkdir(parents=True,exist_ok=True)
old=Path('results/v10_sm89')
template=(old/'adaptive_Steady.conf').read_text().splitlines()
common=['--budget-suite','--group','X25519MLKEM768','--model',old/'cuda_v2.yaml','--reverse-model',old/'reverse_split.yaml']
for cores in args.budgets:
    mask=','.join(cpus[:cores])
    def run(name,target,*options):
        path=d/f'{name}_{cores}c.csv'
        if path.exists():
            raise FileExistsError(path)
        print('running',path,flush=True)
        subprocess.run(['taskset','-c',mask,args.build/target,*common,*options,'--output',path],check=True)
    if args.part!='tls':
        # Common offered work per physical core. Include saturation points
        # for both scalar OpenSSL and the vectorized host control.
        prefix='extra' if args.extend else 'budget'
        rates=[64,72,80,96] if args.extend else [6,10,14,16,18,20,22,24,28,32,40,48,56]
        cfg=d/f'{prefix}_{cores}c.conf'
        updates=dict(cpu_affinity=mask,rates=' '.join(str(k*1000*cores) for k in rates))
        cfg.write_text(''.join((line.split()[0]+' '+updates[line.split()[0]] if line.split() and
                                line.split()[0] in updates else line)+'\n' for line in template))
        for sc in ['Steady','Burst']:
            if args.extend:
                with (d/f'budget_{sc}_{cores}c.csv').open() as src:
                    rows=list(csv.DictReader(src))
                if len(rows)!=455: raise ValueError('incomplete base grid')
                last=[r for r in rows if int(r['target_rate'])==56000*cores]
                if not any(sum(int(r['sustainable']) for r in last if r['policy']==m)==7
                           for m in {r['policy'] for r in last}): continue
            run(prefix+'_'+sc,'bench_open_loop','--core-budget',str(cores),'--config',cfg,
                '--scenario',sc,'--warm-us','120000')
    if not args.extend and args.part!='open':
        run('tls','bench_tls_handshake','--cpus',mask,'--connections','1024','--concurrency','128,512',
            '--rounds','7','--rtt-ms','0')
