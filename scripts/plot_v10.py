#!/usr/bin/env python3
"""Plot V10 controls from the validated summary CSVs without rerunning benchmarks."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from report_v10 import A, B, CPU, GRAPH, IFMA, IG, RG, REV, FWD, AUTO, TLS, TR

INK = '#142F46'
TEAL = '#00786D'
RED = '#BF492E'
BLUE = '#3568AD'
AMBER = '#BA7400'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path, default=Path('results/v10_sm89'))
    d = ap.parse_args().directory
    with (d/'controls.csv').open() as f:
        controls = list(csv.DictReader(f))
    with (d/'paired.csv').open() as f:
        paired = list(csv.DictReader(f))

    def select(rows, src, **filters):
        return [x for x in rows if x['source']==src+'.csv' and
                all(x[k]==str(v) for k,v in filters.items())]

    def point(src, name, **filters):
        x, = select(controls,src,mode=name,**filters)
        return x

    plt.rcParams.update({'font.size':9, 'axes.labelcolor':INK, 'text.color':INK,
                         'axes.titleweight':'bold', 'axes.titlepad':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'pdf.fonttype':42, 'xtick.color':INK,
                         'ytick.color':INK, 'axes.edgecolor':'#BBCAD1', 'axes.axisbelow':True})
    fig, axes = plt.subplots(3,2,figsize=(12,10.5),layout='constrained')
    fig.set_constrained_layout_pads(hspace=.055,wspace=.03)
    for ax in axes.flat:
        ax.grid(axis='y',color='#E4EAED',lw=.8)

    ax=axes[0,0]
    batches=[1,4,8,16,32,64,128]
    for name,label,color,mark in [(CPU,'CPU (OpenSSL)',INK,'o'),(GRAPH,'Forward',AMBER,'<'),
                                   (RG,'Reverse',RED,'^'),(IFMA,'CPU (MB8)',BLUE,'s'),
                                   (IG,'Forward (MB8)',TEAL,'D')]:
        y=[float(point('closed',name,batch=b)['p50_us']) for b in batches]
        ax.plot(range(7),y,mark+'-',lw=1.6,ms=4.5,label=label,color=color)
    ax.set(yscale='log',xticks=range(7),xticklabels=batches,ylabel='Batch p50 (µs)',xlabel='Batch size')
    ax.set_yticks([40,100,250,500,1000,2000],['40','100','250','500','1,000','2,000'])
    ax.set_title('A   Group A · closed batches',loc='left')
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='lower right')

    ax=axes[0,1]
    for group,tag,col,shift in [(A,'A',TEAL,-.08),(B,'B',BLUE,.08)]:
        for j,name in enumerate(TLS[2:]):
            x,=select(paired,'tls_stack_'+group,reference=TLS[1],candidate=name,metric='throughput',concurrency=128)
            m,l,h=map(float,[x['ratio'],x['ci_low'],x['ci_high']])
            ax.errorbar(j+shift,m,yerr=[[m-l],[h-m]],fmt='o',capsize=4,color=col,
                        label=('Group '+tag) if not j else None)
    ax.axhline(1,ls='--',c=INK,lw=.9)
    ax.set(xticks=range(4),xticklabels=['Async eager','Graph','Two slots','SLA'],
           ylabel='Throughput / serial eager (×)',xlabel='Cumulative changes, paired 95% CI')
    ax.legend(frameon=False,ncol=2,fontsize=8)
    ax.set_title('B   TLS · cuPQC stack at 128 connections',loc='left')

    ax=axes[1,0]
    scenarios=['Burst_56000','Burst_72000','Load-Shift_72000','Steady_88000']
    for mode,label,col,offset in [(CPU,'CPU',INK,-.25),(FWD,'Forward',BLUE,0),(REV,'Reverse',RED,.25)]:
        rows=[point('long_'+k,mode) for k in scenarios]
        bars=ax.bar(np.arange(4)+offset,[float(x['p99_us'])/1000 for x in rows],.225,color=col,label=label)
        ax.bar_label(bars,labels=[x['passed']+'/7' for x in rows],padding=3,fontsize=7,bbox=dict(facecolor='white',edgecolor='none',pad=.45))
    ax.axhline(5,c=INK,ls='--',lw=1,zorder=0)
    ax.set(xticks=range(4),xticklabels=['Burst 56','Burst 72','Shift 72','Steady 88'],
           xlabel='Offered load (k/s) · labels show passing rounds',ylabel='Median p99 (ms)')
    ax.set_ylim(0,ax.get_ylim()[1]*1.28)
    ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper left')
    ax.set_title('C   Group A · 10 s windows, 5 ms SLA',loc='left')

    ax=axes[1,1]
    for mode,label,col,mark in [(CPU,'CPU',INK,'o'),(FWD,'Forward',BLUE,'s'),(REV,'Reverse',RED,'^'),(AUTO,'Adaptive',TEAL,'D')]:
        rows=sorted(select(controls,'adaptive_Burst',mode=mode),key=lambda x:int(x['target_rate']))
        ax.plot([float(x['target_rate'])/1000 for x in rows],[float(x['p99_us'])/1000 for x in rows],
                mark+'-',color=col,label=label,ms=4)
    ax.axhline(5,c=INK,ls='--',lw=.9)
    ax.set_ylim(0,6.25)
    ax.set(ylabel='Median p99 (ms)',xlabel='Offered load (k/s)')
    ax.legend(ncol=2,frameon=False,fontsize=8,loc='upper left')
    ax.set_title('D   Group A · burst scan, 120 ms windows',loc='left')

    ax=axes[2,0]
    conc=[64,128,256,512,1024]
    for name,label,col,style in [('reverse_min16','min 16',AMBER,'o-'),('reverse_min32','min 32',TEAL,'s--'),
                                 (TR,'min 48',BLUE,'^:'),('reverse_min64','min 64',RED,'x-.')]:
        ax.plot(range(5),[float(point('tls_rtt_0',name,concurrency=c)['gpu_pct']) for c in conc],
                style,ms=5,label=label,color=col)
    ax.set(xticks=range(5),xticklabels=conc,ylabel='Reverse GPU requests (%)',xlabel='Concurrent connections')
    ax.set_ylim(-.4,max(4,ax.get_ylim()[1]*1.3))
    ax.legend(ncol=2,frameon=False,fontsize=8,loc='upper left')
    ax.set_title('E   Group A · TLS routing at 0 ms simulated RTT',loc='left')

    ax=axes[2,1]
    for name,label,col,offset in [('native','Native',INK,-.3),('forward','Forward',BLUE,-.1),
                                  ('reverse','Reverse',TEAL,.1),('fixed64','Forced GPU',RED,.3)]:
        y=[float(point('tcp',name,concurrency=c)['throughput'])/1000 for c in (128,512)]
        ax.bar(np.arange(2)+offset,y,.185,color=col,label=label)
    ax.set(xticks=range(2),xticklabels=[128,512],ylabel='Verified handshakes (k/s)',xlabel='Concurrent connections')
    ax.set_ylim(0,ax.get_ylim()[1]*1.3)
    ax.legend(ncol=2,frameon=False,fontsize=8,loc='upper left')
    ax.set_title('F   Group A · TCP loopback, 2 + 2 cores',loc='left')
    fig.savefig(d/'controls.pdf',metadata={'CreationDate':None})
    fig.savefig(d/'controls.png',dpi=300)


if __name__ == '__main__':
    main()
