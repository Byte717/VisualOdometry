"""Regenerate the report figures from saved S9 metrics."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import data


def report_rows(path, name):
    return json.loads((path/f'{name}.json').read_text())


def failure_modes(path, output):
    table = {r['arm']:r for r in report_rows(path,'archive')['table'] if r['split']=='archive'}
    d = table['vitl']
    k = table['vitl_K']
    names = [n for n in d['absrel_domains']]
    labels = ['DIODE in','DIODE out','ETH3D','KITTI','NYU']
    w = .24
    x = np.arange(len(names))
    fig,axes = plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    ax,bx = axes
    for i, (row,key,label) in enumerate([(d,'absrel','Raw U'),(k,'absrel','Raw K'),(d,'optimum','Oracle U')]):
        ax.bar(x+w*(i-1),[row[f'{key}_domains'][n] for n in names],w,label=label)
    ax.set(ylabel='AbsRel',title='Where the metric error comes from',xticks=x,xticklabels=labels)
    ax.tick_params(axis='x',labelrotation=20)
    ax.legend(frameon=False)
    with (path/'depth_bands.csv').open() as f:
        bands = list(csv.DictReader(f))
    for name,label in zip(names,labels):
        values = []
        for lo in [0,2,5,10,20,40,80]:
            rows = [r for r in bands if r['domain']==name and float(r['lower'])==lo]
            if rows:
                wgt = np.asarray([int(r['count']) for r in rows])
                if sum(wgt)>=400:
                    values.append((lo,float(np.average([float(r['log_error']) for r in rows],weights=wgt))))
        if values:
            pos,residual = np.array(values).T
            bx.plot([list([0,2,5,10,20,40,80]).index(int(o)) for o in pos],residual,'o-',label=label)
    bx.axhline(0,color='.6',linewidth=.8)
    bx.set(ylabel='Mean log(pred / GT), U aligned',title='Residual by GT depth band',
           xticks=np.arange(7),xticklabels=['<2','2–5','5–10','10–20','20–40','40–80','≥80'])
    bx.set_xlabel('Metres; pixel-weighted within band')
    bx.legend(frameon=False,fontsize=8)
    fig.savefig(output/'failure_modes.png',dpi=165)
    plt.close(fig)


def screen_plot(path,output):
    probes = report_rows(path,'probes')
    nonlinear = report_rows(path,'nonlinear')
    together = [
        (probes['contrasts'], [('depth','Depth only'),('rgb','RGB + geometry'),('disagreement','Model disagreement'),
                               ('tokens','Frozen tokens'),('multiscale','Multiscale tokens')],'Ridge probes'),
        (nonlinear['contrasts'], [('direct','Direct MLP'),('direct_pairs','Direct + pair loss'),
                                  ('graph','Relational graph'),('graph_pairs','Graph + pair loss'),
                                  ('graph_geometry','Graph, geometry only')],'Matched nonlinear decoders'),
    ]
    fig,axes = plt.subplots(1,2,figsize=(10.8,3.75),layout='constrained',sharex=True)
    for ax,(rows,arms,title) in zip(axes,together):
        axes_values = {r['arm']:r for r in rows if r['split']=='lodo' and r['field']=='aligned' and r['ref']=='vitl'}
        for i,(name,label) in enumerate(arms):
            row = axes_values[name]
            lo,hi = row['ci']
            p = row['gain']
            ax.errorbar(p,i,xerr=[[p-lo],[hi-p]],fmt='o',color='#a04036' if p<0 else '#168070',capsize=3)
        ax.axvline(0,color='.45',linewidth=.8)
        ax.set(title=title,yticks=np.arange(len(arms)),yticklabels=[label for _,label in arms],
               xlabel='Held-family aligned AbsRel improvement (%)')
        ax.invert_yaxis()
    fig.savefig(output/'learnability.png',dpi=165)
    plt.close(fig)


def external_plot(path,output):
    r = report_rows(path,'external')
    table = {v['arm']:v for v in r['table']}
    names = [('vitb_U1800','MoGe-2 B'),('vitl_U1800','MoGe-2 L 1800'),('vitl_U3600','MoGe-2 L 3600'),
             ('detail_U','Frequency split'),('depthpro_U','Depth Pro'),('pro_committee_U','L + Depth Pro')]
    names = [(arm,label) for arm,label in names if arm in table]
    oracles = list(csv.DictReader((path/'external_oracles.csv').open()))
    fig,axes = plt.subplots(1,2,figsize=(11,3.85),layout='constrained')
    ax,bx = axes
    for i,(family,label) in enumerate([('middlebury2021','Indoor: Middlebury'),('boreas_rt','Outdoor: Boreas-RT')]):
        x = np.arange(len(names))
        ax.bar(x+(i-.5)*.38,[table[n]['absrel_domains'][family] for n,_ in names],.38,label=label)
        base = [o for o in oracles if o['domain']==family and o['arm']=='vitl_U3600']
        keys = ('global_oracle','depth_oracle','plus_grid','plus_stratified_shuffle')
        means = [np.mean([float(m[k]) for m in base]) for k in keys]
        bx.bar(np.arange(4)+(i-.5)*.38,means,.38,label=label)
    ax.set(title='Frozen RGB-only baselines',ylabel='Raw AbsRel',xticks=np.arange(len(names)),
           xticklabels=[s for _,s in names])
    bx.set(title='Held-block oracles: MoGe-2 L 3600',ylabel='Aligned AbsRel (oracle)',
           xticks=np.arange(4),xticklabels=['Global','Depth-only','+ grid','+ shuffled'])
    for a in axes:
        a.tick_params(axis='x',labelrotation=23)
        a.legend(frameon=False,fontsize=8)
    fig.savefig(output/'external.png',dpi=165)
    plt.close(fig)


def main(argc: int, *argv: str) -> int:
    path = Path(argv[1]) if argc > 1 else data.HERE/'results'
    output = data.HERE/'figures'
    output.mkdir(exist_ok=True)
    failure_modes(path,output)
    screen_plot(path,output)
    external_plot(path,output)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
