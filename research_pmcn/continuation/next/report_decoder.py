"""Put completed H23 decoder measurements into the campaign's paired scoreboard."""

import csv
import json

import numpy as np


def summarize(directory):
    rows = list(csv.DictReader((directory / 'per_image.csv').open()))
    fields = ('split', 'arm', 'id', 'family', 'group', 'n', 'raw_absrel',
              'aligned_absrel', 'delta1', 'log_bias', 'seed', 'model_coverage', 'nonpositive')
    with (directory / 'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            seed, _, arm = row['run'].partition('-')
            split = 'synthetic_development' if row['family'] == 'render' else 'real_development'
            writer.writerow(dict(split=split, arm=arm or 'frozen', id=row['id'],
                                 family=row['family'], group=row['id'], n=row['present'],
                                 raw_absrel=row['absrel'], aligned_absrel=row['aligned_absrel'],
                                 delta1=row['delta1'], log_bias=row['log_bias'], seed=seed if arm else '',
                                 model_coverage=row['model_coverage'], nonpositive=row['nonpositive']))
    curves(directory)


def curves(directory):
    import torch
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5.6), layout='constrained')
    axes = figure.subplots(2, 1, sharex=True)
    fig = directory / 'decoder_curves.png'
    csv_path = directory / 'curves.csv'
    columns = ('arm', 'seed', 'step', 'total', 'gradient_norm', 'metric', 'reprojection', 'positivity', 'consistency')
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for detail in sorted(directory.glob('*-*.json')):
            if not detail.with_suffix('.pt').is_file():
                continue
            record = json.loads(detail.read_text())
            arm, seed = record['arm'], record['seed']
            state = torch.load(detail.with_suffix('.pt'), weights_only=True, map_location='cpu', mmap=True)
            history = state['curve']
            for point in history:
                writer.writerow(dict(arm=arm, seed=seed, step=point['step'], total=point['total'],
                                     gradient_norm=point['grad'], **dict(zip(columns[5:], point['terms']))))
            for i, (axis, label) in enumerate(zip(axes, ('Metric log-depth loss', 'Crop consistency loss'))):
                if i == 1 and arm == 'ordinary':
                    continue
                values = np.asarray([p['terms'][0 if i == 0 else 3] for p in history])
                size = max(1, min(40, len(values)))
                steps = np.arange(size, len(values) + 1)
                average = np.convolve(values, np.ones(size) / size, 'valid')
                axis.plot(steps, average, label=f'{arm}, seed {seed}', linewidth=1.2)
                axis.set_ylabel(label)
                axis.grid(alpha=.2)
                axis.legend(frameon=False, ncols=2, fontsize=8)
    axes[-1].set_xlabel('Optimizer update')
    figure.suptitle('H23 training losses · 40-update moving mean')
    figure.savefig(fig, dpi=160)


def rotation_curves(directory):
    import torch
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 5.8), layout='constrained')
    axes = figure.subplots(2, 1, sharex=True)
    with (directory / 'curves.csv').open('w', newline='') as stream:
        writer = None
        for path in sorted(directory.glob('*.pt')):
            seed, arm = path.stem.split('-', 1)
            state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            history = state['curve']
            records = [dict(arm=arm, seed=seed, **row) for row in history]
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=records[0].keys())
                writer.writeheader()
            writer.writerows(records)
            for axis, term in zip(axes, ('metric', 'consistency')):
                if term == 'consistency' and arm == 'ordinary':
                    continue
                values = np.asarray([p[term] for p in history])
                size = min(60, len(values))
                axis.plot(np.arange(size, len(values) + 1),
                          np.convolve(values, np.ones(size) / size, 'valid'),
                          label=f'{arm.replace("_", " ")}, seed {seed}', linewidth=1.1)
    for axis, label in zip(axes, ('Metric log-depth loss', 'Rotation consistency loss')):
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        axis.legend(frameon=False, ncols=2, fontsize=8)
    axes[-1].set_xlabel('Optimizer update')
    figure.suptitle('H29 training losses · 60-update moving mean')
    figure.savefig(directory / 'rotation_curves.png', dpi=160)


def camera_curves(directory):
    from matplotlib.figure import Figure

    figure=Figure(figsize=(9,5.5),layout='constrained')
    axes=figure.subplots(2,1,sharex=True)
    with (directory/'curves.csv').open('w',newline='') as stream:
        writer=None
        for path in sorted(directory.glob('[0-9]*-*.json')):
            detail=json.loads(path.read_text())
            arm,seed=detail['arm'],detail['seed']
            rows=[dict(arm=arm,seed=seed,**row) for row in detail['curve']]
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            for axis,term in zip(axes,('optics','rays')):
                values=np.asarray([r[term] for r in rows])
                span=min(len(values),50)
                axis.plot(np.arange(span,len(values)+1),
                          np.convolve(values,np.ones(span)/span,'valid'),
                          linewidth=1.05,label=f'{arm.replace("_"," ")}, {seed}')
    for axis,label in zip(axes,('Camera coefficient loss','Angular ray loss')):
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        axis.legend(frameon=False,ncols=3,fontsize=7)
    axes[-1].set_xlabel('Optimizer update')
    figure.suptitle('H35 camera supervision · 50-update moving mean')
    figure.savefig(directory/'camera_curves.png',dpi=160)


def scale_curves(directory):
    from collections import defaultdict
    from matplotlib.figure import Figure

    with (directory/'curves.csv').open(newline='') as stream:
        curves=defaultdict(list)
        for row in csv.DictReader(stream):
            curves[row['arm'],row['seed']].append(row)
    figure=Figure(figsize=(9,5.6),layout='constrained')
    axes=figure.subplots(2,1,sharex=True)
    for (arm,seed),rows in sorted(curves.items()):
        for ax,term in zip(axes,('global_loss','pair_loss')):
            if term=='pair_loss' and arm!='counterfactual':
                continue
            items=np.array([float(r[term]) for r in rows])
            window=min(50,len(items))
            x=np.arange(window,len(items)+1)
            ax.plot(x,np.convolve(items,np.ones(window)/window,'valid'),
                    label=f'{arm}, seed {seed}',linewidth=1.1)
    for ax,label in zip(axes,('Global scale loss','Material-pair consistency loss')):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend(frameon=False,ncols=2,fontsize=8)
    axes[-1].set_xlabel('Optimizer update')
    figure.suptitle('H43 training losses · 50-update moving mean')
    figure.savefig(directory/'scale_curves.png',dpi=160)


def metric_curves(directory, stage='H51'):
    from collections import defaultdict
    from matplotlib.figure import Figure

    curves = defaultdict(list)
    with (directory / 'curves.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            curves[row['arm'], row['seed']].append(row)
    figure = Figure(figsize=(9, 5.6), layout='constrained')
    axes = figure.subplots(2, 1, sharex=True)
    for (arm, seed), records in sorted(curves.items()):
        for axis, term in zip(axes, ('raw', 'constraint')):
            if term == 'constraint' and not any(float(row[term]) for row in records):
                continue
            values = np.array([float(row[term]) for row in records])
            window = min(100, len(values))
            moving = np.convolve(values, np.ones(window) / window, 'valid')
            steps = [int(row['step']) for row in records[window - 1:]]
            axis.plot(steps, moving, label=f'{arm.replace("_", " ")}, {seed}', linewidth=1.1)
    for axis, label in zip(axes, ('Smoothed AbsRel on training views', 'Additional loss term')):
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        axis.legend(frameon=False, ncols=2, fontsize=7)
    axes[-1].set_xlabel('Optimizer update')
    figure.suptitle(f'{stage} metric supervision · 100-update moving mean')
    figure.savefig(directory / 'metric_curves.png', dpi=160)


def difficulty_curves(directory):
    from collections import defaultdict
    from matplotlib.figure import Figure

    spec = json.loads((directory/'protocol.json').read_text())
    families = [*sorted(spec['training']),'Procedural rooms']
    variants = spec['variants']
    runs = defaultdict(list)
    with (directory/'curves.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            runs[row['arm'],row['seed'],int(row['domain'])].append(row)
    summaries = []
    for (arm,seed,domain),records in sorted(runs.items()):
        full = len(records)
        boundary = max(1,full//3)
        for interval,items in (('all',records),('first_third',records[:boundary]),
                               ('last_third',records[-boundary:])):
            for v in variants:
                summaries.append(dict(arm=arm,seed=seed,family=families[domain],interval=interval,
                                      variant=v,count=sum(r['variant']==v for r in items),draws=len(items)))
    with (directory/'curriculum_draws.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    figure = Figure(figsize=(10,6.4),layout='constrained')
    axes = figure.subplots(2,2,sharex=True,sharey=True).flat
    for domain,axis in enumerate(axes):
        fixed = [v for (arm,_,d),v in runs.items() if arm=='dense_shape' and d==domain]
        adaptive = [v for (arm,_,d),v in runs.items() if arm=='failure_driven' and d==domain]
        baseline = np.mean([float(r['draw_probability']) for v in fixed for r in v])
        axis.axhline(baseline,color='.5',linestyle='--',linewidth=.9,label='Uniform probability')
        x = [int(r['step']) for r in adaptive[0]]
        for name in variants:
            selected = np.mean([[float(r['variant']==name) for r in run] for run in adaptive],axis=0)
            window = min(45,len(selected))
            trend = np.convolve(selected,np.ones(window)/window,'valid')
            axis.plot(x[window-1:],trend,linewidth=1.2,label=name.replace('_',' '))
        axis.set_title(families[domain],loc='left')
        axis.set_xlabel('Optimizer update')
        axis.set_ylabel('Observed transform fraction')
        axis.grid(alpha=.2)
    figure.axes[0].legend(frameon=False,ncols=2,fontsize=7)
    figure.suptitle('H64 adaptive transforms · 45 draws per family moving mean')
    figure.savefig(directory/'curriculum_curves.png',dpi=160)


def route_tradeoff(directory):
    from collections import defaultdict
    from matplotlib.figure import Figure

    arms = (
        ('baseline','ViT-L 1,800','#6a737e','o'),
        ('L2376','ViT-L 2,376','#526784','s'),
        ('B576_metric','ViT-B focal transfer','#007d72','D'),
        ('known_focal','ViT-L supplied focal','#a75731','^'),
    )
    scores = defaultdict(list)
    with (directory/'per_frame.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] in ('DrivingStereo','DrivingStereoNew'):
                scores[row['group'],row['arm']].append([float(row['raw_absrel']),float(row['aligned_absrel'])])
    groups = sorted({g for g,_ in scores})
    figure = Figure(figsize=(10,4.2),layout='constrained')
    axes = figure.subplots(1,2,sharey=True)
    for dim,(ax,title) in enumerate(zip(axes,('Raw axial AbsRel','Scale-aligned AbsRel'))):
        for i,(arm,label,color,marker) in enumerate(arms):
            y = np.arange(len(groups))+(.13*i-.195)
            x = [np.mean(scores[group,arm],axis=0)[dim] for group in groups]
            ax.scatter(x,y,s=33,marker=marker,color=color,label=label,zorder=3)
        ax.set_title(title,loc='left')
        ax.set_xlabel('Error')
        ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(np.arange(len(groups)),labels=[
        f'{g[5:10]} · {"new route" if i>=2 else "earlier route"}' for i,g in enumerate(groups)])
    axes[0].invert_yaxis()
    handles,labels = axes[1].get_legend_handles_labels()
    figure.legend(handles,labels,frameon=False,ncols=4,fontsize=8,loc='outside lower center')
    figure.suptitle('Fixed camera transfer on four DrivingStereo test routes')
    figure.savefig(directory/'route_tradeoff.png',dpi=170)
