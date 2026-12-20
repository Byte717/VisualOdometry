"""Session 3: upstream `train_moge12.py` vs the research_reset trainer port on the same REAL converted data, same checkpoint,
same seed (CPU, one thread, fp32).  Compares per-micro-batch data checksums, per-micro-batch losses, and the parameters + EMA
after N optimiser steps.  Two scheduler settings: the published one (backbone lr = 0 for the first 1000 steps: head-only update) and
a unit one (both groups lr x1: every parameter updated), so that backbone gradients are compared as well.

usage: s3_parity.py [steps=2] [accum=2] [batch=2] [grad_ckpt=0] [device=cpu]   (cpu: bitwise; cuda: reports tolerances only)
"""
import copy
import os
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import os
SCRATCH = Path(os.environ.get('RR_SCRATCH', ROOT / 'DepthModelMax_Research/.scratch/research_reset_s3_20261219'))
DATA = Path(os.environ.get('RR_PARITY_DATA', SCRATCH / 'moge_data'))
PY = Path(os.environ.get('RR_PY', SCRATCH / 'venv/bin/python'))
OUT = Path(os.environ.get('RR_PARITY_OUT', ROOT / 'research_reset/experiments/S3_parity'))   # session-3 evidence is never overwritten: session 4 sets RR_PARITY_OUT
CKPT = ROOT / 'DepthModelMax_Research/models/v4_a1/pretrained/model.pt'
UPSTREAM = json.loads((ROOT / 'research_reset/configs/upstream_moge2_train_v2.json').read_text())


def make_config(unit_lr: bool) -> dict:
    import torch
    blob = torch.load(CKPT, map_location='cpu', weights_only=True)
    c = copy.deepcopy(UPSTREAM)
    c['model'] = {**blob['model_config'], 'num_tokens_range': [256, 320]}
    c['low_resolution_training_steps'] = 0
    data = c['data']
    data['datasets'] = [d for d in data['datasets'] if d['name'] in ('Hypersim', 'TartanAir')]
    for d in data['datasets']:
        d['path'] = str(DATA / d['name'])
    data['area_range'] = [60000, 90000]
    if unit_lr:
        c['lr_scheduler']['params']['schedulers'][0]['params']['lr_lambda'] = ['1.0', '1.0']
    return c


def main(argc: int, *argv: str) -> int:
    steps = int(argv[1]) if argc > 1 else 2
    accum = int(argv[2]) if argc > 2 else 2
    bs = int(argv[3]) if argc > 3 else 2
    gc = int(argv[4]) if argc > 4 else 0
    dev = argv[5] if argc > 5 else 'cpu'
    os.environ['S3_DEVICE'] = dev
    OUT.mkdir(parents=True, exist_ok=True)
    py = PY
    report = {'device': dev, 'steps': steps, 'accum': accum, 'batch_forward': bs, 'grad_ckpt': gc, 'runs': {}}
    for tag, unit in (('published_schedule', False), ('unit_lr', True)):
        cfg = make_config(unit)
        ws_up = SCRATCH / f'parity_{tag}_upstream'
        ws_pt = SCRATCH / f'parity_{tag}_port'
        for w in (ws_up, ws_pt):
            if w.exists():
                import shutil; shutil.rmtree(w)
        cfg_path = SCRATCH / f'parity_{tag}.json'
        cfg_path.write_text(json.dumps(cfg))
        t0 = time.time()
        res_up = SCRATCH / f'parity_{tag}_upstream.json'
        r = subprocess.run([str(py), '-B', '-W', 'ignore', str(ROOT / 'research_reset/scripts/s3_run_upstream.py'), str(cfg_path), str(ws_up), str(CKPT),
                            str(steps), str(accum), str(bs), str(res_up), str(gc)], capture_output=True, text=True, cwd=ROOT, env=dict(os.environ))
        (OUT / f'upstream_{tag}.log').write_text(r.stdout[-20000:] + '\n--- stderr ---\n' + r.stderr[-20000:])
        t_up = time.time() - t0
        if r.returncode != 0:
            report['runs'][tag] = {'error': 'upstream run failed', 'tail': r.stderr[-1500:]}
            print(tag, 'UPSTREAM FAILED\n', r.stderr[-1500:])
            continue
        up = json.loads(res_up.read_text())
        # ------------------------------------------------------------------ port (same process, one thread)
        import torch
        if dev == 'cpu':
            torch.set_num_threads(1)
        from research_reset.training import trainer as TR
        pcfg = {'data': cfg['data'], 'model': {'num_tokens_range': cfg['model']['num_tokens_range']}, 'optimizer': cfg['optimizer'],
                'lr_scheduler': cfg['lr_scheduler'], 'loss': cfg['loss'], 'low_resolution_training_steps': 0,
                'research': {'init_checkpoint': str(CKPT), 'variant': 'baseline', 'batch_size_forward': bs, 'gradient_accumulation_steps': accum, 'seed': 0,
                             'ema': True, 'gradient_checkpointing': bool(gc)}}
        losses, sums = [], []
        orig_cl = TR.compute_loss

        def cl(*a, **k):
            l, lg = orig_cl(*a, **k); losses.append(float(l.detach())); return l, lg
        TR.compute_loss = cl
        t1 = time.time()
        tr = TR.Trainer(pcfg, ws_pt, dev)
        og = tr.data.get

        def get():
            b = og(); sums.append(float(b['image'].double().sum())); return b
        tr.data.get = get
        for _ in range(steps):
            tr.train_step()
        t_pt = time.time() - t1
        TR.compute_loss = orig_cl
        # ------------------------------------------------------------------ compare
        ck = sorted((ws_up / 'checkpoint').glob('*.pt'))
        names = [p.name for p in ck]
        final = next((p for p in ck if p.stem in ('final', f'{steps - 1:08d}') and 'optimizer' not in p.stem and 'ema' not in p.stem), None)
        sd_up = torch.load(final, map_location='cpu', weights_only=True)['model'] if final else None
        ema_p = next((p for p in ck if 'ema' in p.stem), None)
        info = {'upstream_files': names, 'seconds': {'upstream_subprocess_incl_import': round(t_up, 1), 'port_incl_init': round(t_pt, 1)},
                'data_batch_sums_equal': bool(np.allclose(up['batch_image_sums'], sums, rtol=0, atol=0)), 'n_batches': [len(up['batch_image_sums']), len(sums)],
                'micro_batch_loss_upstream': up['losses'], 'micro_batch_loss_port': losses,
                'micro_batch_loss_max_abs_diff': float(np.max(np.abs(np.array(up['losses']) - np.array(losses)))) if len(losses) == len(up['losses']) else None}
        if sd_up is not None:
            sd_pt = {k: v.cpu() for k, v in tr.model.state_dict().items()}
            diffs = {k: float((sd_pt[k].float() - sd_up[k].float()).abs().max()) for k in sd_pt if k in sd_up}
            worst = sorted(diffs.items(), key=lambda kv: -kv[1])[:3]
            moved = {k: float((sd_pt[k].float() - torch.load(CKPT, map_location='cpu', weights_only=True)['model'][k].float()).abs().max()) for k in list(sd_pt)[:0]}
            init = torch.load(CKPT, map_location='cpu', weights_only=True)['model']
            n_changed_up = sum(1 for k in sd_up if not torch.equal(sd_up[k].float(), init[k].float()))
            n_changed_pt = sum(1 for k in sd_pt if not torch.equal(sd_pt[k].float(), init[k].float()))
            info['params'] = {'n_tensors': len(diffs), 'max_abs_diff': max(diffs.values()), 'worst3': worst, 'tensors_changed_vs_init': {'upstream': n_changed_up, 'port': n_changed_pt},
                              'backbone_changed_upstream': any('.backbone.' in k and not torch.equal(sd_up[k].float(), init[k].float()) for k in sd_up),
                              'backbone_changed_port': any('.backbone.' in k and not torch.equal(sd_pt[k].float(), init[k].float()) for k in sd_pt),
                              'max_abs_update_head': float(max((sd_up[k].float() - init[k].float()).abs().max() for k in sd_up if 'encoder' not in k and 'backbone' not in k))}
        if ema_p is not None:
            e_up = torch.load(ema_p, map_location='cpu', weights_only=True)['model']
            e_pt = {k: v.cpu() for k, v in tr.ema.module.state_dict().items()}
            ed = {k: float((e_pt[k].float() - e_up[k].float()).abs().max()) for k in e_pt if k in e_up}
            info['ema'] = {'n_tensors': len(ed), 'max_abs_diff': max(ed.values()) if ed else None}
        op = next((p for p in ck if p.stem.endswith('optimizer')), None)
        if op is not None:
            o_up = torch.load(op, map_location='cpu', weights_only=True)
            o_pt = tr.optimizer.state_dict()
            md = 0.0; n = 0
            for i, st in o_up['optimizer']['state'].items():
                for key in ('exp_avg', 'exp_avg_sq'):
                    md = max(md, float((st[key].float() - o_pt['state'][i][key].float()).abs().max())); n += 1
            info['optimizer_state'] = {'n_tensors': n, 'max_abs_diff': md, 'upstream_scheduler_last_epoch': o_up['lr_scheduler'].get('last_epoch', o_up['lr_scheduler'].get('_schedulers', [{}])[0].get('last_epoch')),
                                       'port_scheduler_last_epoch': tr.scheduler.state_dict().get('last_epoch')}
        report['runs'][tag] = info
        print(tag, json.dumps({k: info[k] for k in ('data_batch_sums_equal', 'micro_batch_loss_upstream', 'micro_batch_loss_port', 'micro_batch_loss_max_abs_diff')}))
        if 'params' in info:
            print('   params max |diff|', info['params']['max_abs_diff'], 'changed', info['params']['tensors_changed_vs_init'], 'backbone changed', info['params']['backbone_changed_upstream'])
        if 'ema' in info:
            print('   ema max |diff|', info['ema']['max_abs_diff'], '| optimizer-state', info.get('optimizer_state'))
        del tr
    (OUT / ('parity_results.json' if dev == 'cpu' else f'parity_results_{dev}.json')).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
