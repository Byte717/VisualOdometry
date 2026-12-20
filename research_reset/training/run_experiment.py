"""Controlled experiment runner (E1: B0 / B1 / B1x / E arms, fixed seeds) with budget enforcement, checkpoint-resume, intermediate evaluation,
early termination, live status and resource monitoring.  Nothing here starts without an explicit spending cap (`max_usd` and/or `max_hours`).

    python -m research_reset.training.run_experiment config=configs/experiment_E1.json data_root=<prepared> out=<run dir> device=cuda \
        preflight=<preflight_report.json> max_usd=60 usd_per_hour=1.99 [tier=auto|full|lite|short] [max_hours=H] [plan_only=1]

Outputs under `out/`: plan.json (written before any training), status.json (heartbeat), events.log, resources.jsonl, budget.json (cumulative across restarts),
arms/<arm>_s<seed>/{metrics.jsonl, evals/*.json, checkpoints/, final_model.pt, done.json}, gate_report.{json,md}.  SIGTERM/SIGINT trigger a checkpoint and a
clean exit (spot preemption, `stop.sh`).  Re-running the same command resumes: finished arms are skipped, an interrupted arm resumes from its newest checkpoint,
and the spending cap applies to the CUMULATIVE runtime of all invocations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_reset.training import compat  # noqa: E402

UPSTREAM = json.loads((ROOT / 'research_reset/configs/upstream_moge2_train_v2.json').read_text())
STOP = {'flag': False, 'why': ''}


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class Log:
    def __init__(self, out: Path):
        self.p = out / 'events.log'

    def __call__(self, *m):
        line = f'{now()} ' + ' '.join(str(x) for x in m)
        print(line, flush=True)
        with open(self.p, 'a') as f:
            f.write(line + '\n')


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------------------------ configuration
def load_data_config(data_root: Path) -> dict:
    cfg = json.loads((Path(data_root) / 'manifests' / 'data_config.json').read_text())
    cfg = json.loads(json.dumps(cfg).replace('${DATA_ROOT}', str(Path(data_root) / 'prepared')))
    for d in cfg['datasets']:                         # arms train on the TRAIN scenes only; dev scenes never enter training
        assert d['index'] == '.index.train.txt', d
    return cfg


def primary_checkpoint(exp, args):
    # The legacy shell wrappers always supply a ViT-B path. Never interpret it as L.
    if exp.get('backbone') == 'vitl':
        from research_reset.models.moge_adapter import CHECKPOINTS
        return str(os.environ.get('RR_CKPT_VITL') or CHECKPOINTS['moge2_vitl'])
    return args.get('ckpt') or os.environ.get('RR_CKPT_VITB') or str(ROOT / 'DepthModelMax_Research/models/v4_a1/pretrained/model.pt')


def lr_schedule(steps: int, warmup: int) -> dict:
    expr = f'Min(1.0, (epoch + 1) / {warmup}) * 0.5 * (1 + cos(pi * Min(1.0, epoch / {steps})))'
    return {'type': 'LambdaLR', 'params': {'lr_lambda': [expr, expr]}}


def build_cfg(exp: dict, arm: str, seed: int, steps: int, data_cfg: dict, ckpt: str, forward_batch: int, accum: int, gc: bool, precision: str,
              data_mode: Optional[str] = None) -> dict:
    tr = exp['training']
    opt = copy.deepcopy(UPSTREAM['optimizer'])
    opt['params'][0]['lr'] = tr['lr_head']
    opt['params'][1]['lr'] = tr['lr_backbone']
    research = {'init_checkpoint': ckpt, 'variant': 'baseline', 'batch_size_forward': forward_batch, 'gradient_accumulation_steps': accum, 'seed': seed, 'ema': tr['ema'],
                'gradient_checkpointing': gc, 'precision': precision, 'freeze': tr['freeze'], **exp['arms'][arm].get('research', {})}
    if data_mode:
        research['data_mode'] = data_mode
    assert forward_batch * accum == tr['global_batch'], (forward_batch, accum, tr['global_batch'])
    if 'area_range' in tr:                              # CPU smoke configs only; the published area range is the default
        data_cfg = {**data_cfg, 'area_range': tr['area_range']}
    loss = copy.deepcopy(UPSTREAM['loss'])
    if 'distribution_weight' in research:
        loss['distribution_weight'] = research['distribution_weight']
    tokens = [n * research.get('token_factor', 1) for n in tr['num_tokens_range']]
    return {'data': data_cfg, 'model': {'num_tokens_range': tokens}, 'optimizer': opt,
            'lr_scheduler': lr_schedule(steps, min(tr['warmup_steps'], max(1, steps // 10))), 'loss': loss,
            'low_resolution_training_steps': tr['low_resolution_training_steps'], 'research': research}


# ------------------------------------------------------------------------------------------------------------------ planning / budget
class Budget:
    """Cumulative runtime across restarts (budget.json); the cap is hours or USD/rate, whichever is smaller."""

    def __init__(self, out: Path, max_hours: float, max_usd: float, usd_per_hour: float):
        self.path = out / 'budget.json'
        self.prev_s = json.loads(self.path.read_text())['elapsed_s'] if self.path.exists() else 0.0
        self.t0 = time.time()
        self.rate = usd_per_hour
        self.cap_hours = min(max_hours if max_hours > 0 else 1e9, (max_usd / usd_per_hour) if (usd_per_hour > 0 and max_usd > 0) else 1e9)

    def elapsed_h(self) -> float:
        return (self.prev_s + time.time() - self.t0) / 3600

    def usd(self) -> float:
        return self.elapsed_h() * self.rate

    def exceeded(self) -> bool:
        return self.elapsed_h() >= self.cap_hours

    def persist(self) -> None:
        atomic_json(self.path, {'elapsed_s': self.elapsed_h() * 3600, 'cap_hours': self.cap_hours, 'rate_usd_per_hour': self.rate, 'updated': now()})


def plan_runs(exp: dict, tier: str, pf: dict, budget_h: float, reserve: float) -> dict:
    t = exp['tiers'][tier]
    step_s = pf['throughput']['step_s']
    key = lambda a: 'B1' if a == 'B1' else 'B1x' if a == 'B1x' else 'E'
    eval_s = pf.get('eval_s', 60.0)
    runs = []
    for seed in exp['seeds']:
        for arm in t['arms']:
            steps = t['steps']
            if exp.get('architecture_v1'):
                match = exp['arms'][arm].get('time_match')
                if match:
                    steps = max(1, round(steps * step_s[match] / step_s['B1']))
                seconds = step_s['B1' if match else arm]
            else:
                seconds = step_s[key(arm)]
            n_eval = math.ceil(steps / t['eval_every']) + 1
            hours = (steps * seconds + n_eval * eval_s + 30) / 3600
            runs.append({'arm': arm, 'seed': seed, 'steps': steps, 'hours': round(hours, 3)})
    total = sum(r['hours'] for r in runs) + eval_s * 2 / 3600                # + B0 evaluation
    return {'tier': tier, 'runs': runs, 'projected_hours': round(total, 2), 'budget_hours': round(budget_h * (1 - reserve), 2), 'fits': total <= budget_h * (1 - reserve)}


def choose_tier(exp: dict, pf: dict, budget_h: float, reserve: float, want: str) -> dict:
    if want != 'auto':
        return plan_runs(exp, want, pf, budget_h, reserve)
    tiers = exp['tiers'] if exp.get('architecture_v1') else ('full', 'lite', 'short')
    plans = [plan_runs(exp, t, pf, budget_h, reserve) for t in tiers]
    for p in plans:
        if p['fits']:
            return p
    return {**plans[-1], 'fits': False}


# ------------------------------------------------------------------------------------------------------------------ one arm
def run_arm(exp, arm, seed, steps, tier_cfg, args, budget: Budget, log: Log, status: dict, b1_curve: Dict, pf: dict) -> str:
    from research_reset.evaluation import dev_eval
    from research_reset.training.trainer import Trainer
    out = Path(args['out']) / 'arms' / f'{arm}_s{seed}'
    done = out / 'done.json'
    if done.exists():
        st = json.loads(done.read_text())['state']
        log(f'[skip] {arm} s{seed}: already {st}')
        return st
    out.mkdir(parents=True, exist_ok=True)
    tp = pf['throughput']
    cfg = build_cfg(exp, arm, seed, steps, args['data_cfg'], args['ckpt'], tp['forward_batch'], tp['accum'], tp['gradient_checkpointing'],
                    tp['precision'] if args['device'].startswith('cuda') else 'fp32', args.get('data_mode'))
    tr = Trainer(cfg, out, args['device'])
    resumed = tr.resume() if (out / 'checkpoints' / 'latest.txt').exists() else False
    log(f'[arm] {arm} seed {seed}: steps {steps}, resumed={resumed} at step {tr.step}, data_mode={tr.data_mode}, batch {tp["forward_batch"]}x{tp["accum"]}, gc={tp["gradient_checkpointing"]}')
    losses, first_losses, bad_streak, state = deque(maxlen=50), [], 0, 'completed'
    ev_dir = out / 'evals'
    ev_dir.mkdir(exist_ok=True)
    et, bud = exp['early_termination'], exp['budget']
    curve = {int(p.stem.split('_')[1]): json.loads(p.read_text())['summary']['by_zoom'].get('1.0', {}).get('abs_rel_U_composite') for p in ev_dir.glob('step_*.json')}

    def do_eval(tag: int):
        t0 = time.time()
        tokens = exp['eval']['tokens'] * cfg['research'].get('token_factor', 1)
        ev = dev_eval.evaluate(tr.model, Path(args['data_root']) / 'prepared', args['eval_datasets'], exp['eval']['n_per_dataset'], tuple(exp['eval']['zooms']), tokens,
                               args['device'], exp['eval']['max_area'], use_fp16=False, exclude_groups=exp['eval'].get('exclude_groups', ()))
        ev['seconds'], ev['step'] = time.time() - t0, tag
        atomic_json(ev_dir / f'step_{tag:06d}.json', ev)
        s = ev['summary']
        z1 = s['by_zoom'].get('1.0', {}).get('abs_rel_U_composite')
        curve[tag] = z1
        log(f'[eval] {arm} s{seed} step {tag}: U composite (zoom 1) {z1}, mean over zooms {s["abs_rel_U_composite_mean_over_zooms"]}, failures {s["n_errors"]}, {ev["seconds"]:.0f} s')
        return z1

    try:
        if tr.step == 0 and not (ev_dir / 'step_000000.json').exists():
            do_eval(0)
        while tr.step < steps:
            if STOP['flag'] or budget.exceeded():
                state = 'stopped:' + (STOP['why'] if STOP['flag'] else 'budget')
                STOP.update(flag=True, why=state.split(':')[1])
                break
            logs = tr.train_step()
            l = logs['train/loss']
            if not math.isfinite(l) or logs.get('train/skipped_nonfinite'):
                bad_streak += 1
                if bad_streak >= et['nonfinite_steps_abort']:
                    state = 'aborted:nonfinite'; break
            else:
                bad_streak = 0
                losses.append(l)
                if len(first_losses) < 50:
                    first_losses.append(l)
                elif len(losses) == 50 and np.median(losses) > et['loss_explosion_factor'] * np.median(first_losses):
                    state = 'aborted:loss_explosion'; break
            if tr.step % bud['heartbeat_every_steps'] == 0 or tr.step == steps:
                status.update({'state': 'training', 'arm': arm, 'seed': seed, 'step': tr.step, 'steps': steps, 'loss': l, 'grad_norm': logs['train/grad_norm'], 'step_s': logs['time/step'],
                               'elapsed_h': round(budget.elapsed_h(), 3), 'cost_usd': round(budget.usd(), 2), 'cap_hours': round(budget.cap_hours, 2), 'updated': now()})
                atomic_json(Path(args['out']) / 'status.json', status)
                budget.persist()
            if tr.step % bud['checkpoint_every'] == 0 and tr.step < steps:
                tr.save(f'rolling_{(tr.step // bud["checkpoint_every"]) % bud["keep_rolling"]}.pt')
            ee = tier_cfg['eval_every']
            if ee and tr.step % ee == 0 and tr.step < steps:
                z1 = do_eval(tr.step)
                ref, fut = b1_curve.get(seed, {}).get(tr.step), et['futility']
                if arm in fut['applies_to'] and ref and z1 and tr.step >= fut['after_fraction_of_steps'] * steps and z1 > ref * (1 + fut['arm_worse_than_B1_same_step_by']):
                    state = f'aborted:futility(zoom1 {z1:.4f} vs B1 {ref:.4f})'; break
        if state == 'completed':
            do_eval(steps)
            torch.save({k: v.detach().cpu() for k, v in tr.model.state_dict().items()}, out / 'final_model.pt')
            if arm == 'B1':
                b1_curve[seed] = dict(curve)
        elif state.startswith('stopped'):
            tr.save('stop.pt')                                               # resumable: no done.json
        else:
            tr.save(f'abort_{tr.step:07d}.pt')
        if not state.startswith('stopped'):
            atomic_json(out / 'done.json', {'state': state, 'step': tr.step, 'time': now(), 'curve_zoom1_U': curve, 'resumed': resumed})
            for p in (out / 'checkpoints').glob('rolling_*.pt'):
                if state == 'completed':
                    p.unlink()
        budget.persist()
    finally:
        tr.close()
        del tr
        if args['device'].startswith('cuda'):
            torch.cuda.empty_cache()
    log(f'[arm-done] {arm} s{seed}: {state}')
    return state


def main(argc: int, *argv: str) -> int:
    a = dict(x.split('=', 1) for x in argv[1:] if '=' in x)
    out = Path(a['out']); out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    compat.install()
    exp = json.loads(Path(a['config']).read_text())
    data_root = Path(a['data_root'])
    device = a.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    pf_path = Path(a.get('preflight', out / 'preflight_report.json'))
    if not pf_path.exists():
        log('REFUSING TO START: no preflight report (run deploy/preflight.sh first)'); return 3
    pf = json.loads(pf_path.read_text())
    if exp.get('architecture_v1'):
        digest = hashlib.sha256(Path(a['config']).read_bytes()).hexdigest()[:16]
        if pf.get('config_sha256') != digest or pf.get('device') != device or pf.get('quick'):
            log('Architecture stage requires a matching full preflight'); return 3
        if (out / 'plan.json').exists() and json.loads((out/'plan.json').read_text()).get('config_sha256') != digest:
            log('Use a separate run directory for each architecture stage'); return 3
    if not pf.get('passed') and a.get('allow_failed_preflight') != '1':
        log('REFUSING TO START: preflight did not pass'); return 3
    max_usd, rate, max_hours = float(a.get('max_usd', 0)), float(a.get('usd_per_hour', 0)), float(a.get('max_hours', 0))
    if max_usd <= 0 and max_hours <= 0:
        log('REFUSING TO START: give an explicit spending cap (max_usd=... usd_per_hour=...) or max_hours=...'); return 3
    if max_usd > 0 and rate <= 0:
        log('REFUSING TO START: a dollar cap requires a positive hourly rate'); return 3
    if 'max_hours' in exp['budget']:
        max_hours = min(max_hours if max_hours > 0 else math.inf, exp['budget']['max_hours'])
    budget = Budget(out, max_hours, max_usd, rate)
    remaining_h = budget.cap_hours - budget.elapsed_h()
    plan = choose_tier(exp, pf, budget.cap_hours, exp['budget']['reserve_fraction'], a.get('tier', 'auto'))
    plan['config_sha256'] = pf.get('config_sha256')
    plan['eval'] = exp['eval']
    plan['backbone'] = exp.get('backbone', 'vitb')
    plan.update({'experiment': exp['id'], 'device': device, 'max_usd': max_usd, 'usd_per_hour': rate, 'cap_hours': budget.cap_hours, 'projected_usd': round(plan['projected_hours'] * rate, 2),
                 'preflight_step_s': pf['throughput']['step_s'], 'created': now()})
    plan['plan_sha256'] = hashlib.sha256(json.dumps({k: plan[k] for k in ('tier', 'runs')}, sort_keys=True).encode()).hexdigest()[:16]
    pp = out / 'plan.json'
    existed = pp.exists()
    if existed and a.get('replan') != '1':
        plan = json.loads(pp.read_text())                              # resume the ORIGINAL plan (measured timings differ slightly between invocations)
        log(f'resuming the existing plan {plan["plan_sha256"]} ({plan["tier"]})')
    else:
        atomic_json(pp, plan)
    log(f'PLAN tier={plan["tier"]} runs={len(plan["runs"])} projected {plan["projected_hours"]} h (${plan["projected_usd"]}); cap {plan["cap_hours"]:.2f} h, remaining {remaining_h:.2f} h; fits={plan["fits"]}')
    if not plan['fits'] and a.get('allow_overrun') != '1' and not existed:
        log('REFUSING TO START: even the shortest tier does not fit the cap (raise the cap, or pass tier= with allow_overrun=1; the runner stops at the cap regardless)'); pp.unlink(); return 4
    if a.get('plan_only') == '1':
        return 0 if plan['fits'] else 4
    if remaining_h <= 0:
        log('REFUSING TO START: the cumulative runtime already reached the cap'); return 4
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda sig, fr: STOP.update(flag=True, why=signal.Signals(sig).name))
    from research_reset.training.monitor import ResourceMonitor
    mon = ResourceMonitor(out, 30.0).start()
    ckpt = primary_checkpoint(exp, a)
    data_cfg = load_data_config(data_root)
    names = [d['name'] for d in data_cfg['datasets']]
    args = {'out': str(out), 'data_root': str(data_root), 'device': device, 'ckpt': ckpt, 'data_cfg': data_cfg, 'eval_datasets': names, 'data_mode': a.get('data_mode')}
    status = {'state': 'starting', 'experiment': exp['id'], 'tier': plan['tier'], 'updated': now()}
    atomic_json(out / 'status.json', status)
    b1_curve: Dict = {}
    for p in sorted((out / 'arms').glob('B1_s*/done.json')) if (out / 'arms').exists() else []:
        b1_curve[int(p.parent.name.split('_s')[1])] = {int(k): v for k, v in json.loads(p.read_text()).get('curve_zoom1_U', {}).items()}
    tier_cfg = exp['tiers'][plan['tier']]
    final = 'completed'
    try:
        b0 = out / 'arms' / 'B0' / 'done.json'
        if not b0.exists():
            from research_reset.evaluation import dev_eval
            from research_reset.training.trainer import build_model
            (out / 'arms' / 'B0').mkdir(parents=True, exist_ok=True)
            # B0 is evaluated with the SAME precision path as the trained arms (bf16 encoder on CUDA), otherwise B0-vs-arm differences would include a precision confound
            m, _ = build_model({'research': {'init_checkpoint': ckpt, 'variant': 'baseline', 'precision': pf['throughput']['precision'] if device.startswith('cuda') else 'fp32'}}, device, runtime_features=True)
            ev = dev_eval.evaluate(m, data_root / 'prepared', names, exp['eval']['n_per_dataset'], tuple(exp['eval']['zooms']), exp['eval']['tokens'], device, exp['eval']['max_area'],
                                   exclude_groups=exp['eval'].get('exclude_groups', ()))
            atomic_json(out / 'arms' / 'B0' / 'eval_B0.json', ev)
            atomic_json(b0, {'state': 'completed', 'time': now()})
            log(f'[eval] B0: U composite mean over zooms {ev["summary"]["abs_rel_U_composite_mean_over_zooms"]}')
            del m
        for r in plan['runs']:
            if STOP['flag']:
                final = 'stopped:' + STOP['why']; break
            st = run_arm(exp, r['arm'], r['seed'], r['steps'], tier_cfg, args, budget, log, status, b1_curve, pf)
            if st.startswith('stopped'):
                final = st; break
            if st.startswith('aborted') and r['arm'] != 'B1':
                final = 'completed_with_aborted_arms'
            if st.startswith('aborted') and r['arm'] == 'B1':
                log('B1 control aborted: the experiment cannot be interpreted without it; stopping'); final = 'aborted:control_failed'; break
    except Exception as e:                                         # keep logs and checkpoints; never retry blindly on a paid machine
        import traceback
        log('FATAL', type(e).__name__, str(e)); (out / 'FATAL.txt').write_text(traceback.format_exc()); final = f'fatal:{type(e).__name__}'
    mon.stop()
    budget.persist()
    status.update({'state': final, 'updated': now(), 'elapsed_h': round(budget.elapsed_h(), 3), 'cost_usd': round(budget.usd(), 2)})
    atomic_json(out / 'status.json', status)
    try:
        from research_reset.training import analysis
        if not exp.get('architecture_v1'):
            analysis.write_report(out, exp, plan)
    except Exception as e:
        log('analysis not written:', type(e).__name__, e)
    log(f'END state={final}')
    return 0 if final.startswith('completed') else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
