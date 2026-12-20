"""Session 3 cost model: GPU-hours, storage and money for the planned experiments, built from MEASURED quantities plus explicit,
labelled scenario assumptions.  No GPU was available, so GPU step times are NOT measured; this script brackets them:

  measured (this session, MacBook M5)  : exact forward FLOPs of MoGe-2 ViT-B/L (torch FlopCounterMode), MPS model-only fwd+bwd time,
                                         MPS+CPU-loss step time and the loss share, upstream threaded loader throughput, checkpoint sizes
  hard upper bound on time             : the MacBook's measured img/s (any RTX 3090/4080/A100 is faster; this is not an estimate of them)
  scenario models (ASSUMPTIONS)        : achieved fraction of vendor peak for encoder (bf16) and decoder (fp32/TF32), and a multiplier m = total step time /
                                         model fwd+bwd time that covers the upstream loss, data and optimiser; m = 1.5 / 3 / 8
  Stage-0 of STAGED_PILOT.md replaces the scenario column by measurements (<= 5 GPU-h).
usage: s3_cost_model.py     -> experiments/S3_cost_model/cost_model.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'research_reset/experiments'
OUT = EXP / 'S3_cost_model'

# vendor dense peak TFLOP/s [K, recalled from public specifications, not measured]: bf16 tensor (fp32 accumulate), TF32 tensor
GPUS = {'RTX 3090 (24 GB)': {'bf16': 71.0, 'tf32': 35.6, 'usd_h': None},
        'RTX 4080 (16 GB)': {'bf16': 97.5, 'tf32': 48.7, 'usd_h': None},
        'A100 40GB (cloud, reference only)': {'bf16': 312.0, 'tf32': 156.0, 'usd_h': 1.99}}     # Lambda on-demand list price for 1x A100 PCIe 40 GB read from lambda.ai/pricing on 2026-12-19 (availability not checked, excl. tax)
SCEN = {'optimistic': {'mfu_enc': 0.45, 'mfu_dec': 0.30, 'm': 1.5},
        'central': {'mfu_enc': 0.30, 'mfu_dec': 0.20, 'm': 3.0},
        'pessimistic': {'mfu_enc': 0.15, 'mfu_dec': 0.10, 'm': 8.0}}
ARCH = {'vitb': {'P_enc': 86.58e6, 'L': 12, 'd': 768}, 'vitl': {'P_enc': 304.37e6, 'L': 24, 'd': 1024}}
ENC_BWD = {'frozen': 0.0, 'last4': 2.0 * 4 / 12, 'last4_vitl': 2.0 * 4 / 24, 'full': 2.0}
TOK_W = {1200: 0.25, 2400: 0.5, 3600: 0.25}        # uniform token sampling in [1200, 3600] approximated by three points


def flops(arch, nt, fl):
    a = ARCH[arch]
    f_total = fl[{'vitb': 'moge2_vitb', 'vitl': 'moge2_vitl'}[arch]]['fwd_gflops'][str(nt)] * 1e9
    f_enc = 2 * a['P_enc'] * nt + 4 * a['L'] * nt ** 2 * a['d']
    return f_enc, f_total - f_enc


def t_model(arch, mode, gpu, sc, fl):
    """Seconds per image for model forward+backward only (encoder bf16 + decoder TF32), averaged over the token distribution."""
    g, s = GPUS[gpu], SCEN[sc]
    key = 'last4_vitl' if (mode == 'last4' and arch == 'vitl') else mode
    tot = 0.0
    for nt, w in TOK_W.items():
        f_enc, f_dec = flops(arch, nt, fl)
        t = f_enc * (1 + ENC_BWD[key]) / (g['bf16'] * 1e12 * s['mfu_enc']) + 3 * f_dec / (g['tf32'] * 1e12 * s['mfu_dec'])
        tot += w * t
    return tot


def run_hours(arch, mode, gpu, sc, fl, steps, batch, arm):
    s = SCEN[sc]
    tm = t_model(arch, mode, gpu, sc, fl)
    per_img = {'B1': s['m'] * tm, 'B1x': 2 * s['m'] * tm, 'E': s['m'] * tm + tm}[arm]       # E: second view needs fwd+bwd but no supervised loss
    return steps * batch * per_img / 3600.0


def main(argc: int, *argv: str) -> int:
    fl = json.loads((EXP / 'S3_engineering/flops_vitb_vitl.json').read_text())
    mps = json.loads((EXP / 'S3_engineering/mps_results.json').read_text())['results']['throughput_memory']
    mo = json.loads((EXP / 'S3_engineering/flops_modelonly_mps.json').read_text())
    loader = json.loads((EXP / 'S3_engineering/loader_throughput.json').read_text())
    res = {'assumptions': {'gpu_peaks_TFLOPs_vendor_recalled': GPUS, 'scenarios': SCEN, 'token_weights': TOK_W,
                           'note': 'scenario numbers are assumptions, not measurements; GPU step times were not measured this session'}, 'measured': {}}
    # ---- measured anchors
    cells = {(g['mode'], g['tokens']): g for g in mps['train_grid'] if 'error' not in g}
    res['measured']['mps_step'] = {f'{m}_{t}': {'step_s': c['step_s_median'], 'phase_s': c['phase_s_median'], 'loss_share': c['phase_s_median']['loss'] / c['step_s_median']} for (m, t), c in cells.items()}
    res['measured']['mps_model_only_s_per_2img'] = {f"{r['mode']}_{r['tokens']}": r['model_only_fwd_bwd_s_median'] for r in mo if 'mode' in r}
    res['measured']['loader_samples_per_s_8_workers_M5'] = loader['samples_per_s']
    res['measured']['ratio_total_over_model_only_on_mps_cpu_loss'] = {k: cells[(k.rsplit('_', 1)[0], int(k.rsplit('_', 1)[1]))]['step_s_median'] / v
                                                                       for k, v in res['measured']['mps_model_only_s_per_2img'].items() if (k.rsplit('_', 1)[0], int(k.rsplit('_', 1)[1])) in cells}
    # ---- experiments
    E = {
        'baseline_finetune_B1_ViT-B_last4_5k_x16': dict(arch='vitb', mode='last4', steps=5000, batch=16, runs=[('B1', 1)]),
        'baseline_finetune_B1_ViT-B_last4_10k_x32 (P1 recipe)': dict(arch='vitb', mode='last4', steps=10000, batch=32, runs=[('B1', 1)]),
        'E-test (8 runs: B1, B1x, E w=0.1, E w=1.0, 2 seeds), ViT-B last4, 5k x16': dict(arch='vitb', mode='last4', steps=5000, batch=16, runs=[('B1', 2), ('B1x', 2), ('E', 4)]),
        'param-matched architecture test (candidate, matched control, B1) x 2 seeds, ViT-B last4+new modules, 10k x32': dict(arch='vitb', mode='last4', steps=10000, batch=32, runs=[('B1', 6)]),
        'intermediate: ViT-L last4, 20k x16, candidate vs B1 x 2 seeds': dict(arch='vitl', mode='last4', steps=20000, batch=16, runs=[('B1', 4)]),
        'larger: ViT-L last4, 10k x256 (MetricAnything-style batch), candidate vs B1 x 2 seeds': dict(arch='vitl', mode='last4', steps=10000, batch=256, runs=[('B1', 4)]),
    }
    table = {}
    for name, e in E.items():
        table[name] = {}
        for gpu in GPUS:
            table[name][gpu] = {}
            for sc in SCEN:
                h = sum(n * run_hours(e['arch'], e['mode'], gpu, sc, fl, e['steps'], e['batch'], arm) for arm, n in e['runs'])
                table[name][gpu][sc] = round(h, 1)
    res['training_gpu_hours'] = table
    # ---- throughput table (supervised B1 images/s) and E-test fit
    thr = {}
    for arch, mode in (('vitb', 'frozen'), ('vitb', 'last4'), ('vitb', 'full'), ('vitl', 'last4')):
        for gpu in GPUS:
            for sc in SCEN:
                thr.setdefault(f'{arch}_{mode}', {}).setdefault(gpu, {})[sc] = round(1.0 / (SCEN[sc]['m'] * t_model(arch, mode, gpu, sc, fl)), 2)
    res['assumed_B1_images_per_s'] = thr
    BUDGET = 30.0
    fit = {}
    variants = {'E-test as proposed (8 runs x 5k x 16)': (5000, 16, [('B1', 2), ('B1x', 2), ('E', 4)]),
                'E-lite (B1, B1x, E w=0.1; 2 seeds = 6 runs; 3k x 16)': (3000, 16, [('B1', 2), ('B1x', 2), ('E', 2)]),
                'E-short (8 runs x 2k x 16)': (2000, 16, [('B1', 2), ('B1x', 2), ('E', 4)])}
    for vn, (steps, batch, runs) in variants.items():
        fit[vn] = {}
        for gpu in GPUS:
            fit[vn][gpu] = {}
            for sc in SCEN:
                h = sum(n * run_hours('vitb', 'last4', gpu, sc, fl, steps, batch, arm) for arm, n in runs)
                fit[vn][gpu][sc] = {'gpu_hours': round(h, 1), 'fits_30h': h <= BUDGET, 'usd': (round(h * GPUS[gpu]['usd_h'], 0) if GPUS[gpu]['usd_h'] else None)}
    base_h = sum(n * run_hours('vitb', 'last4', 'RTX 3090 (24 GB)', 'central', fl, 1000, 16, arm) for arm, n in [('B1', 2), ('B1x', 2), ('E', 4)])
    res['E_test_budget_check'] = {'budget_gpu_hours': BUDGET, 'variants': fit,
                                  'max_steps_for_8_run_test_within_budget': {gpu: {sc: int(BUDGET / (sum(n * run_hours('vitb', 'last4', gpu, sc, fl, 1000, 16, arm) for arm, n in [('B1', 2), ('B1x', 2), ('E', 4)]) / 1000)) for sc in SCEN} for gpu in GPUS}}
    # ---- evaluation
    ev = {}
    n_img, zooms, ckpts = 6000, 3, 9
    for gpu in GPUS:
        ev[gpu] = {}
        for sc in SCEN:
            f = flops('vitb', 1800, {'moge2_vitb': {'fwd_gflops': {'1800': (fl['moge2_vitb']['fwd_gflops']['1200'] + fl['moge2_vitb']['fwd_gflops']['2400']) / 2}}})
            t = (f[0] + f[1]) / (GPUS[gpu]['bf16'] * 1e12 * SCEN[sc]['mfu_enc']) * (SCEN[sc]['m'] / 3.0 + 1.0) / 2     # fwd only; modest overhead for focal/shift solve and metrics
            ev[gpu][sc] = round(n_img * zooms * ckpts * t / 3600, 2)
    res['evaluation_gpu_hours_ViT-B_6000img_x3zoom_x9ckpt'] = ev
    # ---- storage
    res['storage_gb'] = {'ViT-B training checkpoint (model + AdamW + EMA)': 0.94, 'ViT-B model only': 0.42, 'ViT-L model only': 1.32, 'ViT-L training checkpoint (est. x3.2)': 3.0,
                         'per ViT-B run (rolling latest + final model + final EMA)': 0.94 + 0.42 + 0.42,
                         'E-test, 8 runs': round(8 * (0.94 + 0.84), 1)}
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / 'cost_model.json').write_text(json.dumps(res, indent=1))
    for name, d in table.items():
        print(name)
        for gpu, sc in d.items():
            print('   ', gpu, sc)
    print('eval', ev)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
