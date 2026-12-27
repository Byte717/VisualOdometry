"""GN pilot (one TRAIN frame per invocation, RGB only, teacher outputs only, no GT): per residual state j = 1..24 of
the MoGe-2 ViT-L trunk, (a) the exact gradient of the scale-head output log s w.r.t. every token (block-wise VJP),
(b) forward finite-difference probes of the U-readout log-depth (global mean and mean-removed shape) for Gaussian
perturbations of the patch tokens and of the CLS token.  Two phases to stay under 3 GB RSS: phase 1 (trunk) stores the
perturbed (features, CLS) neck inputs; the backbone is then freed and phase 2 decodes them. CPU fp32, 2 threads."""
import sys; sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2')
from pilot_common import *
import gc, resource
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a5_gn_pilot.jsonl'
rel = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261225
t00 = time.time(); model = load_model(); del model.normal_head; gc.collect()
print('load %.1fs rss %.2f' % (time.time() - t00, cur_rss_gb()), flush=True)
bb = model.encoder.backbone; enc_mod = model.encoder
for p in model.parameters(): p.requires_grad_(False)
gen = torch.Generator().manual_seed(seed)
x = load_rgb(rel); st = trunk_states(model, x); hs = st['hs']
def neck_in(hl):
    bh, bw = st['bh'], st['bw']; maps = {}; cls = None
    for l in st['taps']:
        o = bb.norm(hl[l + 1]); maps[l] = o[:, 1:].permute(0, 2, 1).unflatten(2, (bh, bw)); cls = o[:, 0]
    feat = torch.stack([proj(maps[l]) for proj, l in zip(enc_mod.output_projections, st['taps'])], dim=1).sum(dim=1)
    return feat.clone(), cls.clone()
with torch.no_grad(): base_in = neck_in(hs)
# (a) exact d log s / d h_j, block-wise VJP (one block's graph at a time)
h = hs[24].clone().requires_grad_(True)
y = model.scale_head(bb.norm(h)[:, 0]).squeeze()
g, = torch.autograd.grad(y, h)
rec = dict(frame=rel, seed=seed, n_tok=int(hs[0].shape[1]), grid=[st['bh'], st['bw']], states={})
def keep(j, gj):
    gj = gj[0]
    rec['states'][j] = dict(rms_patch=float(hs[j][0, 1:].pow(2).mean().sqrt()), rms_cls=float(hs[j][0, 0].pow(2).mean().sqrt()),
                            gs_cls=float(gj[0].pow(2).sum()), gs_patch_sum=float(gj[1:].pow(2).sum()),
                            gs_patch_max=float(gj[1:].pow(2).sum(1).max()))
keep(24, g)
for j in range(23, 0, -1):
    hj = hs[j].clone().requires_grad_(True)
    out = bb.blocks[j](hj)
    g, = torch.autograd.grad(out, hj, grad_outputs=g)
    keep(j, g); del hj, out
del g
print('scale VJP done %.0fs rss %.2f' % (time.time() - t00, cur_rss_gb()), flush=True)
# (b) phase 1: perturbed neck inputs
probes = []
def probe(j, cls, eps):
    rms = rec['states'][j]['rms_cls' if cls else 'rms_patch']; sig = eps * rms
    d = torch.zeros_like(hs[j])
    if cls: d[:, 0] = sig * torch.randn(d[:, 0].shape, generator=gen)
    else: d[:, 1:] = sig * torch.randn(d[:, 1:].shape, generator=gen)
    with torch.no_grad(): ni = neck_in(run_from(model, st, j, hs[j] + d))
    probes.append(dict(j=j, cls=cls, eps=eps, sig=sig, ni=ni))
for j in range(1, 25):
    probe(j, False, 1e-2); probe(j, True, 1e-1)
    if j in (6, 18, 24): probe(j, False, 2e-2); probe(j, True, 2e-1)
print('phase 1 done %.0fs rss %.2f' % (time.time() - t00, cur_rss_gb()), flush=True)
del st['hs'], hs, model.encoder.backbone.blocks; gc.collect()
print('backbone freed rss %.2f' % cur_rss_gb(), flush=True)
# phase 2: decode
def readout(ni):
    with torch.no_grad():
        enc = {'features': ni[0], 'cls': ni[1], 'base_h': st['bh'], 'base_w': st['bw'], 'image_hw': st['hw']}
        dec = ma.decode(model, enc); rd = ma.recover_depth(dec['points'], dec['mask'], dec['log_scale'])
    return float(dec['log_scale'][0]), rd['depth'][0], rd['valid'][0], float(rd['focal'][0])
ls0, D0, v0, f0 = readout(base_in); l0 = torch.log(D0.clamp_min(1e-6))
rec['log_scale'] = ls0; rec['valid_frac'] = float(v0.float().mean())
for pr in probes:
    ls1, D1, v1, f1 = readout(pr['ni'])
    m = v0 & v1; dl = (torch.log(D1.clamp_min(1e-6)) - l0)[m].double()
    r = dict(eps=pr['eps'], sig=pr['sig'], dlogs=ls1 - ls0, dglob=float(dl.mean()), shape_mse=float((dl - dl.mean()).pow(2).mean()),
             dfocal=math.log(f1 / f0), valid_frac=float(m.float().mean()))
    key = ('fd_cls' if pr['cls'] else 'fd_patch') + ('_2x' if pr['eps'] in (2e-2, 2e-1) else '')
    rec['states'][pr['j']][key] = r
with open(OUT, 'a') as f: f.write(json.dumps(rec) + '\n')
print('frame done %.0fs rss %.2f max %.2f GB' % (time.time() - t00, cur_rss_gb(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9), flush=True)
