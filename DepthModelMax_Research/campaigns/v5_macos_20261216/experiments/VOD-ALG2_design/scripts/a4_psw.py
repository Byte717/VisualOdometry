"""N4: PS-tie with sensitivity weights (P -> P_w) on real statistics: DINOv2-L pair (17,18) (1-based) qkv, unaligned,
r = 101 (2r = 202), C from VOD-E020 in48 (fit) and ho48 (held-out) TRAIN frames. mu_a = kappa, mu_b = 1."""
import json, numpy as np, torch
torch.set_num_threads(2)
S = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/alloc/'
zi = torch.load(S + 'VOD-E020_alloc_stats_in48/input_stats.pt', map_location='cpu', weights_only=True, mmap=True)
zh = torch.load(S + 'VOD-E020_alloc_stats_ho48/input_stats.pt', map_location='cpu', weights_only=True, mmap=True)
sd = torch.load('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights/dinov2/dinov2_vitl14_pretrain.pth', map_location='cpu', weights_only=True, mmap=True)
A, B, mat, r = 17, 18, 'qkv', 101
Wa = sd[f'blocks.{A-1}.attn.qkv.weight'].double().numpy(); Wb = sd[f'blocks.{B-1}.attn.qkv.weight'].double().numpy()
def C(z, blk):
    c = z['stats'][blk][mat].double().numpy(); return (c + c.T) / 2
Ca, Cb, Ha, Hb = C(zi, A), C(zi, B), C(zh, A), C(zh, B)
d = Ca.shape[0]
def ridge(c, eps=1e-4): return c + eps * np.trace(c) / d * np.eye(d)
def psd_pow(X, p):
    ev, V = np.linalg.eigh((X + X.T) / 2); ev = np.clip(ev, 1e-300, None); return (V * ev ** p) @ V.T
def build(ka, kb):
    ca, cb = ridge(ka * Ca), ridge(kb * Cb)
    P = ca @ np.linalg.solve(ca + cb, cb); P = (P + P.T) / 2
    Ph, Pmh = psd_pow(P, 0.5), psd_pow(P, -0.5)
    D = Wa - Wb
    U, s, Vt = np.linalg.svd(D @ Ph, full_matrices=False)
    comp = lambda i, j: (U[:, i:j] * s[i:j]) @ Vt[i:j] @ Pmh
    Da, Db = comp(0, r), -comp(r, 2 * r)
    Ws = ((Wa - Da) @ ca + (Wb - Db) @ cb) @ np.linalg.inv(ca + cb)
    return Wa - Ws - Da, Wb - Ws - Db, float((s[2 * r:] ** 2).sum())
def errs(Ea, Eb, ca, cb): return float(np.sum((Ea @ ca) * Ea)), float(np.sum((Eb @ cb) * Eb))
Na = float(np.sum((Wa @ Ca) * Wa)); Nb = float(np.sum((Wb @ Cb) * Wb))
out = dict(pair=f'{A}-{B}', matrix=mat, r=r, Na=Na, Nb=Nb, rows=[])
base = build(1.0, 1.0)
for kappa in (0.25, 0.5, 1.0, 2.0, 4.0, 16.0):
    Ea, Eb, J = build(kappa, 1.0)
    ea_in, eb_in = errs(Ea, Eb, Ca, Cb); ea_ho, eb_ho = errs(Ea, Eb, Ha, Hb)
    pa_in, pb_in = errs(base[0], base[1], Ca, Cb); pa_ho, pb_ho = errs(base[0], base[1], Ha, Hb)
    Jw_w_ho, Jw_p_ho = kappa * ea_ho + eb_ho, kappa * pa_ho + pb_ho
    out['rows'].append(dict(kappa=kappa, rel_a_ho_w=ea_ho / Na, rel_b_ho_w=eb_ho / Nb, rel_a_ho_ps=pa_ho / Na, rel_b_ho_ps=pb_ho / Nb,
                            Jw_ho_psw=Jw_w_ho, Jw_ho_ps=Jw_p_ho, gain_ho=1 - Jw_w_ho / Jw_p_ho,
                            gain_in=1 - (kappa * ea_in + eb_in) / (kappa * pa_in + pb_in)))
json.dump(out, open('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/a4_psw.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
