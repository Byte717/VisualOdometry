import sys; sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2')
from pilot_common import *
import resource
t0 = time.time(); model = load_model(); print('load %.1fs cur rss %.2f GB' % (time.time() - t0, cur_rss_gb()), flush=True)
x = load_rgb('ARKitScenes/219cfda16170a0e1.npz', max_area=int(sys.argv[1]) if len(sys.argv) > 1 else 400_000); print('img', tuple(x.shape))
with torch.no_grad():
    t0 = time.time(); st = trunk_states(model, x); print('trunk %.1fs' % (time.time() - t0), flush=True)
    t0 = time.time(); o = head_out(model, st, st['hs']); print('head %.1fs' % (time.time() - t0), o['log_scale'], o['shift'], o['focal'], flush=True)
    ref = ma.encode_layers(model, x, 1200)
    print('feat match', float((ref['features'] - o['feat']).abs().max()), 'cls match', float((ref['cls'] - o['cls']).abs().max()))
    print('residual rms per state (patch, cls):', [(round(float(h[:, 1:].pow(2).mean().sqrt()), 2), round(float(h[:, 0].pow(2).mean().sqrt()), 2)) for h in st['hs']])
print('cur rss', cur_rss_gb(), 'maxrss GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
