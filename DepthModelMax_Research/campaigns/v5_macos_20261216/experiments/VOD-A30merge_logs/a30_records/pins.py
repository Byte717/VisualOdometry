import importlib.util, json, hashlib, sys
from collections import Counter
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth/tests')
import torch
import research_reset.vodepth.heal as H
import test_heal as TH
spec_ = importlib.util.spec_from_file_location('heal_orig', '/private/tmp/claude-502/s/825626827942/scratchpad/a30/orig/heal.py')
O = importlib.util.module_from_spec(spec_); sys.modules['heal_orig'] = O; spec_.loader.exec_module(O)
CPU = torch.device('cpu')
res = {}
for M, tag in ((O, 'orig'), (H, 'new')):
    out = {}
    for layout, kw in (('F9', {}), ('F8', {}), ('T24', {}), ('T22', dict(drops=(2, 3))), ('D', dict(drops=(2, 3)))):
        base = TH.tiny_vit()
        if layout == 'D':
            sp = M.make_pruned_spec(TH.DEPTH, [3, 2], 2)
            st, te, info = M.build_pruned_models(base, sp, CPU, seed=0)
        else:
            sp = M.make_spec(layout, TH.DEPTH, 4, 'aligned+split', **kw)
            st, te, info = M.build_models(base, sp, CPU)
        kinds = M.param_kinds(st)
        cnt = Counter()
        for n, p in st.named_parameters():
            cnt[kinds[n]] += p.numel()
        out[layout] = dict(kinds=dict(sorted(cnt.items())), tied=M.tied_positions(st),
                           exp=M.expected_trainable_spec(sp, TH.DIM, 4 * TH.DIM), trainable=info['trainable'],
                           names=hashlib.sha256('\n'.join(sorted(kinds.items()).__repr__()).encode()).hexdigest()[:16])
    cfgs = {}
    for c in ([], ['--layout', 'W', '--width-plan', 'p', '--match-trainable', '5'], ['--layout', 'D', '--drops', '3,4'],
              ['--trunk-source', 'moge-vitl', '--objective', 'heads', '--mask-weight-max', '1']):
        a = M.build_parser().parse_args(['run', '--exp-dir', 'x', '--manifest', 'm'] + c)
        cfgs[' '.join(c) or 'default'] = hashlib.sha256(json.dumps(M.core_config(a), sort_keys=True, default=str).encode()).hexdigest()
    out['cfg'] = cfgs
    res[tag] = out
print(json.dumps(res['orig'], indent=0))
print('IDENTICAL', res['orig'] == res['new'])
