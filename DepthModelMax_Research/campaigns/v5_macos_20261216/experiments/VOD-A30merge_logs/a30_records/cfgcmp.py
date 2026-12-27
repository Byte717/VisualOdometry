import importlib.util, json, hashlib, sys
import research_reset.vodepth.heal as H
spec = importlib.util.spec_from_file_location('heal_orig', '/private/tmp/claude-502/s/825626827942/scratchpad/a30/orig/heal.py')
O = importlib.util.module_from_spec(spec); sys.modules['heal_orig'] = O; spec.loader.exec_module(O)
cases = [[], ['--trunk-source', 'moge-vitl', '--objective', 'heads', '--mask-weight-max', '1'],
         ['--layout', 'W', '--width-plan', 'p', '--match-trainable', '5'], ['--layout', 'D', '--drops', '3,4', '--rank', '2'],
         ['--whiten', 'on', '--tie-metric', 'ps', '--rank-map', 'rm.json'], ['--resume', '--harness-reads', '--no-probe-reads'],
         ['--layout', 'F9', '--rank', '101', '--init', 'aligned+split', '--whiten', 'on', '--stats-images', '48', '--tie-metric', 'ps',
          '--trunk-source', 'moge-vitl', '--lr', '2e-5', '--updates', '250', '--reads', '0,100,250', '--harness-reads', '--no-probe-reads',
          '--device', 'mps', '--objective', 'heads', '--mask-weight-max', '1']]
for c in cases:
    base = ['run', '--exp-dir', 'x', '--manifest', 'm'] + c
    a = O.core_config(O.build_parser().parse_args(base)); b = H.core_config(H.build_parser().parse_args(base))
    print(c[:4], a == b, hashlib.sha256(json.dumps(a, sort_keys=True, default=str).encode()).hexdigest()[:12],
          hashlib.sha256(json.dumps(b, sort_keys=True, default=str).encode()).hexdigest()[:12])
