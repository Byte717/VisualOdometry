import json, sys
from research_reset.vodepth import heal as H
X = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
HYB = f'tied:{X}/VOD-E018_wridge_plan:ps:mlp={X}/VOD-E024_composed_cap/composed.json:wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0'
TB0 = f'tied:{X}/VOD-E014_harness_plan:ps:map={X}/VOD-E020_wf_ps/rank_map.json:wplan={X}/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0'
out = {}
for name, spec in (('HYB221', HYB), ('TB0', TB0)):
    i = H.x_spec_info(spec, 1200, 'unused-manifest', 'cpu')
    c = i['counts']
    out[name] = dict(label=i['spec'].label, role=i['role'], F=c['F'], P=c['P'], tie_lora=c['tie_lora'], vectors=c['vectors'],
                     positions=len(c['positions']), spliced=c['spliced'], keep=i['keep'],
                     sites=len(c['sites']), site_list=[f"{s['block']}.{s['matrix']}" for s in c['sites']],
                     tied_apps=c['tied_applications'])
    for n in (27965440,):
        try:
            out[name][f'r@{n}'] = H.x_adapter_rank(c, None, n)
        except ValueError as e:
            out[name][f'r@{n}'] = f'refused: {str(e)[:90]}'
    out[name]['r0'] = H.x_adapter_rank(c, 0, None)
print(json.dumps(out, indent=1, default=str))
