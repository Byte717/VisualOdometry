"""TartanAir (CMU, BSD-3-Clause per the Hugging Face dataset card): per-(environment, level, modality) zips of 3-11 GB on Hugging Face; members are read
with range requests.  Depth = planar z in metres (float16-quantised), sky = 16128 m sentinel -> +inf; pinhole fx = fy = 320, centred principal point."""
from __future__ import annotations

import json
from typing import List

from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item
from research_reset.training import real_adapters as RA

HF = 'https://huggingface.co/datasets/theairlabcmu/tartanair/resolve/main/{env}/{level}/{kind}.zip'
API = 'https://huggingface.co/api/datasets/theairlabcmu/tartanair'
IMG = '{env}/{level}/{traj}/image_left/{f:06d}_left.png'
DEP = '{env}/{level}/{traj}/depth_left/{f:06d}_left_depth.npy'


class TartanAir(Dataset):
    name = 'TartanAir'
    licence = 'BSD-3-Clause (Hugging Face dataset card)'
    licence_ref = 'https://huggingface.co/datasets/theairlabcmu/tartanair'

    def _envs(self):
        p = self.raw / 'tartanair' / 'envs.json'
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            data = json.loads(self.store.get_bytes(API, note='tartanair file list'))
            envs = sorted({s['rfilename'].split('/')[0] for s in data['siblings'] if '/' in s['rfilename']})
            p.write_text(json.dumps(envs))
        return json.loads(p.read_text())

    def _dir(self, env, level, kind):
        """Cached member listing of one remote zip (the central directory costs 2-5 MB; fetched once)."""
        p = self.raw / 'tartanair' / 'dirs' / f'{env}_{level}_{kind}.json'
        if p.exists():
            return json.loads(p.read_text())
        z = net.RemoteZip(self.store, HF.format(env=env, level=level, kind=kind))
        names = [n for n in z.names() if n.endswith(('.png', '.npy'))]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(names))
        return names

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        per_group = 3 if mode == 'sample' else 100
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        envs = self._envs()
        combos = [(e, lv) for e in envs for lv in ('Easy', 'Hard')]
        if mode == 'sample':
            combos = [(e, 'Easy') for e in ('abandonedfactory', 'neighborhood')]
        # spread over (env, level): one trajectory per combo first, then more
        chosen = []
        n_traj = {}
        order = net.deterministic_pick(combos, lambda c: f'{c}', len(combos), f'tartan{seed}')
        need = n_groups
        while len(chosen) < need:
            progressed = False
            for env, lv in order:
                names = self._dir(env, lv, 'image_left')
                trajs = sorted({n.split('/')[2] for n in names})
                k = n_traj.get((env, lv), 0)
                pick = net.deterministic_pick(trajs, lambda t: f'{env}{lv}{t}', len(trajs), f'tartan-traj{seed}')
                if k < len(pick):
                    chosen.append((env, lv, pick[k])); n_traj[(env, lv)] = k + 1; progressed = True
                if len(chosen) >= need:
                    break
            if not progressed:
                break
        groups = []
        for env, lv, tr in chosen:
            names = self._dir(env, lv, 'image_left')
            dn = set(self._dir(env, lv, 'depth_left'))
            fr = sorted(int(n.split('/')[-1][:6]) for n in names if n.split('/')[2] == tr and DEP.format(env=env, level=lv, traj=tr, f=int(n.split('/')[-1][:6])) in dn)
            pick = net.deterministic_pick(fr, lambda f: f'{env}{lv}{tr}{f}', per_group, f'tartan-frames{seed}')
            items = [Item('TartanAir', f'{env}/{lv}/{tr}', f'{f:06d}', {'env': env, 'level': lv, 'traj': tr, 'frame': f}) for f in sorted(pick)]
            groups.append(Group('TartanAir', f'{env}/{lv}/{tr}', items, {'env': env, 'level': lv}))
        return groups

    def fetch(self, group: Group) -> None:
        env, lv = group.info['env'], group.info['level']
        for kind, pat in (('image_left', IMG), ('depth_left', DEP)):
            todo = []
            for it in group.items:
                rel = pat.format(env=env, level=lv, traj=it.info['traj'], f=it.info['frame'])
                if not (self.raw / 'tartanair' / rel).exists():
                    todo.append(rel)
            if not todo:
                continue
            z = net.RemoteZip(self.store, HF.format(env=env, level=lv, kind=kind))
            for rel in todo:
                data = z.read(rel)
                dest = self.raw / 'tartanair' / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + '.part'); tmp.write_bytes(data); tmp.replace(dest)

    def load(self, item: Item):
        i = item.info
        return RA.load_tartanair(self.raw / 'tartanair', i['env'], i['level'], i['traj'], i['frame'])

    def cleanup(self, group):
        import shutil
        for sub in ('image_left', 'depth_left'):
            shutil.rmtree(self.raw / 'tartanair' / group.scene / sub, ignore_errors=True)

    def conventions(self):
        return {'raw_depth': 'planar z in metres (float16-quantised), sky = 16128 m sentinel', 'converted': 'planar z; sky (>= 10,000 m) -> +inf',
                'sky_rule': 'ASSUMPTION: published preprocessing of TartanAir sky is undocumented', 'intrinsics': 'fx = fy = 320, c = (319.5, 239.5) (0-based pixel centres), 640x480'}

    def est_bytes_per_frame(self):
        return 2.15e6
