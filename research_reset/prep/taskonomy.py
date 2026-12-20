"""Taskonomy (Stanford; EULA accepted by the owner, direct public URLs chosen by the owner): per-building, per-modality tars on datasets.epfl.ch.
`rgb` (512x512 PNG), `depth_zbuffer` (16-bit PNG, 1/512 m, PLANAR z, 65535 = invalid), `point_info` (one JSON per view with `field_of_view_rads`).

Tars are not indexed and the member order differs between modalities, so frames are found by intersecting the (point, view) names of a PREFIX of the rgb tar with
a prefix of the depth tar (sized from the building's frame count so that the expected number of matches is ~2x the target), plus the full point_info tar.
Nothing else is read.  The tool never uses `depth_euclidean` (range) and never submits a name or email anywhere."""
from __future__ import annotations

import io
import json
import re
import tarfile
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from research_reset.data import interface as DI
from research_reset.prep import net
from research_reset.prep.common import Dataset, Group, Item

BASE = 'https://datasets.epfl.ch/taskonomy/'


def _name(domain, pv):
    return f'{domain}/point_{pv[0]}_view_{pv[1]}_domain_{domain}'


class Taskonomy(Dataset):
    name = 'Taskonomy'
    licence = 'Taskonomy Dataset EULA (non-commercial research/education; accepted by the owner; direct URLs, no form)'
    licence_ref = 'https://github.com/StanfordVL/taskonomy/blob/master/data/LICENSE'

    def _index(self):
        p = self.raw / 'taskonomy' / 'links.txt'
        if not p.exists():
            self.store.get_file(BASE + 'links.txt', p, note='taskonomy link list')
            self.store.get_file(BASE + 'md5sum.txt', p.with_name('md5sum.txt'), note='taskonomy md5 list')
        links = p.read_text().split()
        return sorted({m.group(1) for l in links for m in [re.match(r'.*/([a-z0-9\-]+)_point_info\.tar$', l)] if m})

    def _md5(self):
        d = {}
        for l in (self.raw / 'taskonomy' / 'md5sum.txt').read_text().splitlines():
            if l.strip():
                a, b = l.split()
                d[b] = a
        return d

    def plan(self, n_frames, mode, seed=0) -> List[Group]:
        blds = self._index()
        per_group = 4 if mode == 'sample' else 80
        n_groups = 2 if mode == 'sample' else max(1, -(-n_frames // per_group))
        cand = net.deterministic_pick(blds, lambda b: b, len(blds), f'taskonomy{seed}')
        groups, i = [], 0
        while len(groups) < (n_groups if mode == 'pilot' else 12) and i < len(cand):
            b = cand[i]; i += 1
            sz = {d: self.store.size_of(f'{BASE}{b}_{d}.tar') for d in ('rgb', 'depth_zbuffer', 'point_info')}
            # prefer moderate buildings (cost per matched frame grows with the archive size); sample mode: the smallest few
            if mode == 'pilot' and sz['rgb'] > 3.0e9:
                continue
            groups.append(Group('Taskonomy', b, [], {'sizes': sz, 'per_group': per_group}))
        if mode == 'sample':
            groups = sorted(groups, key=lambda g: g.info['sizes']['rgb'])[:n_groups]
        return groups

    def fetch(self, group: Group) -> None:
        b, sz, K = group.scene, group.info['sizes'], group.info['per_group']
        d = self.raw / 'taskonomy' / b
        done = d / 'frames.json'
        if done.exists():
            group.items = [Item('Taskonomy', b, f, {'pv': pv, 'fov': fov}) for f, pv, fov in json.loads(done.read_text())]
            return
        # full point_info (small) -> frame universe and FOV per view
        pi_tar = self.store.get_file(f'{BASE}{b}_point_info.tar', d / 'point_info.tar', expect_size=sz['point_info'], md5=self._md5().get(f'{b}_point_info.tar'), note='taskonomy point_info')
        info = {}
        for name, ent in net.tar_index(pi_tar).items():
            m = re.match(r'point_info/point_(\d+)_view_(\d+)_domain_point_info\.json', name)
            if m:
                j = json.loads(net.tar_read(pi_tar, ent))
                info[(int(m.group(1)), int(m.group(2)))] = float(j['field_of_view_rads'])
        N = len(info)
        # prefix fractions: expected matches = N * a * b ; choose a, b minimising bytes subject to N a b = 2K
        need = min(1.0, 2.0 * K / N)
        sd, sr = sz['depth_zbuffer'], sz['rgb']
        a = min(1.0, (need * sr / sd) ** 0.5); bfrac = min(1.0, need / max(a, 1e-9))
        for attempt in range(4):
            pd = net.prefix_file(self.store, f'{BASE}{b}_depth_zbuffer.tar', d / 'depth.prefix', int(sd * min(1.0, a)))
            pr = net.prefix_file(self.store, f'{BASE}{b}_rgb.tar', d / 'rgb.prefix', int(sr * min(1.0, bfrac)))
            idx_d, idx_r = net.tar_index(pd), net.tar_index(pr)
            pat = lambda dom: re.compile(rf'{dom}/point_(\d+)_view_(\d+)_domain_{dom}\.png$')
            kd = {(int(m.group(1)), int(m.group(2))): n for n in idx_d for m in [pat('depth_zbuffer').match(n)] if m}
            kr = {(int(m.group(1)), int(m.group(2))): n for n in idx_r for m in [pat('rgb').match(n)] if m}
            match = sorted(set(kd) & set(kr) & set(info))
            if len(match) >= K or (a >= 1.0 and bfrac >= 1.0):
                break
            a, bfrac = min(1.0, a * 1.6), min(1.0, bfrac * 1.6)
        pick = net.deterministic_pick(match, lambda pv: f'{b}{pv}', K, 'taskonomy-frames')
        items = []
        for pv in sorted(pick):
            f = f'point_{pv[0]}_view_{pv[1]}'
            (d / 'rgb').mkdir(parents=True, exist_ok=True); (d / 'depth_zbuffer').mkdir(parents=True, exist_ok=True)
            (d / 'rgb' / f'{f}.png').write_bytes(net.tar_read(pr, idx_r[kr[pv]]))
            (d / 'depth_zbuffer' / f'{f}.png').write_bytes(net.tar_read(pd, idx_d[kd[pv]]))
            items.append((f, list(pv), info[pv]))
        done.write_text(json.dumps(items))
        for p in (pd, pr, pi_tar):                        # storage management: prefixes are disposable once frames are extracted
            p.unlink()
        group.items = [Item('Taskonomy', b, f, {'pv': pv, 'fov': fov}) for f, pv, fov in items]

    def load(self, item: Item):
        d = self.raw / 'taskonomy' / item.scene
        rgb = np.array(Image.open(d / 'rgb' / f'{item.frame}.png').convert('RGB'))
        raw = np.array(Image.open(d / 'depth_zbuffer' / f'{item.frame}.png'))
        assert raw.dtype == np.uint16 and rgb.shape[:2] == raw.shape, (rgb.shape, raw.shape, raw.dtype)
        h, w = raw.shape
        valid = (raw > 0) & (raw < 65535)
        depth = np.where(valid, raw.astype(np.float32) / 512.0, 0).astype(np.float32)
        f = (w / 2) / np.tan(item.info['fov'] / 2)
        K = DI.K_from_vector([f, f, (w - 1) / 2, (h - 1) / 2])
        s = DI.DepthSample(rgb=rgb, depth=depth, valid=valid, K=K, depth_type='planar', dataset='Taskonomy', scene=item.scene, camera='render',
                           sample_id=f'Taskonomy/{item.scene}/{item.frame}', gt_source='laser_scan', split='train', exposure='training',
                           meta={'fov_rad': item.info['fov']})
        return s, {'raw_depth_u16': raw}

    def cleanup(self, group):
        import shutil
        for sub in ('rgb', 'depth_zbuffer'):
            shutil.rmtree(self.raw / 'taskonomy' / group.scene / sub, ignore_errors=True)

    def conventions(self):
        return {'raw_depth': 'depth_zbuffer: uint16 PNG, 1/512 m, PLANAR z, 65535 = invalid (depth_euclidean is range and is not used)', 'converted': 'planar z metres; 0/65535 -> unknown',
                'intrinsics': 'fx = fy = (W/2)/tan(fov/2) from point_info field_of_view_rads (varies per view 0.79-1.31 rad), principal point at the image centre',
                'frame_selection': 'intersection of tar prefixes (tars unindexed, member order differs per modality)', 'label_source': 'raw mesh-rendered depth, NOT MoGe-2 refined depth_completed.png'}

    def est_bytes_per_frame(self):
        return 1.5e6        # prefix-intersection cost at 80 frames per building (sample run: ~10 MB/frame at 4 frames per building, so the pilot uses 80)
