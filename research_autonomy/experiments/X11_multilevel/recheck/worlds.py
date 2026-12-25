"""Made-up worlds for comparing the two calculations of Stage 2 of X11. Nothing is trained: a pretended trainer gives curves with a known need of work, and the parts of stage2.py run on them in a temporary folder.
The curves are not those of stage2_test.py: other shapes, true round lengths, noise, accuracies in steps of 1/5000, dips, breakdowns."""
import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'code/x11'))
import data         # noqa: E402
import marks        # noqa: E402
import records      # noqa: E402
import stage2       # noqa: E402

GROUPS = ('CP', 'R1', 'R2', 'LY', 'CP0', 'R0', 'RI')
KINDS = ('plain', 'line', 'ties', 'edges', 'lower', 'lower mixed', 'lower hard', 'broken', 'same arms', 'not proven', 'left out', 'version dropped', 'noisy')
AT = (.02, .10, .25, .50)


def no_test_images(name, *_, **__):
    raise AssertionError(f'the comparison asked for {name}')


data.read = no_test_images


class World:
    """All truths of one made-up world, from its number alone."""

    def __init__(self, n: int):
        g = self.g = np.random.default_rng([11, n]); self.n, self.kind = n, KINDS[n % len(KINDS)]; k = self.kind; u = g.uniform
        self.shape = 'line' if k in ('line', 'ties') else str(g.choice(['line', 'bend'])); self.noise = {'noisy': .004, 'plain': .0008, 'edges': .0008, 'broken': .001}.get(k, 0.)*u(.3, 1.5)
        self.step = {'ties': 1/500, 'line': None}.get(k, 1/5000); self.pair, self.own = (0., 0.) if k in ('line', 'ties') else (u(0, .1), u(0, .25)); self.breaks = u(.05, .3) if k == 'broken' else 0.
        self.half = u(.6, 1.05); self.half_noise = u(0, .3); self.flat = u() < .1; self.until = float(u(300, 4000)) if k in ('left out', 'not proven') else None; self.proven = {'block': k != 'not proven' or u() < .5, 'move': k != 'not proven' or u() < .5}
        self.dropped = {'block': False, 'move': k == 'version dropped' and n % (2*len(KINDS)) < len(KINDS)}; self.dropped['block'] = k == 'version dropped' and not self.dropped['move']
        wide = k in ('edges', 'plain', 'noisy', 'broken') or u() < .4; self.truth = {}
        for arm in ('OR', 'LS', *GROUPS):
            for v in ('V1', 'V2', 'V3') if arm in GROUPS else (None,):
                low = k.startswith('lower') and arm in GROUPS; drop = u(*{'lower': (.002, .013), 'lower mixed': (-.001, .014), 'lower hard': (.006, .016)}[k]) if low else u(0, .002)
                self.truth[arm, v] = {'need': float(np.exp(g.normal(math.log({'OR': 1050, 'LS': 1100}.get(arm, 1500)), .12 if arm == 'OR' else .28))), 'rate': math.exp(u(math.log(1e-4 if wide else 5e-4), math.log(1e-2 if wide else 2e-3))), 'H': math.exp(u(math.log(2 if wide else 12), math.log(512 if wide else 80))),
                                      'cr': u(.05, .6), 'cH': u(.02, .4), 'top': .9-drop, 'slope': u(0, .004), 'slow': [float(x) for x in g.permutation([1., 1+u(0, .15), 1+u(0, .3)])], 'more': [float(x) for x in g.uniform(-.001, .001, 3)] if k != 'line' else [0.]*3}
        if k == 'same arms':
            for arm in GROUPS:
                for v in ('V1', 'V2', 'V3'):
                    self.truth[arm, v] = self.truth['CP', v]
        self.lucks = {}; self.final = {}                                     # arm -> (factor on the need, spread, drop of the top), for more than one set of final runs

    def true(self, s) -> tuple[list, list]:
        """Need of work and top accuracy for the three averaging times, without the luck of the run."""
        t = self.truth[s.arm, s.version if s.arm in GROUPS else None]; far = abs(math.log((s.rate or 1)/t['rate']))/math.log(3.16)*t['cr']+(abs(math.log(s.H/t['H']))/math.log(4)*t['cH'] if s.arm != 'OR' else .1*abs(math.log(s.batch/512)/math.log(4)))
        far += .15*(s.arm == 'LS' and s.batch == 512)+.1*(s.arm == 'LS' and not s.outer)+(.2*abs(s.factor-.5) if s.factor is not None else 0)
        return [t['need']*(1+far)*x for x in t['slow']], [t['top']-t['slope']*far+x for x in t['more']]

    def play(self, s) -> dict:
        """What Trainer.run() would give for this setting."""
        W, group = s.budget, s.arm in GROUPS; key = [ord(c) for c in f'{s.arm}|{s.version if group else ""}|{s.H}|{s.rate:g}|{s.batch}|{s.outer}|{s.factor}']; g = np.random.default_rng([self.n, s.seed, *key]); need, top = self.true(s); f = self.final.get(s.arm, (1., self.own, 0.)) if s.seed > 100 else (1., self.own, 0.)
        luck = f[0]*math.exp(self.pair*np.random.default_rng([self.n, s.seed]).normal()+f[1]*g.normal()); self.lucks[s.arm, s.version if group else None, None if s.arm == 'OR' else s.H, s.rate, s.batch, s.outer, s.factor, s.seed] = luck; sag = abs(g.normal())*.002 if self.kind in ('lower mixed', 'lower hard') and group else 0.; need, top = [x*luck for x in need], [x-f[2]-sag for x in top]
        length = 32. if s.arm == 'OR' else s.H*(1.8 if s.version == 'V1' and group else 1.12); every = s.score_every or .005*W; u, at, events, curve, measured, end = 0., 0., [], [], 0, W*g.uniform(.01, 1.1) if g.uniform() < self.breaks else math.inf
        while u < W:
            start = group and u < .02*W
            if group and not start and s.arm != 'LY':
                due = sum(u >= x*W for x in AT)
                if s.arm == 'R2':
                    events.append({'u': u, 'units_that_changed_gpu': 9})
                elif due > measured:
                    if u < s.coupling_until:
                        events.append(self.look(g, u, s.arm)); u += 70 if s.arm in ('CP', 'CP0', 'RI') else 0
                    else:
                        events.append({'u': u, 'left_out': True})
                measured = due
            if u >= end and u > 40:
                events.append({'u': u, 'broken_down': 'made up'}); break
            u += 8. if start else length
            if group and not start and s.factor is None and len(events) < 60:
                events.append({'u': u, 'alpha': [.5]*4, 'clipped': 0., **({'at_floor': .01} if s.version != 'V1' and s.arm != 'LY' else {})})
            if u >= at:
                at = (math.floor(u/every)+1)*every; devA = [self.height(u, n, t, g) for n, t in zip(need, top)]; curve.append({'u': u, 'updates': int(u), 'devA': devA, 'devB': [self.whole(x+.0013*(i+1)+(0 if self.kind == 'line' else g.normal()*.0005)) for i, x in enumerate(devA)]})
        paid = sum(70. for e in events if 'halves' in e); return {'u': u, 'updates': int(u), 'seconds': 1., 'curve': curve, 'events': events, 'u_by_part': {'steps': u-paid, **({'coupling': paid*.9, 'grouping': paid*.1} if paid else {})}, 'megabytes_per_gpu': {}}

    def whole(self, x: float) -> float:
        return x if self.step is None else round(x/self.step)*(self.step if self.step > 1/1000 else 1/5000)

    def height(self, u: float, need: float, top: float, g) -> float:
        x = top-.1*max(0., 1-u/need) if self.shape == 'line' else top-.35*math.exp(-4.75*u/need); return self.whole(x+(self.noise*g.normal() if self.noise else 0))

    def look(self, g, u: float, arm: str) -> dict:
        out = {'u': u, 'updates': int(u), 'units_that_changed_gpu': 0}
        if arm in ('CP', 'CP0', 'RI'):
            own = g.uniform(0, .12) if self.flat else g.uniform(.5, 1.5); other = own*(self.half+self.half_noise*g.normal()); out |= {'halves': {'own': own, 'other': other, 'agree': other >= .8*own, 'other_beyond_strength': .1}, 'extra_share': [1., 1.], 'dead_units_per_group': [0]*4}
        return out


class Known(World):
    """A world whose answers can be written down: straight lines, no noise. Coupling, random and all other groups climb far above the target, so that it is crossed in the middle of a straight line, or their top lies at a known distance below it."""

    def __init__(self, n: int):
        super().__init__(len(KINDS)*n+1); g = np.random.default_rng([13, n]); self.pair, self.own, self.breaks, self.until, self.flat = .05, float(g.choice([0., .05, .2])), 0., None, False; self.half, self.half_noise = 1., 0.; self.proven, self.dropped = {'block': True, 'move': True}, {'block': False, 'move': False}
        self.below = {a: float(g.choice([-.07, -.07, .002, .007, .013])) if n % 2 else -.07 for a in ('CP', 'R1')}
        for (arm, _), t in self.truth.items():
            t['slope'], t['more'], t['need'] = 0., [0.]*3, t['need']*(1.7 if arm != 'OR' else 1.); t['top'] = .9 if arm == 'OR' else .897-self.below.get(arm, -.07)

    def answer(self, key: tuple, T: float, W: float) -> list:
        """Work to T for the three averaging times, by the straight line: (work, missed). key: arm, version, H, rate, batch, outer, factor, seed."""
        arm, v, H, rate, batch, outer, factor, seed = key; need, top = self.true(stage2.Setting(arm, seed, rate, W, H=H or 1, batch=batch, outer=outer, version=v or 'V2', factor=factor)); out = [need[a]*self.lucks[key]*(1-(top[a]-T)/.1) for a in range(3)]
        return [(u, False) if u <= W and t >= T else (W, True) for u, t in zip(out, top)]


class Pretended:
    """Stands in for engine.Trainer inside stage2.py."""
    world = None

    def __init__(self, s, *_, **__):
        self.s = s

    def run(self) -> dict:
        return Pretended.world.play(self.s)


def keep(t, folder, arm, average) -> dict:
    return {'average': average, 'model': {'file': 'none', 'sha256': '', 'devA': 0.}}


stage2.Trainer, stage2.keep, stage2.TINY, stage2.load_images, stage2.data.features = Pretended, keep, stage2.Scale(), lambda *_: None, lambda *_: None
records.os.fsync = lambda *_: None                          # only in this process: made-up rows need no safe disk


if 'X11_EXACT' in os.environ:                               # A without the noise of binary fractions: an accuracy equal to the target has reached it, and equal means tie
    stage2.mean = lambda x, old=stage2.mean: round(old(x), 11)

    def exact(curve, column, average, target, budget, old=stage2.work_to_target):
        return old([{'u': p['u'], column: [round(x, 12) for x in p[column]]} for p in curve], column, average, round(target, 12), budget)
    stage2.work_to_target = marks.work_to_target = exact


def begin(folder: Path, world: World) -> Path:
    (folder/'stage1').mkdir(parents=True); (folder/'stage2').mkdir(); (folder/'stage2'/'reserve.json').write_text(json.dumps({'runs': 84, 'answer': 'made up', 'when': 'now'}))
    final = {k: {'times': 4, 'until': world.until, 'dropped': world.dropped[k], 'proven': world.proven[k]} for k in ('block', 'move')}
    (folder/'stage1'/'measure.1.json').write_text(json.dumps({'passed': True, 'code': records.code_digest(), 'words': ['x'], 'final': final})); return folder/'stage2'


def go(folder: Path, name: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = stage2.run(name, 'tiny', folder)
    return code, out.getvalue()
