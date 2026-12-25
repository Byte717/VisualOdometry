"""Do the code checks notice faults? Each fault goes into a temporary copy of the code; the check named with it must then fail. About 8 minutes on two CPU threads.
usage: python faults.py [check ...]      checks named by a number or in STAGE_0 belong to checks.py, 'reference CASE' to reference.py, the others to stage1_test.py"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STAGE_0 = ('heads', 'books', 'swap', 'alike', 'broken')
LENGTH = 'return x, error/error.norm(dim=1, keepdim=True)'
SHARE = 'out = [own[-1].T@error]'
EACH = 'loss = loss-(o.view(len(o), w.shape.heads, w.shape.classes).log_softmax(-1).flatten(1)*t).sum(1)\n        stopped = loss < 0;'
FAULTS = [      # what, file, right text, wrong text, check
    ('Adam averages not reordered with the units', 'engine.py', 'self.w, self.m, self.v, self.move = (x.permuted(order) for x in (self.w, self.m, self.v, self.move))', 'self.w, self.move = (x.permuted(order) for x in (self.w, self.move))', '1'),
    ('output formula of design_speed.md', 'local.py', SHARE, 'move = own[-1]-self.a[-1][j][:, s:e]; '+SHARE.replace('own[-1].T', 'move.T'), '2'),
    ('signal through the other groups left out', 'local.py', '+rest[l-1]*share', '', '2'),
    ('no floor under the loss of the cut step', 'local.py', 'stopped = loss < 0;', 'stopped = loss < -torch.inf;', '2'),
    ('no floor under the loss of the cut step, whole runs', 'local.py', 'stopped = loss < 0;', 'stopped = loss < -torch.inf;', 'reference floor'),
    ('floor under the linear part alone', 'local.py', EACH, EACH.replace('loss = loss-(o', 'unused = (o'), '2'),
    ('floor stops the output error, the linear part pulls on', 'local.py', '+rest[l-1]*share', '+rest[l-1]/len(j)', '2'),
    ('floor under the mean of the batch', 'local.py', 'stopped = loss < 0;', 'stopped = loss.mean().expand(len(j)) < 0;', '2'),
    ('mean over the images that are left', 'local.py', 'share = (~stopped).to(o)[:, None]/len(j)', 'share = (~stopped).to(o)[:, None]/(~stopped).sum().clamp_min(1)', '2'),
    ('planted net: cross-entropy of one classifier only under the floor', 'local.py', '.log_softmax(-1).flatten(1)*t).sum(1)', '.log_softmax(-1).flatten(1)*t)[:, :w.shape.classes].sum(1)', 'heads'),
    ('images on the floor counted for one group only', 'engine.py', 'self.at_floor += [grads', 'self.at_floor = [grads', 'reference floor'),
    ('the loss under the floor is not charged', 'cost.py', '+sum(own[:-1])+C', '', 'reference V2'),
    ('eigenvectors in 32 bits', 'grouping.py', 'torch.linalg.eigh((scale[:, None]*q*scale).double())', 'torch.linalg.eigh(scale[:, None]*q*scale)', 'swap'),
    ('eigenvectors of the search in 32 bits', 'grouping.py', 'small = (basis.T@image).double()', 'small = basis.T@image', 'swap'),
    ('a destroyed net stops the program', 'engine.py', 'except BrokenDown as why:', 'except KeyError as why:', 'broken'),
    ('a net without any finite gradient is measured', 'coupling.py', 'if not 0 < float(ladder[-1]) < torch.inf:', 'if False:', 'broken'),
    ('leader system without a solution stops the program', 'leaders.py', 'if singular or not torch.isfinite(alpha).all():', 'if False:', 'broken'),
    ('arm RI keeps the partners of the coupling groups', 'engine.py', "self.draws['partners'])", "self.draws['partners']) if False else labels", 'alike'),
    ('arm RI places the idle units at random too', 'engine.py', '(c.q.sum(1) == 0).view(L, n), self.draws', '(c.q.sum(1) < 0).view(L, n), self.draws', 'alike'),
    ('curvature without the mean', 'leaders.py', '(heads-(heads*q).sum(-1, keepdim=True))*q', 'heads*q', '3'),
    ('late part measured from the wrong start', 'leaders.py', 'J += [b-a for a, b in zip(o, o[1:])]', 'J += [b-o0 for b in o[1:]]', '3'),
    ('ridge pulls to 0, not to 1/G', 'leaders.py', 'b+rho/self.groups)', 'b)', '3'),
    ('ridge 10 times too large', 'leaders.py', 'RIDGE*A.diagonal().mean()', '10*RIDGE*A.diagonal().mean()', '3'),
    ('b not divided by the pooled weight', 'leaders.py', 'self.b/self.weight; rho', 'self.b; rho', '3'),
    ('leader factors held at 1, not at 1.25', 'leaders.py', '.clamp(0, CLIP)', '.clamp(0, 1.)', '3'),
    ('ridge 10 times too large, single rounds', 'leaders.py', 'RIDGE*A.diagonal().mean()', '10*RIDGE*A.diagonal().mean()', 'rounds'),
    ('A and b keep the old names after a regrouping', 'engine.py', 'if moved:\n                self.leaders.forget_names()', 'if False:\n                self.leaders.forget_names()', 'reference V2'),
    ('early part is H/2', 'engine.py', 'max(1, H//4)', 'max(1, H//2)', 'reference V3'),
    ('Adam averages of the start phase summed, not averaged', 'engine.py', '{r: workers[r][k].flat for r in self.team.mine})/GPUS)', '{r: workers[r][k].flat for r in self.team.mine}))', 'reference V2'),
    ('other form of outer momentum', 'engine.py', 'OUTER_RATE*(step+OUTER_MOMENTUM*outer.flat)', 'OUTER_RATE*outer.flat', 'reference LSouter'),
    ('leader images used again for training', 'engine.py', 'images = self.stream.take(GPUS, m); part = {}', 'images = self.stream.take(GPUS, m); self.stream.waiting = torch.cat([images.flatten(), self.stream.waiting]); part = {}', 'reference V2'),
    ('cut step: every GPU trains on the images of GPU 0', 'engine.py', 'self.data, images[r]); grads', 'self.data, images[0 if cut else r]); grads', 'reference V2'),
    ('averaged weights with another weight', 'engine.py', '1-math.exp(-(now-self.last_entry)/tau)', '(now-self.last_entry)/tau', 'reference V2'),
    ('move measure without the chance level', 'coupling.py', '(q-(a[:, None]*a)/long)', '(q-0*(a[:, None]*a)/long)', 'reference coupling'),
    ('move measure with half the chance level', 'coupling.py', '(q-(a[:, None]*a)/long)', '(q-(a[:, None]*a)/(2*long))', 'reference coupling'),
    ('swap gain counts the inner pairs once', 'grouping.py', 'among = 2*((', 'among = 1*((', 'swap'),
    ('coupling draws from the image order of the run', 'engine.py', "self.data, self.draws['coupling'], self.team)", "self.data, self.stream.draw, self.team)", 'alike'),
    ('random groups pay for a measurement too', 'engine.py', "if way == 'random':\n", "if way == 'random':\n            self.meter.work('steps', 1e6)\n", 'alike'),
    ('one arm starts from other Adam averages', 'engine.py', 'for k, state in ((1, self.m), (2, self.v)):', "for k, state in ((1, self.m), (2, self.v))[:1 if self.s.arm == 'R1' else 2]:", 'alike'),
    ('draw weight 1/(p |e-p|^2), review R1', 'coupling.py', LENGTH, LENGTH+'/q[x][:, 0].gather(1, label[:, 0]).sqrt()', '4'),
    ('draw weight left out', 'coupling.py', LENGTH, 'return x, error', '4'),
    ('draw weight applied twice', 'coupling.py', LENGTH, LENGTH+'**2', '4'),
    ('bias left out of the inner product', 'coupling.py', '.sum(-1, keepdim=True)+1; return', '.sum(-1, keepdim=True); return', '4'),
    ('shared part of the moves not removed', 'coupling.py', 'shared = S.sum(1); return', 'shared = S.sum(1)*0+1e-9; return', '4'),
    ('outgoing weights left out of the pull', 'coupling.py', 'S[-1] = S[-1]+a[-1]*(error@move.U.T); return', 'return', '4'),
    ('full product charged', 'coupling.py', "team.meter.work('coupling', 2*long*sum(area))", "team.meter.work('coupling', 2*long*N*N)", '5'),
    ('halves of the noise test share their draws', 'coupling.py', 'for h in (slice(0, half), slice(half, draws)):', 'for h in (slice(0, half), slice(0, half)):', '6'),
    ('shares of a total below zero', 'grouping.py', 'if raw.sum() > 0 else math.nan', '', '6'),
    ('start weights of the planted net made for all links', 'net.py', '*(shape.width/mask.W.sum(-1, keepdim=True)).sqrt()', '', 'heads'),
    ('Adam averages of moved units not sent', 'team.py', '                t[i] = piece.view(len(i), *t.shape[1:])', '                pass', '7'),
    ('sum of one GPU only', 'team.py', 'x = x.contiguous(); dist.all_reduce(x); return x', 'x = x.contiguous(); return x*4', '7'),
    ('PRESENT without the order of the arms', 'stage1.py', 'below > 0 and order else', 'below > 0 else', 'words'),
    ('upper limit in place of the lower one', 'stage1.py', 'm >= .05 and below > 0', 'm >= .05 and above > 0', 'words'),
    ('drops divided at every point, then averaged', 'stage1.py', "return sum(mean(rows[seed, p, H][way][a][form] for a in arms) for p in points)/whole if whole > 0 else math.nan", "return mean(mean(rows[seed, p, H][way][a][form] for a in arms)/mean(rows[seed, p, H]['ordinary']) for p in points) if whole > 0 else math.nan", 'words'),
    ('late failure does not end the measurements', 'stage1.py', "'until': None if early else bad", "'until': None", 'words'),
    ('missed runs counted with their work so far', 'stage1.py', "return (run['budget'], False) if u is None", "return (run['curve'][0]['u']+1, False) if u is None", 'words'),
    ('no question to the owner', 'stage1.py', 'ask = not top >= .1', 'ask = False', 'words'),
    ('a finished part runs again', 'records.py', "if old['passed'] or not old['code_check']:", 'if False:', 'records'),
    ('repairs without end', 'records.py', 'if k == TRIES:', 'if False:', 'records'),
    ('two jobs of one part write into one file', 'records.py', 'if f.tell() != self.size:', 'if False:', 'records'),
    ('target taken from other code', 'stage1.py', "part.needs('planted', same_code=True)", "part.needs('planted')", 'records'),
    ('judgement of the coupling taken from other code', 'stage1.py', "part.needs('measure', same_code=True)", "part.needs('measure')", 'records'),
    ('machine not written into the rows', 'records.py', "'machine': self.machine, ", '', 'records'),
    ('matched random arm: idle units shuffled too', 'grouping.py', 'live = torch.nonzero(~still).flatten()', 'live = torch.arange(len(still))', 'idle'),
    ('strength left in the number that should be without it', 'grouping.py', 'float(groups*(inside(raw, labels, groups)-(strength**2).sum()))', 'float(groups*inside(raw, labels, groups)-1)', 'idle'),
    ('matched random arm keeps the partners', 'rounds.py', 'grouping.same_idle(found, idle, ', '(lambda *_: found)(found, idle, ', 'idle'),
    ('matched random arm decides the word', 'stage1.py', "(mean(e[a][best]) for a in ('AN', 'R1', 'CP'))", "(mean(e[a][best]) for a in ('AN', 'RI', 'CP'))", 'words'),
    ('plain size decides the planted check', 'stage1.py', 'MORE_DRAWS_DECIDE = True ', 'MORE_DRAWS_DECIDE = False ', 'words'),
    ('the better of two sizes decides the planted check', 'stage1.py', 'good = large if more_draws_decide else strict', 'good = large or strict if more_draws_decide else strict', 'words'),
    ('PRESENT without the sentence on the silent units', 'stage1.py', "if verdict == 'PRESENT' and not shown else '. We", "if False else '. We", 'words'),
    ('a bare ABSENT for a measure that did not pass', 'stage1.py', "if verdict == 'ABSENT' and not proven else ''", "if False else ''", 'words'),
    ('1b is not told which measure passed', 'stage1.py', "{k: f[k] for k in ('times', 'until', 'proven')}", "{**{k: f[k] for k in ('times', 'until')}, 'proven': True}", 'chain'),
    ('the owner is told that FAILS is still possible', 'stage1.py', 'WORKS or UNCLEAR, but not with FAILS.', 'WORKS or UNCLEAR, but hardly with FAILS.', 'words'),
    ('a round without a leader solution counts as no progress', 'rounds.py', 'out |= {name: math.nan,', 'out |= {name: 0.,', 'rounds'),
    ('an H without random groups may decide', 'stage1.py', "known = [H for H in scale.H if not math.isnan(mean(e['R1'][H]))]", 'known = list(scale.H)', 'words'),
    ('partners shown by the mean, not by the lower limit', 'stage1.py', "shown, proven = partners['lower'] > 0,", "shown, proven = partners['gap'] > 0,", 'words'),
    ('a measure whose groups do not show up again goes on', 'stage1.py', "return v['own'] < .1 or (v['own'] >= .1 and v['other'] >= .1)", 'return True', 'words'),
    ('a measure that failed goes on although another one passed', 'stage1.py', "nothing_left = all(f['dropped'] for f in out.values())", 'nothing_left = True', 'words'),
    ('4 times the size goes on although it repaired nothing', 'stage1.py', 'for t in (1, 4) if all(map(shows_again', 'for t in (4, 1) if all(map(shows_again', 'words'),
    ('no question to the owner about a measure that failed', 'stage1.py', "elif not any(f['proven'] for f in final.values()):", 'elif False:', 'words'),
    ('images of the loss used in the rounds', 'rounds.py', '(self.free, scale.test, 0))', '(n, 0, 0))', 'rounds'),
    ('exact values on images of the pool', 'rounds.py', 'pool[size.images:size.images+self.scale.other]', 'pool[:self.scale.other]', 'rounds'),
    ('round begins with fresh Adam averages', 'rounds.py', 't.early = t.w.zeros(); return t', 't.m = t.w.zeros(); return t', 'rounds'),
    ('leader step from the moved weights', 'rounds.py', 't.w.flat.copy_(first)\n', 'pass\n', 'rounds'),
    ('cross terms without the outgoing weights', 'rounds.py', 'out.append(da@w.U+a[-1][:, s:e]@move.U[s:e])', 'out.append(da@w.U)', 'rounds'),
    ('links between the planted nets', 'planted.py', 'mask.W[l].copy_(home[l][:, None] == below[l])', 'mask.W[l].copy_((home[l][:, None] == below[l]) | (below[l] == 0))', 'planted'),
    ('the four nets see the same image', 'planted.py', "turn = rng(seed, f'images of net {h}')", "turn = rng(seed, 'images of net')", 'planted')]


def main(argc: int, *argv: str) -> int:
    missed = 0
    for what, file, right, wrong, check in FAULTS:
        if argc > 1 and check not in argv[1:]:
            continue
        with tempfile.TemporaryDirectory() as folder:
            copy = shutil.copytree(Path(__file__).parent, Path(folder)/'x11'); text = (copy/file).read_text()
            if text.count(right) != 1:
                raise ValueError(f'{what}: the text to replace is not there once')
            (copy/file).write_text(text.replace(right, wrong)); command = check.split() if ' ' in check else ['checks' if check.isdigit() or check in STAGE_0 else 'stage1_test', check]; run = subprocess.run([sys.executable, command[0]+'.py', command[1]], cwd=copy, capture_output=True, text=True)
        noticed = run.returncode != 0 and 'FAIL' in run.stdout; missed += not noticed; print(f'check {check}: {"noticed" if noticed else "NOT NOTICED"}: {what}', flush=True)
    return int(missed > 0)


if __name__ == '__main__':
    sys.exit(main(len(sys.argv), *sys.argv))
