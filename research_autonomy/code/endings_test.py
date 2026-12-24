"""Builds the paper's text for every possible outcome of the test of two lines (claim 1) and checks it against section 8 of the plan.
usage: python code/endings_test.py [folder]     with a folder, one readable text per distinct wording is written there
Every number in the texts is made up and has four digits, so that a number of a set that was not judged is found at once. No result is read.
A set has 33 states: not judged, or any mix of M1, M2, M3, half 1 refuted, half 2 refuted. Two sets give 1,089 pairs. "No run" has 3 causes on 2 sets, 63 mixes."""
import itertools
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SETS = ('Wanderland', 'TruckScenes')
PARTS = ('Title', 'Abstract', 'Contribution 1', 'Heading', '5.2', 'Conclusion', 'Limit'); FAR = 'on TruckScenes. No second laser'
FORBIDDEN = ('same mistakes', "today's best models", 'averaging stops', 'ceiling', 'independent models', 'everything a little farther', 'vanish', 'lens repair', 'recent models', 'metres are missing', 'metres are there', 'metres were there',
             'confirmed', 'nearly', 'trend', 'promising', 'consistent with our claim', 'failed only because', 'averaging gains', 'averaging helps', 'averaging pays', 'still pays', 'still gains', 'lens errors', 'yards')
RAW = open(f'{ROOT}/reports/PAPER_ENDINGS.md').read(); DRAFT = open(f'{ROOT}/reports/PAPER_DRAFT.md').read()
quoted = lambda s: re.findall(r'"([^"]*)"', s)


def parse():
    """The file's own words: slots, sentences per set, shared text, endings."""
    rows = [[c.strip() for c in l.strip().strip('|').split(' | ')] for l in RAW.split('\n') if l.startswith('| ')]
    slot = {}; [slot.setdefault(r[0], ' | '.join(r[1:])) for r in rows if len(r) > 1 and re.fullmatch(r'[A-Z, ]+(\(ending E\))?', r[0].strip())]
    word = {(r[0], r[1]): quoted(r[2])[0] for r in rows if r[0] in ('BRIEF', 'FULL')}
    part = lambda text, name: re.search(rf'^\*\*{re.escape(name)}\.\*\* (.*?)(?=\n\n\*\*[A-Z0-9][^*\n]*\.\*\*|\n# |\Z)', text, re.S | re.M)[1].strip()
    ends = {m[1]: {p: part(m[0], p) for p in PARTS if f'**{p}.**' in m[0]} for m in re.finditer(r'^# \d+\. Ending ([A-E]\d?):.*?(?=^# |\Z)', RAW, re.S | re.M)}
    common = {p: part(RAW, p).split('\n\n| ')[0] for p in ('Abstract, opening', 'Abstract, the test (A to D2)', 'Abstract, end', 'Notes under Table 2', 'Conclusion, end')}
    return slot, word, ends, common


SLOT, WORD, ENDS, COMMON = parse()


def word_of(s):
    if s is None:
        return 'not judged'
    return 'refuted' if s['h1'] or s['h2'] else 'holds' if s['M1'] and s['M2'] and s['M3'] else 'not shown'


def ending(w):
    """Every row of the key that fits this pair of words."""
    n = lambda x: w.count(x); return [e for e, fits in dict(A=n('holds') == 2, B=n('holds') == 1 and n('refuted') == 0, C=n('holds') == 1 and n('refuted') == 1, D1=n('holds') == 0 and n('refuted') > 0, D2=n('holds') == 0 and n('refuted') == 0).items() if fits]


def numbers(name, s):
    """Made-up values that fit the state. The last two digits belong to the set."""
    q = '31' if name == SETS[0] else '47'; b = lambda ok: ('.21' if ok else '.09')+q
    if s is None:
        return dict(P='7.1'+q)
    c, cp = (f'.16{q} [.11{q}, .22{q}]' if s[h] else f'.52{q} [.33{q}, .68{q}]' for h in ('h2', 'h1'))
    return dict(C=c, CP=cp, RK=f'.44{q} [{b(s["M2"])}, .63{q}]', CK=f'.38{q} [.12{q}, .59{q}]', CUT=f'12.{q} to 14.{q}% [8.{q}, 19.{q}]', a=f'-.05{q}', b=f'+.07{q}', M1=b(s['M1']), M2=b(s['M2']), M3=b(s['M3']), own=q)


def fill(text, letter, state, e):
    """Replace the slots until none is left. letter: R, X, Y -> name of the set."""
    val = {n: numbers(n, state[n]) for n in state}; w = {n: word_of(state[n]) for n in state}

    def one(n, k):
        s, v, i = state[n], val[n], SETS.index(n); low = lambda x: x if re.match(r'[.\d+-]', x) else x
        if k == 'NAME':
            return n
        if k == 'PLACE':
            return re.sub(r'\{\{RANGE [WT]\}\}', quoted(SLOT['RANGE'])[i], quoted(SLOT['PLACE'])[i])
        if k == 'N':
            return ('99 capture groups', '66 places in 44 map cells')[i]
        if k in ('FULL', 'BRIEF'):
            return WORD[k, w[n]]
        if k == 'OUTCOME':
            return quoted(SLOT['OUTCOME'])[w[n] == 'not judged']
        if k == 'TITLEWORD':
            return quoted(SLOT['TITLEWORD'])[w[n] == 'not judged']
        if k == 'P':
            return v['P']
        if s is None:
            raise ValueError(f'slot {k} of {n}, which was not judged')
        if k == 'HALF':
            h1, h2, both = quoted(SLOT['HALF'])[:3]; return both.join([h for h, on in ((h1, s['h1']), (h2, s['h2'])) if on])
        if k == 'AGREE':
            return quoted(SLOT['AGREE'])[0].replace('{{a}}', v['a']).replace('{{b}}', v['b']) if s['M1'] and s['M2'] and not s['h1'] and (not s['M3'] or s['h2']) else ''
        if k == 'OFFSET':
            return quoted(SLOT['OFFSET'])[0] if s['M3'] and not s['M1'] and not s['M2'] else ''
        if k == 'ALLHOLD':
            t, o = quoted(SLOT['ALLHOLD'])[0], '{{c_place / c / both c and c_place}}'; assert o in t; return t.replace(o, 'both c and c_place' if s['h1'] and s['h2'] else 'c_place' if s['h1'] else 'c') if s['M1'] and s['M2'] and s['M3'] else ''
        if k == 'SHORT':
            t = quoted(SLOT['SHORT'])[0]; o = re.search(r'\{\{M1: (.*?) / M2: (.*?) / M3: (.*?)\}\}', t); return ' '.join(t.replace(o[0], o[i]).replace('{{value}}', v[m]) for i, m in enumerate(('M1', 'M2', 'M3'), 1) if not s[m])
        return low(v[k])

    lost = [n for n in SETS if w[n] == 'not judged']; fixed = {'{{Neither Showed nor Refuted It / if a set was not judged: Did Not Show It}}': 'Did Not Show It' if lost else 'Neither Showed nor Refuted It',
        '{{If at least one set was judged: The numbers do not refute the claim either.}}': '' if len(lost) == 2 else 'The numbers do not refute the claim either.',
        '{{holds on one and was not shown on the other / holds on one and was not judged on the other}}': 'holds on one and was not '+('judged' if lost else 'shown')+' on the other',
        '{{was not shown on either / was not shown on one and not judged on the other / was judged on neither}}': ('was not shown on either', 'was not shown on one and not judged on the other', 'was judged on neither')[len(lost)]}
    own = letter.get('own')                                                    # inside a sentence of one set, slots carry no letter
    for _ in range(6):
        for a, b in fixed.items():
            text = text.replace(a, b)
        m = re.search(r'\{\{([A-Z]+)(?: ([RXY]))?\}\}', text)
        if not m:
            break
        for k, l in dict.fromkeys(re.findall(r'\{\{([A-Z]+)(?: ([RXY]))?\}\}', text)):
            n = letter[l] if l else own; t = one(n, k); t = fill(t, dict(letter, own=n), state, e) if '{{' in t else t; text = text.replace('{{'+k+(' '+l if l else '')+'}}', t)
    return re.sub(r' +([.,])(?!\d)', r'\1', re.sub(r'  +', ' ', text)).replace('..', '.').strip()


def outcome(state):
    """All texts of the paper that depend on the two sets."""
    w = {n: word_of(state[n]) for n in SETS}; e = ending(list(w.values())); assert len(e) == 1, (w, e); e = e[0]; at = lambda x: [n for n in SETS if w[n] == x]; F, T = SETS
    letter = dict(X=F, Y=T) if e in ('A', 'D2') else dict(X=at('holds')[0], Y=[n for n in SETS if w[n] != 'holds'][0]) if e == 'B' else dict(R=at('refuted')[0], X=at('holds')[0]) if e == 'C' else dict(R=at('refuted')[0], Y=[n for n in SETS if n != at('refuted')[0]][0])
    out = {p: fill(ENDS[e][p], letter, state, e) for p in PARTS}; judged = [n for n in SETS if state[n]]
    cam = ' '.join(fill(quoted(SLOT['CAMNOTE'])[0], dict(own=n), state, e) for n in judged); far = quoted(SLOT['FARNOTE'])[0]; o = '{{no condition changes / condition(s) {{M}} would change}}'; assert o in far
    notes = COMMON['Notes under Table 2'].replace('{{CAMNOTE}}', cam).replace('{{FARNOTE}}', far.replace(o, 'no condition changes') if state[T] else ''); assert quoted(SLOT['NOTES'])[0]
    out['Notes'] = re.sub(r'  +', ' ', notes) if judged else quoted(SLOT['NOTES'])[0]
    out['Abstract'] = ' '.join((COMMON['Abstract, opening'], COMMON['Abstract, the test (A to D2)'], out['Abstract'], COMMON['Abstract, end'])); return e, w, out


def no_run(causes):
    """Ending E. causes: list of (kind 0 to 2, set)."""
    join, *q = quoted(SLOT['WHY (ending E)']); assert join == '; and ' and len(q) == 3; parts = [q[k].replace('{{TAU}}', '.0319').replace('{{NAME}}', n).replace('{{n}}', '17').replace('{{capture groups / places}}', ('capture groups', 'places')[SETS.index(n)]).replace('{{capture groups / map cells}}', ('capture groups', 'map cells')[SETS.index(n)]).replace('{{60 / 30}}', ('60', '30')[SETS.index(n)]) for k, n in causes]
    why = join.join(parts); o = re.search(r'\{\{If only one set has a cause: (.*?)\}\}', ENDS['E']['5.2']); alone = len({n for _, n in causes}) == 1
    out = {p: t.replace(o[0], o[1] if alone else '').replace('{{WHY}}', why).replace('  ', ' ') for p, t in ENDS['E'].items()}; out['Abstract'] = ' '.join((COMMON['Abstract, opening'], out['Abstract'], COMMON['Abstract, end'])); return why, parts, alone, out


def sentences(t):
    return re.split(r'(?<=[.?!]) (?=[A-Z])', t.replace('\n\n', ' ').replace(' [F]', '').replace('(Table 2) ', ''))


def check(e, w, state, t):
    """Section 8 of the plan, row by row, and the rules of the endings file."""
    F, T = SETS; full = ' '.join(t.values()); main = {p: t[p] for p in ('Abstract', 'Contribution 1', '5.2', 'Conclusion')}; body = {p: x.replace(COMMON['Abstract, opening'], '').replace(COMMON['Abstract, the test (A to D2)'], '').replace(COMMON['Abstract, end'], '') for p, x in main.items()}
    n = lambda x: list(w.values()).count(x); f = t['5.2']; needed = 'The claim needed both sets, so it is not shown.'
    assert '{{' not in full and '}}' not in full, 'slot left'; assert not re.search(r'\(\)|\( |c = \)| ,|\bNone\b(?! of this)', full), 'empty slot'
    for x in FORBIDDEN:
        assert x not in full.replace(COMMON['Abstract, end'], '').lower(), x
    for s in SETS:                                                             # not judged: said with its share, no number
        if w[s] == 'not judged':
            q = numbers(s, None)['P']; assert not re.findall(r'\d'+('31' if s == F else '47')+r'(?!\d)', full.replace(q, '')), 'number of a set that was not judged'
            assert all(f'because {q}% of its places lacked a prediction' in body[p] for p in body), 'reason missing'
            assert '5% was our limit' in f and 'no number' in f
        else:
            v = numbers(s, state[s]); assert all(v[k] in f for k in ('C', 'CP', 'RK')), 'numbers of a judged set'
    if n('refuted'):                                                           # refuted comes first, with half and set
        assert f.startswith('The general claim is refuted') and body['Abstract'].strip().startswith('The general claim is refuted') and 'refute' in body['Contribution 1'] and 'The general claim is refuted' in body['Conclusion'] and 'efuted' in t['Title'] and 'refuted' in t['Heading'] and 'refuted' in t['Limit']
        for s in SETS:
            if w[s] == 'refuted':
                h = fill('{{HALF}}', dict(own=s), state, e); assert all(h in body[p] and re.search(rf'[Oo]n {s}\b', body[p][:body[p].index(h)][-260:]) for p in body), f'half and set of {s}'
                assert ('less than a quarter of the two lines\' squared size error from place to place' in h) == state[s]['h1'] and ('more than 20.9% below' in h) == state[s]['h2']
    else:
        assert not re.search(r'claim is refuted', full)
    assert (needed in body['Abstract'], needed in body['Contribution 1'], needed in f, needed in body['Conclusion']) == (e == 'B',)*4
    if e == 'B':                                                               # the other outcome stands in the same sentence
        X, Y = [s for s in SETS if w[s] == 'holds'][0], [s for s in SETS if w[s] != 'holds'][0]; o = 'was not judged' if w[Y] == 'not judged' else 'was not shown'
        for p in body:
            assert any(X in q and Y in q and o in q for q in sentences(body[p])), f'both outcomes in one sentence: {p}'
        assert f.count('neither shows nor refutes') == (w[Y] == 'not shown')
    for s in SETS:                                                             # rows 4 and 5, and the cut beside its 29%
        a, st = f'their set averages are {numbers(s, state[s]).get("a")}', state[s] or {}; g = bool(st) and st['M1'] and st['M2'] and not st['h1'] and (not st['M3'] or st['h2']); assert (a in f) == g, 'AGREE'
        if w[s] == 'holds':
            cut = numbers(s, state[s])['CUT']; assert all(any(cut in q and '29%' in q and 'pooled error' in q for q in sentences(body[p])) for p in ('Abstract', '5.2')+(() if e == 'C' else ('Conclusion',))), 'cut without 29%'
    agree = sum(bool(st) and st['M1'] and st['M2'] and not st['h1'] and (not st['M3'] or st['h2']) for st in state.values()); assert f.count('This is not a pass.') == agree == f.count('The lines agree from place to place')
    assert f.count('one common offset on this camera') == sum(bool(st) and st['M3'] and not st['M1'] and not st['M2'] for st in state.values())
    assert f.count('The three conditions hold here as well') == sum(bool(st) and w[s] == 'refuted' and st['M1'] and st['M2'] and st['M3'] for s, st in state.items())
    assert f.count('and .15 was needed') == sum(sum(not st[m] for m in ('M1', 'M2', 'M3')) for s, st in state.items() if w[s] == 'not shown')
    share = [q for p in body for q in sentences(body[p]) if re.search(r'\bshared? part of', q) and not re.search(r'claim that|had claimed|whether|how much|do not say', q)]
    assert bool(share) == (e in 'AB') and all(e == 'A' or [s for s in SETS if w[s] == 'holds'][0] in q for q in share), 'share said of a set that does not hold'
    assert not re.search(r'\b(gain|gains|gained|helps|helped|pays)\b', ' '.join(body.values())), 'wrong word for the cut'
    assert not re.search(r'\bbecause\b', re.sub(r'because [\d.]+% of its places|because the whole interval', '', ' '.join(body.values()))), 'a reason is given'
    assert 'With the camera unknown' in body['Conclusion'] or 'with the camera unknown' in body['Conclusion'] or e == 'A'; assert re.search('camera unknown', f), 'camera'
    assert ('exactly' not in full) and t['Notes'].count('With the true camera') == sum(st is not None for st in state.values()) and (FAR in t['Notes']) == (state[T] is not None)


def files():
    """The draft carries ending B word for word, and the places named in section 10 exist once."""
    head = {'Title': '# ', 'Contribution 1': '1. ', 'Heading': '### 5.2 '}; blocks = dict(re.findall(r'<!-- ending:(.*?) -->\n(.*?)\n<!-- end -->', DRAFT, re.S)); want = {**{p: head.get(p, '')+ENDS['B'][p] for p in PARTS if p != 'Limit'}, **{k: v for k, v in COMMON.items() if k != 'Notes under Table 2'}}
    assert set(blocks) == set(want), set(blocks) ^ set(want); bad = [k for k in want if blocks[k] != want[k]]; assert not bad, f'draft and endings differ: {bad}'
    text = re.sub(r'<!--.*?-->', '', DRAFT, flags=re.S); phrases = ['Our claim {{LIMIT}}.', 'The test runs once.', 'The run on the new places also gives this comparison', '{{CONTROLS_NEW}}', 'Only Table 1 and the test of section 4.2 use data that were new to us.', 'Two model lines at new places, unknown camera.', 'Tables S1 to S3 come from the run']
    assert all(text.count(p) == 1 for p in phrases), [(p, text.count(p)) for p in phrases]; assert all(p.strip('.') in RAW for p in phrases)
    for x in FORBIDDEN:
        assert x not in text.lower(), x
    slots = set(re.findall(r'\{\{([A-Z_0-9]+)', re.sub(r'<!-- ending:.*?<!-- end -->|<!--.*?-->', '', DRAFT, flags=re.S))); listed = DRAFT[DRAFT.rindex('APPENDIX A.'):]; assert all(s in listed for s in slots), slots-set(re.findall(r'[A-Z_0-9]+', listed))
    known = set(re.findall(r'\{\{([A-Z]+)(?: [A-Z])?\}\}', RAW))-{'M', 'LIMIT'}; have = {y for x in SLOT for y in re.findall(r'[A-Z]+', x)} | {'BRIEF', 'FULL'}; assert known <= have, known-have
    return len(blocks), len(slots)


def main(argc: int, *argv: str) -> int:
    states = [None]+[dict(zip(('M1', 'M2', 'M3', 'h1', 'h2'), x)) for x in itertools.product((True, False), repeat=5)]; seen, count = {}, {}
    for f, t in itertools.product(states, repeat=2):
        state = dict(zip(SETS, (f, t))); e, w, out = outcome(state); count[e] = count.get(e, 0)+1
        try:
            check(e, w, state, out)
        except AssertionError as x:
            print('FAULT', e, state, x); print('\n'.join(f'  {k}: {v}' for k, v in out.items())); return 1
        seen.setdefault('\n\n'.join(f'**{k}.** {v}' for k, v in out.items()), (e, w))
    runs = {}
    for k in range(1, 7):
        for causes in itertools.combinations([(i, n) for n in SETS for i in range(3)], k):
            why, parts, alone, out = no_run(causes); full = ' '.join(out.values()); assert '{{' not in full, full; assert all(all(p in out[q] for p in parts) for q in ('Abstract', 'Contribution 1', '5.2', 'Conclusion')); assert ('We do not run the other set alone' in full) == alone; assert all(n in why and len(why) > 60*k for _, n in causes) and '; and ;' not in full
            assert not re.search(r'would have|refute|not shown|\bpass', full) and 'no depth model' in full; assert not [x for x in FORBIDDEN if x in full.replace(COMMON['Abstract, end'], '').lower()]; runs['\n\n'.join(f'**{q}.** {v}' for q, v in out.items())] = causes
    b, s = files(); words = {e: [len(re.search(r'\*\*Abstract\.\*\* (.*)', x)[1].split()) for x, (q, _) in seen.items() if q == e] for e in count}
    print(f'{sum(count.values())} pairs of states, each with exactly one ending: '+', '.join(f'{e} {count[e]}' for e in sorted(count))+f'\n{len(seen)} different texts, all checked against section 8 of the plan. No run: 63 mixes of causes, {len(runs)} different texts\nwords in the abstract, shortest and longest: '+', '.join(f'{e} {min(words[e])} to {max(words[e])}' for e in sorted(words)))
    print(f'draft: {b} blocks equal to ending B and the shared text; {s} other slots, all listed in its Appendix A; the places named in section 10 stand there once\nok')
    if argc > 1:
        os.makedirs(argv[1], exist_ok=True)
        for i, (x, (e, w)) in enumerate(seen.items()):
            open(f'{argv[1]}/{e}_{i:04d}_{"_".join(v.replace(" ", "") for v in w.values())}.txt', 'w').write(x)
        for i, x in enumerate(runs):
            open(f'{argv[1]}/E_{i:04d}.txt', 'w').write(x)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
