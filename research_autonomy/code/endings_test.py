"""Builds the paper's text for every possible outcome of the test of two lines (claim 1) and checks it against section 8 of the plan.
usage: python code/endings_test.py [folder]     with a folder, one readable text per distinct wording is written there
Every number in the texts is made up and has four digits, so that a number of a set that was not judged is found at once. No result is read.
A set has 33 states: not judged, or any mix of M1, M2, M3, half 1 refuted, half 2 refuted. Two sets give 1,089 pairs. Each is built twice: plain, and with cut bands, lost units, minus signs, marks lost after levelling, the sentence on quarter-size photos and changed rows.
"No run" has 9 causes foreseen before the halt, and a run ended after a bad depth map has its own text (E2); every mix that can happen is built. A tenth cause came with the halt of 2026-12-24; its text was written after it, stands in section 11 of the endings file and is what the paper carries. The sentence on quarter-size photos is compared with the one that x6_score.py prints."""
import itertools
import os
import re

import x6_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SETS = ('Wanderland', 'TruckScenes')
PARTS = ('Title', 'Abstract', 'Contribution 1', 'Heading', '5.2', 'Conclusion', 'Limit'); FAR = 'on TruckScenes. No second laser'
FORBIDDEN = ('same mistakes', "today's best models", 'averaging stops', 'ceiling', 'independent models', 'everything a little farther', 'vanish', 'lens repair', 'recent models', 'metres are missing', 'metres are there', 'metres were there',
             'confirmed', 'nearly', 'trend', 'promising', 'consistent with our claim', 'failed only because', 'averaging gains', 'averaging helps', 'averaging pays', 'still pays', 'still gains', 'lens errors', 'yards')
RAW = open(f'{ROOT}/reports/PAPER_ENDINGS.md').read(); DRAFT = open(f'{ROOT}/reports/PAPER_DRAFT.md').read()
OPT = dict(more=False)                                                         # more: bands cut, units lost, minus signs, levelling, quarter size, changed rows
LONGEST = 1920                                                                 # characters in an abstract, the limit of arXiv; numbers counted with their two real digits
HINT = r'would have (held|passed|failed|shown|been)|would probably|likely (pass|refute)'     # what the test would have shown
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
    q = '31' if name == SETS[0] else '47'; m = '-'*OPT['more']; b = lambda ok: ('.21' if ok else m+'.09')+q
    if s is None:
        return dict(P='7.1'+q)
    c, cp = ((f'-.16{q} [-.31{q}, -.12{q}]' if m else f'.16{q} [.11{q}, .22{q}]') if s[h] else f'.52{q} [{"" if s[k] else m}.33{q}, .68{q}]' for h, k in (('h2', 'M3'), ('h1', 'M1')))
    return dict(C=c, CP=cp, RK=f'.44{q} [{b(s["M2"])}, .63{q}]', CK=f'.38{q} [.12{q}, .59{q}]', CUT=f'12.{q} to 14.{q}% [8.{q}, 19.{q}]', a=f'-.05{q}', b=f'+.07{q}', M1=b(s['M1']), M2=b(s['M2']), M3=b(s['M3']), own=q)


def short(x):
    return len(re.sub(r'([.]?[0-9][0-9])(31|47)(?![0-9])', lambda m: m[1], x))


def reach():
    """The distances left on both sets, in the words of the slot RANGE."""
    return ('.5 to 1, 2 to 8 and 16 to 30 m', '2 to 5 and 10 to 40 m') if OPT['more'] else quoted(SLOT['RANGE'])[:2]


def weaker(st):
    """Made up: without the quarter-size photos every mark that holds is lost, and every half that is not refuted is refuted."""
    return dict(groups=[75, 104], marks_lost=[m for m in ('M1', 'M2', 'M3') if st[m]], halves_refuted=[h for h in (1, 2) if not st[f'h{h}']], same_by_chance=.12) if OPT['more'] and st else None


def size(x):
    """The slot SIZE, filled by its own words; x6_score.py must print the same."""
    if not x or not x['marks_lost']+x['halves_refuted']:
        return ''
    a, *h = quoted(SLOT['WEAKER'])[:3]; w = [a.replace('{{M1, M2, M3}}', ', '.join(x['marks_lost']))]*bool(x['marks_lost'])+[h[k-1] for k in x['halves_refuted']]; t = quoted(SLOT['SIZE'])[0].replace('{{left}}', str(x['groups'][0])).replace('{{groups}}', str(x['groups'][1])).replace('{{WEAKER}}', ' and '.join(w)).replace('{{q}}', '%.0f' % (100*x['same_by_chance']))
    assert ' '+t == x6_score.size_words(x), (t, x6_score.size_words(x)); return t


def fill(text, letter, state, e):
    """Replace the slots until none is left. letter: R, X, Y -> name of the set."""
    val = {n: numbers(n, state[n]) for n in state}; w = {n: word_of(state[n]) for n in state}

    def one(n, k):
        s, v, i = state[n], val[n], SETS.index(n); low = lambda x: x if re.match(r'[.\d+-]', x) else x
        if k == 'NAME':
            return n
        if k == 'PLACE':
            return re.sub(r'\{\{RANGE [WT]\}\}', reach()[i], quoted(SLOT['PLACE'])[i])
        if k == 'N':
            return (('99 of 104 capture groups', '72 of 75 places in 53 map cells') if OPT['more'] else ('99 capture groups', '66 places in 44 map cells'))[i]
        if k in ('FULL', 'BRIEF'):
            return WORD[k, w[n]]
        if k == 'OUTCOME':
            return quoted(SLOT['OUTCOME'])[w[n] == 'not judged']
        if k == 'TITLEWORD':
            return quoted(SLOT['TITLEWORD'])[w[n] == 'not judged']
        if k == 'P':
            return v['P']
        if s is None and k != 'BRIEFA':
            raise ValueError(f'slot {k} of {n}, which was not judged')
        if k == 'BRIEFA':
            return WORD['BRIEF', w[n]].replace('{{HALF}}', '{{HALFA}}')
        if k in ('HALF', 'HALFA'):
            h1, h2, both = quoted(SLOT[k if k == 'HALF' else 'BRIEFA, HALFA'])[:3]; assert (both == ', and ') == (k == 'HALF'); return h1 if not s['h2'] else h2 if not s['h1'] else h1+both+h2 if k == 'HALF' else both
        if k == 'AGREE':
            return quoted(SLOT['AGREE'])[0].replace('{{a}}', v['a']).replace('{{b}}', v['b']) if s['M1'] and s['M2'] and not s['h1'] and (not s['M3'] or s['h2']) else ''
        if k == 'OFFSET':
            return quoted(SLOT['OFFSET'])[0] if s['M3'] and not s['M1'] and not s['M2'] else ''
        if k == 'ALLHOLD':
            t, o = quoted(SLOT['ALLHOLD'])[0], '{{c_place / c / both c and c_place}}'; assert o in t; return t.replace(o, 'both c and c_place' if s['h1'] and s['h2'] else 'c_place' if s['h1'] else 'c') if s['M1'] and s['M2'] and s['M3'] else ''
        if k == 'SHORT':
            t = quoted(SLOT['SHORT'])[0]; o = re.search(r'\{\{M1: (.*?) / M2: (.*?) / M3: (.*?)\}\}', t); return ' '.join(t.replace(o[0], o[i]).replace('{{value}}', v[m]).replace('{{LEVELLED}}', quoted(SLOT['LEVELLED'])[0] if OPT['more'] and n == SETS[0] else '') for i, m in enumerate(('M1', 'M2', 'M3'), 1) if not s[m])
        if k == 'SIZE':
            return size(weaker(s)) if n == SETS[0] else ''
        return low(v[k])

    lost = [n for n in SETS if w[n] == 'not judged']; fixed = {'{{DIST}}': quoted(SLOT['DIST'])[0].replace('{{RANGE W}}', reach()[0]).replace('{{RANGE T}}', reach()[1]) if OPT['more'] else '',
        '{{Neither Showed nor Refuted It / if a set was not judged: Did Not Show It}}': 'Did Not Show It' if lost else 'Neither Showed nor Refuted It',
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
    out = {p: fill(ENDS[e][p], letter, state, e) for p in PARTS}; judged = [n for n in SETS if state[n]]; row = [x.replace('{{M}}', '2') for x in quoted(SLOT['ROWNOTE'])]; assert len(row) == 3; row = ' '.join([row[0].replace('{{NAME}}', n) for n in judged]+row[1:]*(state[F] is not None))*OPT['more']
    cam = ' '.join(fill(quoted(SLOT['CAMNOTE'])[0], dict(own=n), state, e) for n in judged); far = quoted(SLOT['FARNOTE'])[0]; o = '{{no condition changes / condition(s) {{M}} would change}}'; assert o in far
    notes = COMMON['Notes under Table 2'].replace('{{CAMNOTE}}', cam).replace('{{FARNOTE}}', (quoted(SLOT['FARNOTE'])[1] if OPT['more'] else far.replace(o, 'no condition changes')) if state[T] else '').replace('{{ROWNOTE}}', row); assert quoted(SLOT['NOTES'])[0]
    out['Notes'] = re.sub(r'  +', ' ', notes) if judged else quoted(SLOT['NOTES'])[0]
    out['Abstract'] = ' '.join((COMMON['Abstract, opening'], fill(COMMON['Abstract, the test (A to D2)'], letter, state, e), out['Abstract'], COMMON['Abstract, end'])); return e, w, out


def mixes():
    """Causes of "no run" that can stand together: a bound is above the limit or not readable, not both; no band is left or only the far one, not both; without the ruler scenes no bound is computed at all."""
    def one(n):
        far = [[]]+[[3]]+[[4]]*(n == SETS[1]); A = [a+b+c+d for a in ([], [0], [1]) for b in ([], [2]) for c in far for d in ([], [5])]+[[6]]; return [[(k, n) for k in x+y] for x in A for y in ([], [7], [8], [7, 8])]
    return [a+b for a in one(SETS[0]) for b in one(SETS[1]) if a+b]


def no_run(causes):
    """Ending E. causes: list of (kind 0 to 8, set)."""
    join, *q = quoted(SLOT['WHY (ending E)']); assert join == '; and ' and len(q) == 9; put = {'{{TAU}}': ('.0319',)*2, '{{NAME}}': SETS, '{{n}}': ('17',)*2, '{{s}}': ('41',)*2, '{{k}}': ('9',)*2, '{{j}}': ('3',)*2, '{{m}}': ('7',)*2, '{{104 / 75}}': ('104', '75'), '{{5 / 3}}': ('5', '3'), '{{50 / 125}}': ('50', '125'), '{{2 / 6}}': ('2', '6'), '{{60 / 30}}': ('60', '30'), '{{capture groups / places}}': ('capture groups', 'places'), '{{capture group / place}}': ('capture group', 'place'), '{{capture groups / map cells}}': ('capture groups', 'map cells')}; parts = []
    for k, n in causes:
        x = q[k]; [x := x.replace(a, b[SETS.index(n)]) for a, b in put.items()]; parts.append(x)
    why = join.join(parts); o = re.search(r'\{\{If only one set has a cause: (.*?)\}\}', ENDS['E']['5.2']); alone = len({n for _, n in causes}) == 1
    out = {p: t.replace(o[0], o[1] if alone else '').replace('{{WHY}}', why).replace('  ', ' ') for p, t in ENDS['E'].items()}; out['Abstract'] = ' '.join((COMMON['Abstract, opening'], out['Abstract'], COMMON['Abstract, end'])); return why, parts, alone, out


def ended():
    """E2: every replaced text stands in ending E, and afterwards nothing says that the test was not run or that no model saw a photo."""
    t = RAW[RAW.index('**E2, run ended'):]; t = t[:t.index('\n# ')]; swaps = re.findall(r'^- "(.*?)" -> "(.*?)"$', t, re.M); why = quoted(t)[0]; assert len(swaps) == t.count('\n- ') == 7
    x = {p: re.sub(r' ?\{\{If only one set.*?\}\}', '', v).replace('{{WHY}}', why) for p, v in ENDS['E'].items()}; x['section 10'] = ' '.join(l.split(' | ')[2] for l in RAW[RAW.index('# 10. '):].split('\n') if l.startswith('| ')); assert 'The test was not run.' in x['section 10']; assert all(any(a in v for v in x.values()) for a, _ in swaps)
    for a, b in swaps:
        x = {p: v.replace(a, b) for p, v in x.items()}
    full = ' '.join(x.values()); assert not re.search(r'\{\{|[Dd]id not run|[Dd]id Not Run|was not run|to no depth model', full), full; assert not [w for w in FORBIDDEN if w in full.lower()]; return len(swaps)


def halted():
    """Section 11: the text that the paper carries. It says in every place that counts that the plan was never registered, the test never run and no result came out; it calls no cause proven and hints at no outcome."""
    t = RAW[RAW.index('# 11. The text that the paper carries'):].split('**What else depends on it**')[0].strip(); names = ('Title', 'Abstract', 'Contribution 4', 'Heading', '5.2', 'Conclusion', 'Conclusion, end', 'Limit'); x = {p: re.search(rf'^\*\*{re.escape(p)}\.\*\* (.*?)(?=\n\n\*\*[A-Z0-9][^*\n]*\.\*\*|\Z)', t, re.S | re.M)[1].strip() for p in names}
    assert re.findall(r'^\*\*([A-Z0-9][^*\n]*)\.\*\* ', t, re.M) == list(names); full = ' '.join(x.values()); assert '{{' not in full and '}}' not in full
    assert all('never registered' in x[p] and 'no result for or against' in x[p] for p in ('Abstract', 'Contribution 4', '5.2', 'Conclusion')), 'never registered, no result'; assert all(re.search('test (was )?never run|did not run the test', x[p]) for p in ('Abstract', 'Contribution 4', '5.2', 'Conclusion')) and 'That We Did Not Run' in x['Title'] and 'not run' in x['Heading'] and 'not run' in x['Limit']
    own = ' '.join(x[p] for p in names if p not in ('Abstract', 'Conclusion, end')); assert not re.search(r'would have|refute|not shown|\bpass|fixed in advance|measured it first|see-through|[Cc]ould not test|lies in the published data', own), 'an outcome, a measured ruler, or a cause called proven'; assert not re.search(HINT+'|fixed in advance|lies in the published data', full)
    assert 'no depth model' in x['5.2'] and all(re.search('We take (it|the measured depth) as right. A ', x[p]) and 'cannot see a wrong distance on any' in x[p] and 'could not decide' in x[p] and 'on seven' in x[p] for p in ('Abstract', 'Conclusion')) and not [w for w in FORBIDDEN if w in full.lower()]; assert len(x['Abstract']) <= LONGEST, f"abstract of {len(x['Abstract'])} characters"
    must = ('on photos that were then new to us and had been cut with the true camera. [F] It is not shown to beat the best of the five models that we ran there', 'on none of the ten sets did the average of our two lines clearly beat the better line; with the true camera it did on two', 'Which line is better is known only afterwards.', 'each changes if a certain set is left out, and with the benchmarks as the sample none of the leads holds', 'That does not make the models equal', 'say how the photos were cut', 'We looked for a method that reads size better and did not find one. That is not evidence that none exists.'); assert all(x['Conclusion, end'].count(p) == 1 for p in must), [p for p in must if x['Conclusion, end'].count(p) != 1]; return x, len(x['Abstract'])   # rewritten for draft 11 (D186); the older endings keep the older text


def sentences(t):
    return re.split(r'(?<=[.?!]) (?=[A-Z])', t.replace('\n\n', ' ').replace(' [F]', '').replace('(Table 2) ', ''))


def check(e, w, state, t):
    """Section 8 of the plan, row by row, and the rules of the endings file."""
    F, T = SETS; full = ' '.join(t.values()); main = {p: t[p] for p in ('Abstract', 'Contribution 1', '5.2', 'Conclusion')}; body = {p: x.replace(COMMON['Abstract, opening'], '').replace(fill(COMMON['Abstract, the test (A to D2)'], {}, state, e), '').replace(COMMON['Abstract, end'], '') for p, x in main.items()}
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
                h, a = (fill('{{'+k+'}}', dict(own=s), state, e) for k in ('HALF', 'HALFA')); assert all(x in body[p] and re.search(rf'[Oo]n {s}\b', body[p][:body[p].index(x)][-260:]) for p in body for x in [a if p == 'Abstract' else h]), f'half and set of {s}'; assert ('from place to place' in a, '20.9% below' in a) == (state[s]['h1'], state[s]['h2'])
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
    assert e != 'C' or not re.search(r'[Cc]onditions (hold|held)[^.]*\bonly\b|\balone\b', ' '.join(body.values())), 'a refuted set can meet all conditions too'
    share = [q for p in body for q in sentences(body[p]) if re.search(r'\bshared? part of', q) and not re.search(r'claim that|had claimed|whether|how much|do not say', q)]
    assert bool(share) == (e in 'AB') and all(e == 'A' or [s for s in SETS if w[s] == 'holds'][0] in q for q in share), 'share said of a set that does not hold'
    assert not re.search(r'\b(gain|gains|gained|helps|helped|pays)\b', ' '.join(body.values())), 'wrong word for the cut'
    assert not re.search(r'\bbecause\b', re.sub(r'because [\d.]+% of its places|because the whole interval', '', ' '.join(body.values()))), 'a reason is given'
    assert 'With the camera unknown' in body['Conclusion'] or 'with the camera unknown' in body['Conclusion'] or e == 'A'; assert re.search('camera unknown', f), 'camera'
    dist = fill('{{DIST}}', {}, state, e); assert bool(dist) == OPT['more'] and full.count(f'at distances of {reach()[0]} (Wanderland) and {reach()[1]} (TruckScenes)') == OPT['more']*(1+dict(A=2, C=1, D1=1).get(e, 0)) and (dist in t['Abstract']), 'distances left'
    assert OPT['more'] or 'after levelling the photo sizes,' not in full; assert f.count(' after levelling the photo sizes, and .15 was needed') == OPT['more']*(sum(not state[F][m] for m in ('M1', 'M2', 'M3')) if w[F] == 'not shown' else 0), 'levelling'
    x = size(weaker(state[F])); o = ENDS['A']['5.2'] if e == 'A' else fill('{{FULL}}', dict(own=F), state, e); assert full.count('at quarter size') == bool(x) and (not x or (f'the rank correlation {numbers(F, state[F])["RK"]}. {x} On TruckScenes' in f if e == 'A' else o.endswith(x) and o in f)), 'quarter size'
    assert t['Notes'].count('would change') == OPT['more']*(sum(st is not None for st in state.values())+2*(state[F] is not None)), 'changed rows'; assert short(t['Abstract']) <= LONGEST, f"abstract of {short(t['Abstract'])} characters"
    assert ('exactly' not in full) and t['Notes'].count('With the true camera') == sum(st is not None for st in state.values()) and (FAR in t['Notes']) == (state[T] is not None and not OPT['more']) and ('were left out on TruckScenes' in t['Notes']) == (state[T] is not None and OPT['more'])


def files():
    """The draft carries section 11 of the endings file word for word, says the same outside the blocks, has no slot of the test left, and every reference, table and section that it names exists."""
    E = halted()[0]; before = {'Title': '# ', 'Contribution 4': '4. ', 'Heading': '### 5.2 '}; blocks = dict(re.findall(r'<!-- ending:(.*?) -->\n(.*?)\n<!-- end -->', DRAFT, re.S)); want = {p: before.get(p, '')+v for p, v in E.items() if p != 'Limit'}
    assert set(blocks) == set(want), set(blocks) ^ set(want); bad = [k for k in want if blocks[k] != want[k]]; assert not bad, f'draft and endings differ: {bad}'
    text = re.sub(r'<!--.*?-->', '', DRAFT, flags=re.S); at = lambda a, b: text[text.index(a):text.index(b, text.index(a)+1)]; caption = re.search(r'^- \*\*Table 2:\*\* "(.*?)"', RAW, re.M)[1]
    there = [(f'- **{E["Limit"]}.**', '## 6. Limits', '## 7. '), ('Only Table 1 tests models on data that were new to us.', '## 6. Limits', '## 7. '), ('The test was not run.', '### 4.1 ', '### 4.2 '), ('. We have shown these photos to no depth model', '### 4.1 ', '### 4.2 '), (caption, '### 5.2 ', '### 5.3 '), ('**Added after the halt:', '### 5.2 ', '### 5.3 '), ('**Table 6. ', '### 5.6 ', '## 6. '), ('**Table 7. ', '### 5.6 ', '## 6. '), ('The true reason was not among them', '### S4. ', '### S5. '), ('are no forecast for the new places', '### S4. ', '### S5. '), ('On seven of the ten sets it could not decide.', '### 5.3 ', '### 5.4 '), ('could not decide on seven of the ten sets, and it cannot see a wrong distance on any (S7)', '## 6. Limits', '## 7. '), ('The two readers are not two separate witnesses.', '### S7. ', 'but not which drawings had a fault')]
    assert all(p in at(a, b) for p, a, b in there), [p for p, a, b in there if p not in at(a, b)]; assert all(text.count(p) == 1 for p, _, _ in there if 'depth model' not in p)
    assert all('never registered' in x and 'no result for or against' in x for x in (at('- **The test at new places was not run', '\n- **Two lines'),)) and 'never registered' in at('### 4.1 ', '### 4.2 '); assert all('agents of' in at(a, b) for a, b in (('### 5.2 ', '### 5.3 '), ('### S4. ', '### S5. '))), 'who the readers were'
    phrases = ['Our claim {{LIMIT}}.', 'The test is scored once.', ', before we ran any depth model on these photos.', 'The run on the new places also gives this comparison', '{{CONTROLS_NEW}}', 'Only Table 1 and the test of section 4.2 use data that were new to us.', 'Two model lines at new places, unknown camera.', 'Tables S1 to S3 come from the run']; assert all(p.strip('.') in RAW for p in phrases), 'the words for the endings that did not occur stay on record'
    gone = ['The test is scored once', ', before we ran any depth model on these photos', 'The run on the new places also gives', 'Only Table 1 and the test of section 4.2', 'Two model lines at new places', 'Tables S1 to S3 come from the run', 'We therefore measured it first', 'Our claim {{', 'the cause lies in the published data', 'could not test at new places', 'We have not yet put this to the makers', 'the plan can still be used', 'We looked at the measured depth only after', 'found none on three', 'best single model', 'As published', 'most of section 5.2', 'disputed']; assert not [p for p in gone if p in text], [p for p in gone if p in text]
    assert not re.search(HINT, at('### 5.2 ', '### 5.3 ')+at('### 4.1 ', '### 4.2 ')+at('### 3.4 ', '## 4. ')+at('### S4. ', '### S5. ')), 'a hint at what the test would have shown'
    for x in FORBIDDEN:
        assert x not in text.lower(), x
    slots = set(re.findall(r'\{\{([A-Z_0-9]+)', text)); assert slots == {'AUTHORS', 'MAKERS', 'AGENT_VERSIONS', 'HUMAN_REVIEW'}, slots; assert all(text.count('{{'+k+'}}') == 1 and '{{'+k+'}}' in at(a, b) for k, a, b in (('MAKERS', '### 5.2 ', '### 5.3 '),)); listed = DRAFT[DRAFT.rindex('APPENDIX A.'):]; listed = listed[:listed.index('NO LONGER SLOTS')]; assert all(re.search(rf'^\| [^|]*\b{s}\b', listed, re.M) for s in slots), slots
    cited = set(map(int, (n for g in re.findall(r'\[(\d+(?:, \d+)*)\]', text[:text.index('## References')]+text[text.index('## Supplement'):]) for n in g.split(', ')))); listing = set(map(int, re.findall(r'^(\d+)\. ', at('## References', '## Supplement'), re.M))); assert cited >= listing, f'references that nobody cites: {listing-cited}'; assert {n for n in cited if n > max(listing)} == set()
    named = {x for x in re.findall(r'Tables? (S?\d+)', text)} | {f'S{x}' for x in re.findall(r'Tables S\d+ and S(\d+)', text)}; made = set(re.findall(r'\*\*Table (S?\d+)\.', text)); assert named <= made, f'tables named but not there: {named-made}'
    parts = set(re.findall(r'^#{2,3} (S?\d(?:\.\d)?)\.? ', text, re.M)); said = {y for x in re.findall(r'\bsections? (\d(?:\.\d)?(?:(?:, | and )\d(?:\.\d)?)*)', text) for y in re.findall(r'\d(?:\.\d)?', x)} | set(re.findall(r'[(]([2-7]\.\d)[),]', text)) | set(re.findall(r'(?<!Table )(?<!Tables )\b(S\d)\b', text)); assert said <= parts, f'sections named but not there: {said-parts}'
    known = set(re.findall(r'\{\{([A-Z]+)(?: [A-Z])?\}\}', RAW))-{'M', 'LIMIT'}; have = {y for x in SLOT for y in re.findall(r'[A-Z]+', x)} | {'BRIEF', 'FULL'}; assert known <= have, known-have
    return len(blocks), len(slots), len(said)


def main(argc: int, *argv: str) -> int:
    states = [None]+[dict(zip(('M1', 'M2', 'M3', 'h1', 'h2'), x)) for x in itertools.product((True, False), repeat=5)]; seen, count = {}, {}
    for OPT['more'], f, t in itertools.product((False, True), states, states):
        state = dict(zip(SETS, (f, t))); e, w, out = outcome(state); count[e] = count.get(e, 0)+(not OPT['more'])
        try:
            check(e, w, state, out)
        except AssertionError as x:
            print('FAULT', e, state, x); print('\n'.join(f'  {k}: {v}' for k, v in out.items())); return 1
        seen.setdefault('\n\n'.join(f'**{k}.** {v}' for k, v in out.items()), (e, w))
    runs = {}
    M = mixes()
    for causes in M:
        why, parts, alone, out = no_run(causes); full = ' '.join(out.values()); assert '{{' not in full and out['5.2'].count('Its see-through part was also read from the laser of the places to be scored, without any model.') == 1, full; assert all(all(p in out[q] for p in parts) for q in ('Abstract', 'Contribution 1', '5.2', 'Conclusion')); assert ('We do not run the other set alone' in full) == alone; assert all(n in why and len(why) > 50*len(causes) for _, n in causes) and '; and ;' not in full
        assert not re.search(r'would have|refute|not shown|\bpass', full.replace(COMMON['Abstract, end'], '')) and 'no depth model' in full; assert not [x for x in FORBIDDEN if x in full.replace(COMMON['Abstract, end'], '').lower()]; runs['\n\n'.join(f'**{q}.** {v}' for q, v in out.items())] = causes
    n = ended(); (_, long), (b, s, k) = halted(), files(); words = {e: [short(re.search(r'\*\*Abstract\.\*\* (.*)', x)[1]) for x, (q, _) in seen.items() if q == e] for e in count}; words['E'] = [short(re.search(r'\*\*Abstract\.\*\* (.*)', x)[1]) for x in runs]
    print(f'{sum(count.values())} pairs of states, each with exactly one ending: '+', '.join(f'{e} {count[e]}' for e in sorted(count))+f'\n{len(seen)} different texts, all checked against section 8 of the plan. No run: {len(M)} mixes of causes, {len(runs)} different texts\ncharacters in the abstract, shortest and longest: '+', '.join(f'{e} {min(words[e])} to {max(words[e])}' for e in sorted(words)))
    print(f'draft: {b} blocks equal to section 11 of the endings file, written after the halt; abstract of {long} characters, at most {LONGEST}; {s} slots left, all listed in its Appendix A; {k} sections named, all there; every table and reference named is there\nE2, ended run: {n} replacements, all found\nok')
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
