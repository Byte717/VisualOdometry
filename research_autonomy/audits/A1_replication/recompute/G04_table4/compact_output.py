"""Compact form of recomputed.json: short per-row method/ambiguity with codes defined in top-level ambiguities."""
import json, os

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G04_table4'


def main(argc: int, *argv: str) -> int:
    full = json.load(open(os.path.join(OUT, 'recomputed.json')))
    json.dump(full, open(os.path.join(OUT, 'recomputed_verbose.json'), 'w'), indent=1, ensure_ascii=False)
    S = json.load(open(os.path.join(OUT, 'stats.json')))
    L2S = {233: 'iBims-1', 234: 'DDAD', 235: 'HAMMER', 236: 'FIORD', 237: 'ZEDD', 238: 'NYUv2',
           239: 'DIODE', 240: 'ETH3D', 241: 'RELLIS-3D', 242: 'KITTI'}
    COL = {1: 'count of places', 2: 'mean over places of a (MoGe line), ln', 3: 'mean over places of b (Uni line), ln',
           4: 'c over places', 5: 'c_place over places', 6: 'truth scatter s=sqrt(mean(a\'b\')), ln',
           7: 'against better line %, 100(1-RMS((a+b)/2)/min(RMS a,RMS b))'}
    dupsrc = {'L77.3': 'L239.1', 'L520.1': 'L239.1', 'L247.1': 'L237.5', 'L247.2': 'L241.5', 'L247.3': 'L236.5',
              'L251.8': 'L242.5', 'L251.11': 'L233.5', 'L251.12': 'L235.6', 'L251.13': 'L237.6', 'L251.17': 'L236.5',
              'L255.1': 'L241.4', 'L255.4': 'L241.5', 'L255.10': 'L234.5', 'L292.w4': 'L235.1', 'L297.w1': 'L235.1',
              'L453.w3': 'L235.1', 'L298.w1': 'L240.1', 'L568.7': 'L233.5', 'L649.6': 'L238.4'}

    def rnd(x, d):
        return None if x is None else round(x, d)

    items = []
    for it in full['items']:
        rid = it['id']
        src = dupsrc.get(rid, rid)
        new = {'id': rid, 'status': it['status'], 'cannot_reason': ''}
        line = int(src[1:].split('.')[0])
        k = src.split('.')[1]
        pct = False
        if line in L2S and k.isdigit():
            col = int(k)
            st = L2S[line]
            p = S[st]
            pct = col == 7
            codes = ['[PL]', '[LN]']
            if col in (4, 5, 7):
                codes.append('[EX]' if p['interval_kind'] == 'exact' else '[BS]')
            if col == 5 and p['interval_kind'] == 'exact':
                codes.append('[NAN]')
            if col == 7:
                codes.append('[BL]')
            if col == 6:
                codes.append('[S]')
            if st == 'RELLIS-3D':
                codes.append('[RC]')
            new['method'] = f'{st} ({p["n_places"]} places, {p["n_photos"]} photos): {COL[col]}' + (
                '; 95% exact over all n^n place redraws' if col in (4, 5, 7) and p['interval_kind'] == 'exact' else
                '; 95% place bootstrap 20x1000' if col in (4, 5, 7) else '') + (
                f'; better line {p["better_line"]}' if col == 7 else '') + (
                f'; steadier-line scatter {p["steady_scatter"]:.4f}, dagger={p["dagger"]}' if col == 6 else '')
            new['ambiguity'] = ' '.join(codes)
        else:
            new['method'] = it['method']
            new['ambiguity'] = ''
        if rid == 'L245.3':
            new['ambiguity'] = '[PL] [LN] [EX] [NAN]'
        if rid in ('L251.14', 'L251.15'):
            new['ambiguity'] = '[S] [PL] [LN]; set choice from own c_place intervals'
        if rid == 'L229.w1':
            new['ambiguity'] = '[S] [PL] [LN]'
        d = 3 if pct else 5
        new['point'] = it['point'] if isinstance(it['point'], int) else rnd(it['point'], d)
        for f in ('lo', 'hi', 'lo_sd', 'hi_sd'):
            if it.get(f) is not None:
                new[f] = rnd(it[f], d)
        for f in ('B', 'n_seeds'):
            if it.get(f) is not None:
                new[f] = it[f]
        if 'exact_interval' in it and it.get('lo') is not None:
            new['exact_interval'] = it['exact_interval']
        for f in ('lo_alts', 'hi_alts'):
            if it.get(f):
                new[f] = {m: rnd(v, d) for m, v in it[f].items()}
        if it.get('alternatives'):
            alts = []
            for a in it['alternatives']:
                lab = a['label']
                lab = (lab.replace('exact interval, each distinct multiset of places counted once (unweighted), linear', 'unweighted multisets')
                          .replace('each distinct multiset counted once (unweighted), linear', 'unweighted multisets')
                          .replace('RELLIS-3D without motion compensation (rellis_nocomp.jsonl.gz)', 'rellis_nocomp')
                          .replace('percentile method ', 'method '))
                if lab.startswith('better line fixed'):
                    lab = 'better line fixed'
                alts.append({'label': lab, 'point': rnd(a.get('point'), d), 'lo': rnd(a.get('lo'), d), 'hi': rnd(a.get('hi'), d)})
            if rid == 'L245.3':
                alts = [a for a in alts if a['label'] == 'unweighted multisets']
                new['note'] = 'all five percentile methods give the same value'
            new['alternatives'] = alts
        if rid in dupsrc:
            new['note'] = f'repeats {dupsrc[rid]}'
        items.append(new)
    amb = [
        '[PL] Places: NYUv2 floor(photo number/8), DDAD floor(frame number/80) from stored file names; other sets stored labels (iBims-1 photo, HAMMER scene, DIODE scan, ETH3D scene, KITTI drive, ZEDD/FIORD/RELLIS-3D field scene). Counts match Table 4 on all ten sets.',
        '[LN] Lines: a = place mean of (e_moge2 + e_metricanything_pointmap)/2, b = place mean of (e_unidepth_v2 + e_unik3d)/2, unknown camera; photos equal within place; npz unidepth_v2/unik3d taken as the L sizes.',
        '[BS] Bootstrap: places redrawn with replacement within the set, 20 seeds x B=1000, numpy linear percentile 2.5/97.5; lo/hi mean over seeds, lo_sd/hi_sd SD over seeds.',
        '[EX] Exact: all n^n ordered redraws equally likely (multisets with multinomial weights); all five numpy percentile methods coincide; alternative "unweighted multisets" counts each distinct multiset once.',
        '[NAN] c_place undefined (0/0) for redraws of one distinct place; left out (HAMMER 7 of 7^7, ETH3D 10 of 10^10, FIORD 4 of 4^4).',
        '[BL] Against the better line: RMS over places of uncentred place errors; average = (a+b)/2 (mean of signed errors; an averaged depth map is not computable from stored data); primary re-picks the better line in every redraw; alternative "better line fixed" uses the full-set better line.',
        '[S] Truth scatter s = sqrt(mean((a-abar)(b-bbar))) = sqrt(c_place*(var a + var b)/2), population means over places, from section 3.4 and line 249; dagger when s > min over lines of sqrt(mean((x-xbar)^2)).',
        '[RC] RELLIS-3D: primary rellis.jsonl.gz (laser corrected for vehicle motion, S7 line 566); rellis_nocomp.jsonl.gz as alternative.',
    ]
    out = dict(group='G04_table4', task='G04_table4', items=items, files_read=full['files_read'], ambiguities=amb,
               notes=full['notes'] + ' Verbose per-row method text: recomputed_verbose.json.')
    json.dump(out, open(os.path.join(OUT, 'recomputed.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump(out, open(os.path.join(OUT, 'recomputed_min.json'), 'w'), ensure_ascii=False, separators=(',', ':'))
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
