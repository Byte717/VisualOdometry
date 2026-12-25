def main(argc: int, *argv: str) -> int:
    import numpy as np, collections
    d = np.load(argv[1], allow_pickle=False)
    E, runs, ds, fn = d['E'], list(d['runs']), d['ds'], d['fn']
    m = ds == 'KITTI'
    f = fn[m]
    drive = np.array([x.split('/')[0] for x in f])
    date = np.array([x[:10] for x in drive])
    out = []
    cnt = collections.Counter()
    for dt in sorted(set(date)):
        cnt[dt] = len(set(drive[date == dt]))
    out.append('drives per date: ' + str(dict(cnt)))
    out.append('photos per date: ' + str(dict(collections.Counter(date))))
    sel = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depthpro2', 'moge3', 'depth_pro',
           'moge2_withK', 'unidepth_v2_withK', 'unik3d_withK', 'depthpro2_withK', 'foundationgeo_withK', 'metricanything_pointmap_withK']
    for r in sel:
        e = E[m][:, runs.index(r)]
        # drive means, then date means of drive means
        dm = {dv: e[drive == dv].mean() for dv in set(drive)}
        row = []
        for dt in sorted(set(date)):
            v = [dm[dv] for dv in dm if dv.startswith(dt)]
            row.append(f'{dt[5:]}:{np.mean(v):+.3f}(sd {np.std(v):.3f},k={len(v)})')
        out.append(f'{r:32s} ' + ' '.join(row))
    txt = '\n'.join(out)
    open(argv[2], 'w').write(txt + '\n')
    print(txt)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
