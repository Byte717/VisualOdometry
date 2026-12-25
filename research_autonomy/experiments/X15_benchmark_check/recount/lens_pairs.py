"""Names -> pairs. A name is scene_scan_place_turn_tilt."""
FORBIDDEN = ('delivery_area', 'pipes', 'terrace')


def read_names(path):
    names = [l.strip() for l in open(path) if l.strip()]
    for n in names:
        if any(b in n for b in FORBIDDEN):
            raise SystemExit('forbidden name, stop')
    assert len(names) == len(set(names))
    return names


def parts(n):
    a = n.split('_')
    assert len(a) == 5
    return dict(name=n, scene=a[0], scan=a[1], place=a[2], turn=int(a[3]), tilt=int(a[4]))


def rel_path(n):
    p = parts(n)
    return f"{p['place']}/scene_{p['scene']}/scan_{p['scan']}/{n}/image.jpg"


def make_pairs(names):
    P = {}
    for n in names:
        p = parts(n); P[p['scene'], p['scan'], p['turn'], p['tilt']] = n
    out = []

    def add(kind, k1, k2, dturn):
        if k2 in P:
            out.append(dict(kind=kind, a=P[k1], b=P[k2], scene=k1[0], scan=k1[1], dturn=dturn, c1=k1[3], c2=k2[3]))
    for (sc, sn, t, c) in sorted(P):
        k = (sc, sn, t, c)
        add('side', k, (sc, sn, (t + 20) % 360, c), 20)
        add('tilt', k, (sc, sn, t, c + 20), 0)
        add('side30', k, (sc, sn, (t + 30) % 360, c), 30)
        add('tilt30', k, (sc, sn, t, c + 30), 0)
        add('diag10', k, (sc, sn, (t + 10) % 360, c + 10), 10)
        add('diag10', k, (sc, sn, (t + 10) % 360, c - 10), 10)
    return out
