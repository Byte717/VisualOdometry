"""Lead's own check of the two causes found on the four dry-run scenes; no code shared with the investigators. Input: their hand-read pairs (fault_hunt/*.csv) and the makers' lens, mounting and pose of those nine photos, typed from photos.jsonl. A check, not a repair."""
import csv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

D = 'experiments/X6_claim1/fault_hunt/'
MOUNT = dict(L=([0.5243729158425541, -0.5347430148556852, 0.46913802442248353, -0.46796630993566085], [5.218337, 1.289023, 2.110627]), R=([0.46356873659542747, -0.46682641092971633, 0.5298264899369438, -0.5352205331177945], [5.226811, -1.310934, 2.092867]))      # w x y z; metres
EGO = dict(A=([571917.5472157772, 5367808.129231132, -0.22967325743558845, 0.9731752108388328], [571916.6438134712, 5367807.6508324025, -0.25599590688252927, 0.9665900257204595], .489996), B=([662361.3229714514, 5296050.959769341, -0.851588661258021, 0.5239243066124771], [662364.7876161587, 5296043.927629434, -0.8447233406380465, 0.534996858359171], .49), C=([731527.9391439107, 5381675.548490464, -0.850986465694648, 0.5251646211383353], [731529.9215238712, 5381671.555483582, -0.8515474379705534, 0.5242732613394095], .489987))      # x, y, qw, qz at both ends of .49 s
WALK = {'1': ([[-0.44022776323802404, 0.002459401694922465, -0.8978827695293797], [-0.009282646146032364, 0.9999303405986648, 0.007290159858732496], [0.8978381529846978, 0.011544058798418199, -0.4401742674799207]], [0.03316880268106466, -0.0777829189668694, -0.03247091973084227]), '2': ([[0.7329103247190776, 0.6289786440638224, -0.2592842479438568], [-0.6784652711905973, 0.6475797184560992, -0.3468794949728052], [-0.05027257411795434, 0.4301469208955872, 0.901358028053004]], [-2.0148139237526657, -3.0314675977469157, 9.107586531727227]), '3': ([[-0.7779770526016712, 0.46682933160229767, 0.42050217690395975], [0.5647298631314618, 0.8129063645599226, 0.14234965453239212], [-0.2753759018373566, 0.34821490148143136, -0.8960549620829852]], [4.42068480101894, 2.0562810775946736, -8.58074737027508])}
rms = lambda x: float(np.sqrt(np.mean(np.square(x))))


def trucks():
    T = [r for r in csv.DictReader(open(D+'trucks_eyes_pairs.csv')) if r['use'] == '1']; f = lambda r, *k: np.array([float(r[x]) for x in k])

    def miss(r, dt):
        a, b, s = EGO[r['photo'][0]]; yaw = lambda q: 2*np.arctan2(q[3], q[2]); w = ((yaw(b)-yaw(a)+np.pi) % (2*np.pi)-np.pi)/s; h = yaw(a)+w*s/2; d = np.subtract(b[:2], a[:2])/s; v = np.array([d @ [np.cos(h), np.sin(h)], d @ [-np.sin(h), np.cos(h)], 0])
        q, t = MOUNT[r['photo'][-1]]; p = R.from_euler('z', -w*dt).apply(f(r, 'truck_x', 'truck_y', 'truck_z')-v*dt); c = R.from_quat(np.roll(q, -1)).inv().apply(p-t); return float((np.array([640*c[0]/c[2]+408, 640*c[1]/c[2]+306])-f(r, 'photo_u', 'photo_v')) @ f(r, 'dir_u', 'dir_v')), c[2], np.hypot(*v[:2]), np.degrees(w)
    z = np.array([miss(r, 0)[1]-float(r['depth_m']) for r in T]); print('trucks: rows', len(T), '| my depth against theirs, largest gap m', abs(z).max().round(3))
    G = np.arange(-60, 81)/1000; E = {s: np.array([[miss(r, g)[0]/float(r['error_px']) for g in G] for r in T if r['photo'][0] == s]) for s in 'ABC'}; px = lambda s, i: rms([miss(r, G[i])[0] for r in T if r['photo'][0] == s])
    for s, n in zip('ABC', ('0044384a', '30b0fa9f', '23160c4b')):
        i = int(np.argmin((E[s]**2).sum(0))); _, _, v, w = miss(next(r for r in T if r['photo'][0] == s), 0); one = [G[int(np.argmin(sum((miss(r, g)[0]/float(r['error_px']))**2 for r in T if r['photo'] == f'{s}.{c}') for g in G))] if 0 else G[int(np.argmin([sum((miss(r, g)[0]/float(r['error_px']))**2 for r in T if r['photo'] == f'{s}.{c}') for g in G]))] for c in 'LR']; print(f'  {n}: {v:.1f} m/s, {w:+.1f} deg/s | best time {1000*G[i]:+.0f} ms, left {1000*one[0]:+.0f}, right {1000*one[1]:+.0f} | miss {px(s, 60):.2f} -> {px(s, i):.2f} px')
    A = np.concatenate(list(E.values())); j = int(np.argmin((A**2).sum(0))); print(f'  one time for all: {1000*G[j]:+.0f} ms, miss A {px("A", j):.2f} B {px("B", j):.2f} C {px("C", j):.2f} px')


def walk():
    bad = {'120a', '120b', '121', '122a', '122b', '214', '215'}; W = [r for r in csv.DictReader(open(D+'walk_eyes_pairs.csv')) if r['cut_u'] and r['id'] not in bad]; K = 1191.528867538475

    def miss(r, s):
        M, t = WALK[r['photo']]; P = lambda *k: (lambda c: np.array([K*c[0]/c[2]+759.5, K*c[1]/c[2]+569.5]))(np.array(M) @ [float(r[x]) for x in k]+t-s); a = P('X', 'Y', 'Z')-[float(r['cut_u']), float(r['cut_v'])]
        if r['X2']:
            d = P('X2', 'Y2', 'Z2')-P('X', 'Y', 'Z'); d /= np.hypot(*d); return [float(a @ [-d[1], d[0]])]
        return a.tolist()
    al = lambda s, w: np.concatenate([miss(r, s) for r in W if r['photo'] in w]); fit = lambda w: least_squares(al, np.zeros(3), args=(w,), loss='soft_l1', f_scale=5., x_scale=.01).x; Z = np.zeros(3); c = lambda s: (1000*s).round(1).tolist()
    print('walk: rows in the cut', len(W)); s = fit('123'); print('  one shift (right, down, ahead) mm', c(s), '| miss', rms(al(Z, '123')).__round__(1), '->', rms(al(s, '123')).__round__(1), 'px, median', np.median(abs(al(Z, '123'))).round(1), '->', np.median(abs(al(s, '123'))).round(1))
    for p in '123':
        s = fit('123'.replace(p, '')); print(f'  photo {p}, shift from the other two {c(s)}: {rms(al(Z, p)):.1f} -> {rms(al(s, p)):.1f} px')
    m = np.array([14.2, -45.2, -19.2])/1000; print("  manual's step, nothing fitted:", ' '.join(f'{p}: {rms(al(Z, p)):.1f} -> {rms(al(m, p)):.1f}' for p in '123'), '| opposite sign', ' '.join(f'{rms(al(-m, p)):.1f}' for p in '123'))


def main(argc: int, *argv: str) -> int:
    trucks(); walk(); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
