"""Compare cutouts.view() 'kept' (tangent-plane area ratio) with the share of stored-photo pixels inside the loader's target (back-projected quad area), and with solid-angle share."""
import sys
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code/x16')
from cutouts import view, SIZE

# most common camera per set from cutouts.out.txt: (W, H, fx, fy, cx-W/2, cy-H/2)
CAM = {'NYUv2': (624, 464, 518.9, 519.5, 5.6, 13.7), 'KITTI': (1242, 375, 721.5, 721.5, -10.9, -14.1), 'ETH3D': (2048, 1366, 1127.6, 1127.8, 4.9, -1.1),
       'DDAD': (1936, 973, 1057.1, 1056.0, -2.8, 102.7), 'DIODE': (1024, 768, 1321.4, 1321.7, 0, 0), 'HAMMER': (1856, 832, 1322.8, 1318.2, 24.4, 17.6), 'iBims-1': (640, 480, 559.6, 558.1, 42.4, 2.5)}


def rot(K):
    Ki = np.linalg.inv(K); d = Ki @ [.5, .5, 1]; d /= np.linalg.norm(d); v = np.cross(d, [0, 0, 1]); c = d[2]
    S = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+S+S @ S/(1+c)


def solid(K, R, w, h, n=600):
    # solid angle of target rectangle in turned plane and of photo in original plane, by grid sum
    xs = (np.arange(n)+.5)/n
    X, Y = np.meshgrid((xs-.5)*w, (xs-.5)*h); tgt = (w*h/n/n/(1+X**2+Y**2)**1.5).sum()
    Ki = np.linalg.inv(K); U, V = np.meshgrid(xs, xs); P = np.stack([U, V, np.ones_like(U)], -1) @ Ki.T; a = abs(Ki[0, 0]*Ki[1, 1])/n/n
    full = (a/(P[..., 0]**2+P[..., 1]**2+1)**1.5).sum(); return tgt/full


for s, (W, H, fx, fy, ox, oy) in CAM.items():
    K = np.array([[fx/W, 0, (W/2+ox)/W], [0, fy/H, (H/2+oy)/H], [0, 0, 1]]); tw, th = SIZE[s]
    deg, w, h, kept = view(K, tw/th); R = rot(K)
    c = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]]) @ np.linalg.inv(R).T @ K.T; c = c[:, :2]/c[:, 2:]
    x, y = c[:, 0], c[:, 1]; pix = .5*abs(np.dot(x, np.roll(y, 1))-np.dot(y, np.roll(x, 1)))
    print(f'{s:8s} turn {deg:5.2f}  kept(code) {kept:.4f}  pixel share {pix:.4f}  solid-angle share {solid(K, R, w, h):.4f}  corners in photo {bool((c >= -1e-9).all() and (c <= 1+1e-9).all())}')
