"""Skeptic recheck of B07 (Table S5 'What is left'): own implementation of the MoGe loader's target rectangle (dataloader.py:150-177,
written fresh, NOT importing code/x16/cutouts.py), then several measures of 'share kept' for the stored most-common cameras
(experiments/X16_benchmark_cutouts/cutouts.out.txt). Also a cross-check against cutouts.view() itself.
Measures: code = w*h/(H*V) (mixed planes); pix = target mapped back into the stored photo (= original depth-1 plane);
turned = w*h / area of photo outline on the turned plane; solid = solid angle ratio; ang = product of angular extents (deg x deg).
Reads only stored text; writes nothing. usage: py.sh check.py"""
import ast
import re
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SIZE = dict(NYUv2=(640, 480), KITTI=(750, 375), ETH3D=(2048, 1365), DDAD=(1400, 700), DIODE=(1024, 768), HAMMER=(1664, 832)) | {'iBims-1': (640, 480)}


def rot_to_axis(d):
    """rotation taking unit d to z (Rodrigues as utils3d.rotation_matrix_from_vectors)."""
    z = np.array([0., 0., 1.]); v = np.cross(d, z); c = float(d @ z); s = np.linalg.norm(v)
    if s < 1e-15: return np.eye(3)
    k = v/s; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3)+s*Kx+(1-c)*Kx@Kx


def loader_rect(K, asp):
    H, V = 1/K[0, 0], 1/K[1, 1]; th = min(H, V*asp); tv = th/asp
    Ki = np.linalg.inv(K); d = Ki @ np.array([.5, .5, 1.]); d /= np.linalg.norm(d); R = rot_to_axis(d)
    C = np.c_[np.array([[0, 0], [0, 1], [1, 1], [1, 0]], float), np.ones(4)] @ (Ki.T @ R.T); C = C[:, :2]/C[:, 2:]
    wh, wv = H, V
    for i in range(4):
        a, e = C[i-1], C[i]-C[i-1]; xs = []
        for s in (np.array([asp, 1.]), np.array([asp, -1.])):
            M = np.array([s, -e]).T
            if abs(np.linalg.det(M)) > 1e-12: xs.append(s*np.linalg.solve(M, a)[0])
        if xs: X = np.array(xs); wh, wv = min(wh, 2*np.abs(X[:, 0]).min()), min(wv, 2*np.abs(X[:, 1]).min())
    w, h = min(th, wh), min(tv, wv)
    return np.degrees(np.arccos(d[2])), w, h, R, C, H, V


def poly_area(c): x, y = c[:, 0], c[:, 1]; return .5*abs(x @ np.roll(y, -1)-y @ np.roll(x, -1))


def measures(K, asp):
    deg, w, h, R, C, H, V = loader_rect(K, asp); Ki = np.linalg.inv(K)
    T = np.array([[-w/2, -h/2, 1], [w/2, -h/2, 1], [w/2, h/2, 1], [-w/2, h/2, 1]])
    B = T @ R @ K.T; B = B[:, :2]/B[:, 2:]; pix = poly_area(B)                    # R^-1 = R^T; row-vector form p @ R == (R^T p)^T
    turned = w*h/poly_area(C)
    n = 1000; g = (np.arange(n)+.5)/n
    X, Y = np.meshgrid((g-.5)*w, (g-.5)*h); om_t = (w*h/n/n/(1+X**2+Y**2)**1.5).sum()
    U, W_ = np.meshgrid(g, g); P = np.stack([U, W_, np.ones_like(U)], -1) @ Ki.T; om_p = (H*V/n/n/(P[..., 0]**2+P[..., 1]**2+1)**1.5).sum()
    cx, cy = K[0, 2], K[1, 2]; fx, fy = K[0, 0], K[1, 1]
    ah = np.arctan(cx/fx)+np.arctan((1-cx)/fx); av = np.arctan(cy/fy)+np.arctan((1-cy)/fy)
    ang = (2*np.arctan(w/2))*(2*np.arctan(h/2))/(ah*av)
    return deg, w*h/(H*V), pix, turned, om_t/om_p, ang


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code/x16'); import cutouts
    print('set      | turn | code(own impl) | code(cutouts.view) | pixel share | turned plane | solid angle | angular product')
    for ln in open(f'{RA}/experiments/X16_benchmark_cutouts/cutouts.out.txt'):
        s = ln.split(':')[0]
        if s not in SIZE: continue
        W, Hh, fxp, fyp, ox, oy = ast.literal_eval(ln.split('px): ')[1].strip())
        K = np.array([[fxp/W, 0, (W/2+ox)/W], [0, fyp/Hh, (Hh/2+oy)/Hh], [0, 0, 1]]); asp = SIZE[s][0]/SIZE[s][1]
        deg, code, pix, turned, solid, ang = measures(K, asp); cv = cutouts.view(K, asp)[3]
        print(f'{s:8s} | {deg:4.2f} | {code:.4f} -> {round(100*code)} | {cv:.4f} | {pix:.4f} -> {round(100*pix)} | {turned:.4f} -> {round(100*turned)} | {solid:.4f} -> {round(100*solid)} | {ang:.4f} -> {round(100*ang)}')
    # DDAD-like synthetic: most common DDAD camera geometry, vertical offset scaled so the turn is 6.84 deg (median of the set)
    W, Hh, fxp, fyp = 1936, 973, 1057.1, 1056.0
    for oy in (102.7, 127.0, 160.0):
        K = np.array([[fxp/W, 0, .5-2.8/W], [0, fyp/Hh, (Hh/2+oy)/Hh], [0, 0, 1]])
        deg, code, pix, turned, solid, ang = measures(K, 2.0)
        print(f'DDAD-like oy={oy:5.1f} turn {deg:.2f}: code {code:.4f}, pixel {pix:.4f}, turned {turned:.4f}, solid {solid:.4f}, ratio pix/code {pix/code:.4f}, turned/code {turned/code:.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
