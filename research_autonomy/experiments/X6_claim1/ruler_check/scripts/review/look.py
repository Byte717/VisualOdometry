import sys, time, numpy as np, cv2; import w
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/code'); import x6_truth as t
O = []
for k, l in zip(w.FOOT+w.ROAD, ('day', 'day', 'day', 'blur', 'day', 'day', 'night')):
    a = time.time(); S = w.scene(k, int(sys.argv[1]), l); b = time.time(); r, im, m, P, true = S[0]; E, N = t.edge_points(P, r); G = t.cells(P, np.zeros(len(P), bool), r)[0]; h = np.isfinite(G[0]); e = np.log(G[0][h]/true(G[1][h], G[2][h]))
    print(k, l, f'{b-a:.1f} s, points {len(P)}, outlines {len(E)}, truth cells {h.mean():.2f}, median |ln error| {np.nanmedian(abs(e)):.4f}, 90% {np.nanquantile(abs(e), .9):.3f}, photo contrast {im.std():.0f}', flush=True)
    K = np.array(r['K']); q = im.copy(); [cv2.circle(q, (int(K[0, 0]*x/z+K[0, 2]), int(K[1, 1]*y/z+K[1, 2])), 1, (255, 0, 255), -1) for x, y, z in E]; O.append(np.concatenate([cv2.resize(im, (560, 420)), cv2.resize(q, (560, 420))]))
O += [np.zeros_like(O[0])]; cv2.imwrite('look.png', np.concatenate([np.concatenate(O[:4], 1), np.concatenate(O[4:], 1)]))
