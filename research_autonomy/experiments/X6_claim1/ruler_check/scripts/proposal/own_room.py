import gate, numpy as np
t = gate.t
for s in range(4):
    G = np.random.default_rng(40+s); S = t.room(G); r = t.photo_row(); P = t.sprinkle(S, 15, G); P = P[P[:, 2] > .2]; img = t.see(r, S, np.eye(3), np.zeros(3))[1]; print(s, {n: (lambda y: (y[1], gate.answer(y[0])))(gate.scores(P+np.array(d), r, img)) for n, d in dict(right=(0, 0, 0), down=(0, .25, 0), up=(0, -.25, 0), ahead=(0, 0, .25), back=(0, 0, -.25), side=(.25, 0, 0)).items()})
