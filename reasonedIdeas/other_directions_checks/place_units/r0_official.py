"""PU1 gate R0 on the official NYU labelled file (counts only). Writes integer room ids (no names) for our 654 photos."""
import hashlib, json, os, sys
import h5py, numpy as np
MAT = "/freespace/local/" + os.environ["USER"] + "/ml2_nyu/nyu_depth_v2_labeled.mat"
OURS = sorted(int(d) for d in os.listdir("/common/users/" + os.environ["USER"] + "/vo/data/moge_eval/NYUv2") if d.isdigit())
with h5py.File(MAT, "r") as f:
    refs = f["scenes"][0]
    names = ["".join(chr(c) for c in f[r][:].ravel()) for r in refs]
n = len(names); ours = set(OURS)
def split(off):
    test = {names[i + off] for i in OURS if 0 <= i + off < n}
    other = {names[i + off] for i in range(n) if i not in ours and 0 <= i + off < n}
    return len(test), len(test & other)
rows = {off: split(off) for off in (0, 1, -1)}
order = {}
ids = [order.setdefault(names[i], len(order)) for i in OURS]
out = dict(entries=n, distinct=len(set(names)), our_photos=len(OURS), our_min=min(OURS), our_max=max(OURS),
           test_scenes_off0=rows[0][0], shared_off0=rows[0][1], test_scenes_off_plus1=rows[1][0], shared_off_plus1=rows[1][1],
           test_scenes_off_minus1=rows[-1][0], shared_off_minus1=rows[-1][1], photos_per_room=np.bincount(ids).tolist())
ok = n == 1449 and out["distinct"] == 464 and len(OURS) == 654 and rows[0][1] == 0 and min(rows[1][1], rows[-1][1]) >= 100
out["R0"] = "pass" if ok else "FAIL"
json.dump(out, open("r0_official.json", "w"))
json.dump(dict(photos=OURS, room_id=ids), open("nyu_room_ids.json", "w"))   # integer ids only, cluster and scratch only
print({k: v for k, v in out.items() if k != "photos_per_room"}, "rooms", len(set(ids)), "median photos per room", int(np.median(np.bincount(ids))))
