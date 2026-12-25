"""PU2: room TYPE of each of our 654 NYUv2 photos from NYU official labelled file. Integer ids only; counts printed."""
import json, os, re
import h5py
MAT = "/freespace/local/" + os.environ["USER"] + "/ml2_nyu/nyu_depth_v2_labeled.mat"
OURS = sorted(int(d) for d in os.listdir("/common/users/" + os.environ["USER"] + "/vo/data/moge_eval/NYUv2") if d.isdigit())
with h5py.File(MAT, "r") as f:
    names = ["".join(chr(c) for c in f[r][:].ravel()) for r in f["scenes"][0]]
types = [re.sub(r"_\d+[a-z]?$", "", n) for n in names]
t = [types[i] for i in OURS]
order = {}
ids = [order.setdefault(x, len(order)) for x in t]
runs = {}
for k, x in enumerate(ids):
    if k == 0 or ids[k-1] != x:
        runs[x] = runs.get(x, 0) + 1
single = sum(1 for v in runs.values() if v == 1)
json.dump(dict(photos=OURS, type_id=ids), open("nyu_type_ids.json", "w"))
print(json.dumps(dict(test_photos=len(OURS), types=len(order), type_runs_along_test_order=sum(runs.values()), types_in_one_run=single,
                      photos_in_single_run_types=sum(1 for x in ids if runs[x] == 1), photos_per_type_min=min(ids.count(x) for x in set(ids)), photos_per_type_max=max(ids.count(x) for x in set(ids)))))
