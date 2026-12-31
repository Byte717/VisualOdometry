#!/bin/bash
# GPU smoke of the models added to models.py on 2026-12-28 (nextgen/EXTRA_MODELS.md): 20 photos of the X38 smoke shard per model and camera, through label.py,
# with the L siblings and MoGe-2 run on the same card as references (timings of different cards are not comparable).
# usage (cluster): sbatch -J ng_extra_y6 -w <host> -t 00:45:00 $VO/code/ra/gpu.sbatch bash <code dir>/nextgen/extra_models_smoke.sh <code dir> [<staged shard> [<root>]]
#   <staged shard>: a copy of the smoke shard on /common (e.g. /common/users/$USER/tmp_y6/shard-000000.tar) for a host whose /freespace lacks it; checked, copied, then deleted.
#   <root>: where images and labels go (default /freespace/local/$USER/ng_smoke_y6; a lab desktop has no /freespace).
#   K runs use a made-up 60 degree field of view (--smoke-fov 60): they test K mode, they are not K labels.
C=${1:?code dir}; G=${2:-}; cd "$C" || exit 2
S=${3:-/freespace/local/$USER/ng_smoke_y6}; mkdir -p $S/images
if [ -n "$G" ] && [ ! -f $S/images/shard-000000.tar ]; then
  cp "$G" $S/images/shard-000000.tar.part && cmp "$G" $S/images/shard-000000.tar.part && mv $S/images/shard-000000.tar.part $S/images/shard-000000.tar || exit 2
fi
if [ -n "$G" ]; then sha256sum $S/images/shard-000000.tar; rm -f "$G" && rmdir --ignore-fail-on-non-empty "$(dirname "$G")"; echo "staging copy removed"; fi
[ -f $S/images/shard-000000.tar ] || { [ -f /freespace/local/$USER/ng_smoke/images/shard-000000.tar ] && ln -sfn /freespace/local/$USER/ng_smoke/images/shard-000000.tar $S/images/shard-000000.tar; }
L="--shards 0:1 --root $S --device cuda --limit 20"
for t in unik3d_s unik3d_b unidepth_v2_s unidepth_v2_b da3metric_l moge3 unik3d unidepth_v2 moge2; do
  echo "== $t $(date -Is)"
  python nextgen/label.py --teacher $t --cam U $L; echo "label U exit $?"
  case $t in unidepth_v2) ;; *) python nextgen/label.py --teacher $t --cam K $L --smoke-fov 60; echo "label K exit $?";; esac
done
echo "== moge3 bf16 $(date -Is)"; mkdir -p $S/bf16; ln -sfn $S/images $S/bf16/images
python nextgen/label.py --teacher moge3 --cam U --shards 0:1 --root $S/bf16 --device cuda --limit 20 --dtype bf16
echo "== checks $(date -Is)"
python nextgen/shards.py check $S/labels/* $S/bf16/labels/*
for p in "unik3d_s_U unik3d_U" "unik3d_b_U unik3d_U" "unidepth_v2_s_U unidepth_v2_U" "unidepth_v2_b_U unidepth_v2_U" "moge3_U moge2_U" "moge3_K moge2_K" "da3metric_l_K moge2_K" "da3metric_l_K unik3d_K"; do
  set -- $p; python nextgen/shards.py parity $S/labels/$2 $S/labels/$1
done
python nextgen/shards.py parity $S/labels/moge3_U $S/bf16/labels/moge3_U
echo "== moge3 refiner and parameter counts $(date -Is)"
python - "$S/images/shard-000000.tar" <<'EOF'
import sys, numpy as np
sys.path[:0] = ['.', 'nextgen']; import models, shards
m = models.load('moge3', 'cuda'); print('moge3 params', sum(p.numel() for p in m.m.parameters()), 'refiner', sum(p.numel() for p in m.m.refiner.parameters()), flush=True)
d = []
for key, g in shards.iter_members(sys.argv[1]):
    if 'jpg' not in g: continue
    rgb = shards.decode_jpg(g['jpg']); a = m.predict(rgb, refine_steps=0)['depth']; b = m.predict(rgb)['depth']; ok = np.isfinite(a) & np.isfinite(b); r = np.log(b[ok]/a[ok])
    d.append((float(np.median(r)), float(np.quantile(np.abs(r), .9))))
    if len(d) == 5: break
print('moge3 refine 3 vs 0 (5 photos, U): median ln(d3/d0) per photo', [round(x, 4) for x, _ in d], '; p90 |ln(d3/d0)| per photo', [round(y, 4) for _, y in d], flush=True)
EOF
