#!/usr/bin/env bash
# Use one available GPU for a short decoder trial while the older run benchmarks.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=$1
prior=$2
max_root="${MAX_HOME:-$HOME/vo_max}"
py="${MAX_VENV:-$max_root/venv-cu128}/bin/python"
export PYTHONPATH="$PWD:${MAX_THIRD_PARTY:-$max_root/third_party}" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
for attempt in $(seq 1 140); do
  if grep -q '"phase": "finished' "$prior/status.json"; then exit 0; fi
  if test -s "$out/smoke/decoder/result.json" && test -s "$out/protocol.json"; then break; fi
  sleep 15
done
test -s "$out/smoke/decoder/result.json" || exit 2
"$py" - "$out" "$prior" <<'PY'
import sys
from pathlib import Path

from depthModelMax.v4.common import write_json
from depthModelMax.v5.followup_window import next_window
from depthModelMax.v5.recovery_inputs import read

out, prior = map(Path, sys.argv[1:])
if read(prior / 'status.json')['phase'] != 'reserved final evaluation' or list((out / 'window_jobs').glob('*.json')):
    raise SystemExit(3)
smoke = read(out / 'smoke/decoder/result.json')
if not smoke['checkpoint_reloaded'] or not smoke['pretrained_parameters_updated']:
    raise RuntimeError('decoder smoke did not verify pretrained-weight updates')
deadline = read(out / 'status.json')['deadline']
write_json(out / 'attempts/adapt-vitl.decoder.w0000.json', {'runs': 2, 'priming': True})
name = next_window(out, read(out / 'protocol.json')['plan'], deadline)
if name != 'vitl.decoder.w0000':
    raise RuntimeError('could not reserve the initial decoder trial')
write_json(out / 'early_pilot.json', {'name': name, 'gpu': 0, 'status': 'waiting for idle GPU'})
PY
name=vitl.decoder.w0000
uuid="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$uuid" MAX_GPU_IDS=0 MAX_GPU_UUIDS="$uuid"
rc=6
for attempt in $(seq 1 140); do
  deadline=$(( $(date +%s) + 900 ))
  echo "Priming $name on GPU 0 when available"
  rc=0
  "$py" -m depthModelMax.v5.followup --output "$out" --worker adapt "$name" --deadline "$deadline" >>"$out/logs/adapt-$name.log" 2>&1 || rc=$?
  if [[ $rc != 6 ]]; then break; fi
  sleep 10
done
"$py" - "$out" "$name" "$rc" <<'PY'
import sys
from pathlib import Path

from depthModelMax.v4.common import write_json

out = Path(sys.argv[1])
name = sys.argv[2]
rc = int(sys.argv[3])
write_json(out / 'attempts' / f'adapt-{name}.json', {'runs': 1, 'succeeded': rc == 0, 'early_pilot_exit': rc})
write_json(out / 'early_pilot.json', {'name': name, 'gpu': 0, 'status': 'finished', 'exit': rc})
PY
exit "$rc"
