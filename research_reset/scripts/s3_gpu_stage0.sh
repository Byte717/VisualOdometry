#!/usr/bin/env bash
# Session 3 / STAGED_PILOT Stage 0-1 launcher for a GPU host.  NOT RUN ON A GPU YET (no GPU host was available to this session).
#
#   DETACHED (survives SSH logout):   bash research_reset/scripts/s3_gpu_stage0.sh start
#   status / live view (foreground):  bash research_reset/scripts/s3_gpu_stage0.sh status      (add 'follow' to tail the log)
#
# 'start' returns immediately; everything below runs under nohup.  Phases stop at the first failure and the failure stays visible in STATUS.
# Budget guard: the whole run is wrapped in `timeout` (default 5 h wall-clock = the 5 GPU-hour engineering budget on one GPU).
# Environment: reuses VENV (default ./.venv_s3) and creates it only if absent; the shared/system Python is never modified.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN="${S3_RUN_DIR:-$ROOT/DepthModelMax_Research/.scratch/research_reset_s3_gpu}"
VENV="${S3_VENV:-$ROOT/.venv_s3}"
DEVICE="${S3_DEVICE:-cuda}"
BUDGET_S="${S3_BUDGET_SECONDS:-18000}"
CKPT_B="${S3_VITB_CKPT:-$ROOT/DepthModelMax_Research/models/v4_a1/pretrained/model.pt}"
TO="$(command -v timeout || command -v gtimeout || true)"
STATUS="$RUN/STATUS"; LOG="$RUN/stage0.log"; PY="$VENV/bin/python"
mkdir -p "$RUN"

phase() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; echo "== $*" >> "$LOG"; }
fail()  { echo "$(date -u +%FT%TZ) FAILED: $*" >> "$STATUS"; echo "FAILED: $*" >> "$LOG"; exit 1; }

run_all() {
  phase "1/7 preflight (hardware, checkpoint)"
  [ -f "$CKPT_B" ] || fail "MoGe-2 ViT-B checkpoint not found at $CKPT_B (copy it; this launcher never downloads weights)"
  if [ "$DEVICE" = cuda ]; then nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv >> "$LOG" 2>&1 || fail "no usable NVIDIA GPU (set S3_DEVICE=cpu only for a dry run)"; fi
  df -h "$RUN" >> "$LOG" 2>&1
  phase "2/7 environment ($VENV)"
  if [ ! -x "$PY" ]; then
    python3 -m venv --system-site-packages "$VENV" >> "$LOG" 2>&1 || fail "venv"
    "$PY" -m pip install -q --upgrade pip setuptools wheel >> "$LOG" 2>&1
    "$PY" -m pip install -q accelerate h5py OpenEXR pyarrow requests scipy pillow opencv-python-headless click tqdm "numpy<2.1" >> "$LOG" 2>&1 || fail "pip install (inspect $LOG)"
    "$PY" -m pip install -q "git+https://github.com/EasternJournalist/pipeline.git" >> "$LOG" 2>&1 || fail "pipeline package"
  fi
  "$PY" - >> "$LOG" 2>&1 <<'PYEOF' || fail "package import check"
import torch, accelerate, h5py, OpenEXR, pyarrow, pipeline, scipy, requests, cv2
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'accelerate', accelerate.__version__)
PYEOF
  phase "3/7 real sample fetch (range requests, <= 1 GB cap, openly licensed Hypersim/TartanAir only)"
  [ -d "$ROOT/DepthModelMax_Research/.scratch/research_reset_s3_20261219/real" ] || { "$PY" "$ROOT/research_reset/scripts/s3_fetch_samples.py" >> "$LOG" 2>&1 || fail "sample fetch"; }
  phase "4/7 conversion + real-data checks"
  "$PY" "$ROOT/research_reset/scripts/s3_validate_real.py" >> "$LOG" 2>&1 || fail "real-data validation"
  phase "5/7 upstream-vs-port parity on $DEVICE"
  "$PY" "$ROOT/research_reset/scripts/s3_parity.py" 2 2 2 1 "$DEVICE" >> "$LOG" 2>&1 || fail "parity run"
  phase "6/7 engineering tests on $DEVICE"
  "$PY" -u "$ROOT/research_reset/scripts/s3_engineering_validation.py" device="$DEVICE" isolate=1 \
        tests=inference_parity,real_data_loading,forward_backward_and_freeze,accumulation_equivalence,optimizer_and_ema,checkpoint_resume,zoom_consistency_hook,mixed_precision,sanity_learning \
        sanity_steps="${S3_SANITY_STEPS:-300}" >> "$LOG" 2>&1 || fail "engineering tests (see experiments/S3_engineering/${DEVICE}_results.json)"
  phase "7/7 throughput / memory grid (bs 2,4,8; gradient checkpointing on/off; bf16 mixed precision on cuda)"
  for BS in 2 4 8; do for GC in 0 1; do
    "$PY" -u "$ROOT/research_reset/scripts/s3_engineering_validation.py" device="$DEVICE" isolate=1 tests=throughput_memory bs=$BS gc=$GC tokens=1200,2400,3600 tp_steps=8 precision=$([ "$DEVICE" = cuda ] && echo mixed_bf16 || echo fp32) >> "$LOG" 2>&1
    cp "$ROOT/research_reset/experiments/S3_engineering/${DEVICE}_results.json" "$RUN/${DEVICE}_results_grid_bs${BS}_gc${GC}.json" 2>/dev/null
  done; done
  phase "DONE (results: research_reset/experiments/S3_engineering/${DEVICE}_results.json and $RUN/*grid*.json)"
}

case "${1:-}" in
  start)
    if [ -f "$RUN/PID" ] && kill -0 "$(cat "$RUN/PID")" 2>/dev/null; then echo "already running (PID $(cat "$RUN/PID")); use: $0 status"; exit 0; fi
    : > "$STATUS"; : > "$LOG"
    [ -n "$TO" ] || echo "$(date -u +%FT%TZ) WARNING: no timeout/gtimeout command; the wall-clock budget guard is NOT active" >> "$STATUS"
    nohup bash -c "${TO:+$TO $BUDGET_S} bash '$0' __run; rc=\$?; echo \"\$(date -u +%FT%TZ) EXIT rc=\$rc \$([ \$rc = 124 ] && echo '(wall-clock budget reached)')\" >> '$STATUS'" > /dev/null 2>&1 &
    echo $! > "$RUN/PID"
    echo "started detached (PID $!). It is safe to log out. Monitor with:  bash $0 status"
    ;;
  __run) run_all ;;
  status)
    echo "--- phases"; cat "$STATUS" 2>/dev/null || echo "(not started)"
    echo "--- running: $( [ -f "$RUN/PID" ] && kill -0 "$(cat "$RUN/PID")" 2>/dev/null && echo yes || echo no )"
    echo "--- last log lines"; tail -n 15 "$LOG" 2>/dev/null
    [ "${2:-}" = follow ] && tail -f "$LOG"
    ;;
  *) echo "usage: $0 start | status [follow]"; exit 2 ;;
esac
