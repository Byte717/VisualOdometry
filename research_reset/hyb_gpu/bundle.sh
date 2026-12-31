#!/usr/bin/env bash
# Run on the Mac: copy exactly what the GPU machine needs (about 3.4 GB), with a SHA-256 list that `run.sh start` verifies.
#   bundle.sh user@host:hyb221      into ~/hyb221 on that machine (or a local folder); run it again to resume or update
#                                   (update only after `run.sh stop` there: a run does not start an arm on changed code)
#   bundle.sh --list                only print the file list
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] || { echo "usage: bundle.sh user@host:dir | local dir | --list" >&2; exit 2; }
DEST="$1"
SUMS=research_reset/hyb_gpu/BUNDLE.sha256
CAMP=DepthModelMax_Research/campaigns/v5_macos_20261216
VOD=DepthModelMax_Research/.scratch/v5_macos_20261216/vod
NATIVE="$VOD/data/native"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

files() {
  echo research_reset/__init__.py
  for d in configs data deploy evaluation hyb_gpu models prep third_party training vodepth; do
    find "research_reset/$d" -type f ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' ! -name '*.pyc' ! -name .DS_Store ! -name 'BUNDLE.sha256*'
  done
  echo AGENTS.md                                     # the rules that hyb_gpu/CLAUDE.md refers to
  echo "$CAMP/experiments/VOD-PREREG.md"             # the registered plan: Amendments 38 and 39
  echo "$CAMP/manifests/vod_cohort_plan_a1.candidates.jsonl"   # group roles, for tests/test_data.py
  echo "$CAMP/session_reports/hyb221_export_check/build.json"
  echo "$CAMP/experiments/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/per_image.csv"
  echo "$CAMP/experiments/VOD-E003_teacher_baselines/L1200_dev/per_image.csv"
  echo "$CAMP/experiments/VOD-E003_teacher_baselines/B1200_dev/per_image.csv"
  echo "$VOD/exports/HYB221_opencheck_20261225/hyb221.pt"
  echo "$VOD/weights/moge-2-vitl-normal/model.pt"
  echo "$VOD/weights/moge-2-vitb-normal/model.pt"
  echo "$NATIVE/frames.jsonl"
  find "$NATIVE" -type f -name '*.npz'
}
files | LC_ALL=C sort > "$TMP/files"
if grep -Ei 'apikey|recovery-code|credential|secret|id_rsa|id_ed25519|\.pem$|\.env$|(^|/)\.netrc$' "$TMP/files"; then echo "refused: the list holds a file that looks like a credential" >&2; exit 3; fi
while IFS= read -r f; do [ -f "$f" ] || { echo "missing: $f" >&2; exit 3; }; done < "$TMP/files"
if [ "$DEST" = --list ]; then cat "$TMP/files"; exit 0; fi

echo "$(wc -l < "$TMP/files" | tr -d ' ') files; computing SHA-256"
if command -v shasum > /dev/null; then SHA=(shasum -a 256); else SHA=(sha256sum); fi
mkdir -p "$TMP/stage/$(dirname "$SUMS")"            # made outside the tree, so this never touches a list already here
tr '\n' '\0' < "$TMP/files" | xargs -0 "${SHA[@]}" > "$TMP/stage/$SUMS"
rsync -a "$TMP/stage/" "$DEST/"                    # the list goes first: a copy that stops halfway fails the check at start
rsync -a --partial --progress --files-from="$TMP/files" ./ "$DEST/"
echo
echo "Copied. Now, on the GPU machine, in the folder you copied to:"
echo "  bash research_reset/hyb_gpu/run.sh start --accept-licences"
