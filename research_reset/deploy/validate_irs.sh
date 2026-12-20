#!/usr/bin/env bash
# Validate the IRS adapter on the archive YOU downloaded manually (OneDrive link in https://github.com/HKBU-HPML/IRS).  CPU only, a few minutes, writes
# experiments/S4_real_data/IRS.json and figures/fig_s4_IRS.png.  Extract the archive first; the directory must contain <Category>/<Scene>/{l,r,d,n}_NNNNN.{png,exr}.
#   usage: validate_irs.sh /path/to/extracted/IRS_sample
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_venv
SRC="${1:?usage: validate_irs.sh <extracted IRS directory>}"
ROOT_TMP="$RR_HOME/irs_validation"; rm -rf "$ROOT_TMP"; mkdir -p "$ROOT_TMP/raw"; ln -s "$(cd "$SRC" && pwd)" "$ROOT_TMP/raw/irs"
py -W ignore -m research_reset.prep.cli run --root "$ROOT_TMP" --mode sample --datasets IRS --keep-raw
py -W ignore -m research_reset.prep.cli validate --root "$ROOT_TMP" --mode sample --datasets IRS --keep-raw
py - <<PY
import json
d = json.load(open("$REPO/research_reset/experiments/S4_real_data/IRS.json"))
for f in d['frames']:
    print(f['sample'], 'fov %.1f' % f['fov_x_deg'], 'depth', f['depth_m'], 'model fov ratio', f['model_consistency']['fov_ratio'], 'depth ratio', f['model_consistency']['median_depth_ratio_pred_over_gt'], 'plane test', f.get('plane_test'))
PY
