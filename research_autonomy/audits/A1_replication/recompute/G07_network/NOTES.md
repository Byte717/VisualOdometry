# G07_network: blind recomputation notes

89 rows: 87 computed, 2 cannot (L478.2, L478.3). Values: `recomputed.json`. Raw outputs: `out_*.json`. Scripts: `common.py`, `fit_constant.py`, `bench.py`, `gate.py`, `lobo.py`, `lobo_drop_refit.py`, `small_net.py`, `counts.py`, `assemble.py`. All runs were CPU only, each under 20 s.

## Data
- `results/r4_C1/runs/{b0,b1,b2}/panel/<set>.jsonl`: one record per photo. `e_old` is our own MoGe-2 run, and it is identical in every file. `e_new` is the trained network, one file per random start. `panel/` holds photos prepared like the training photos (S4, PROTOCOL Amendment 5), and this is the primary input. `panel_orig/` is an alternative.
- `results/r4_C1/runs/*/gate.jsonl`: one record per view at the check (`gate`) and early-stopping (`stop`) places. `e_old` is MoGe-2 at a reduced setting. `v=0` marks full views: these reproduce the step-0 stop errors in `log.jsonl`.
- `results/dimed_errors/errors_44runs.npz`: the published MoGe-2 run (`moge2`).
- Copied from iLab into this folder:
  - the per-view training index (`ilab_index/`, from `/freespace/local/$USER/train/c1/*/index.jsonl`)
  - the per-photo records of the small network (`ilab_blockD/`, from `/common/users/$USER/vo/blockD.tar`)

## Places
Places follow section 3.1:
- NYUv2: photo number // 8
- DDAD: frame number // 80
- DIODE: scan
- iBims-1: photo
- HAMMER: scene number
- KITTI: drive
- ETH3D: scene
- ZEDD: photo
- RELLIS-3D and FIORD: the stored scene

The resulting place counts match Table 4 on all ten sets (157, 28, 10, 100, 50, 20, 7, 46, 20, 4), for both our panel files and the published file.

## Estimators
- A is the mean over sets, then over places within a set, then over photos within a place, of |e|. Gain = 100 (1 − A_model / A_ref).
- Intervals redraw places within each set, with the same draw for both models. They use the percentile method with 10 seeds × B = 1000, and report the mean and sd over seeds.

## Readings (decided from the text before comparing)
- **The constant .0407.** Fitted as the argmin of the weighted mean |e + k| over the 165 stop places: families equal (7, CARLA included), places equal, views equal, full views only. This gives .040744. Alternatives are in the row.
- **Three random starts.** Combined per photo as the mean over starts of |e| (PROTOCOL Amendment 2). The paper does not say how they are combined.
- **Leave-one-benchmark-out and hindsight constants.** Fitted with the same weighted L1 criterion. Primary: the constants stay fixed in the redraws. Refitting them in each draw is given as an alternative; it changes only the interval.
- **L261.10 and L261.12.** These use the published run, because the sentence continues the published-run sentence. Our own run is given as an alternative.
- **Table S3, FIORD.** The paper does not call these intervals exact, so the primary interval is a random redraw. An exact enumeration of all 256 draws is in `lo_alts`/`hi_alts`.
- **Check places.**
  - Full views only, so the "views left out" use full views.
  - "Left out" applies the drop rule of PROTOCOL Amendment 2: al ≥ .25 or |e| ≥ 1. This rule reproduces exactly which check and stop views are missing from `gate.jsonl`.
  - The ARKitScenes poster leak removes the 24 listed views. Removing the 17 homes is an alternative.
- **Small network.** The "older, finer" places are the scene field stored in the Block D records (NYUv2 654, DDAD 905, DIODE 6, HAMMER 29). Sign: positive = worse.
- **Slopes.** Weighted least squares of the network's correction (mean e_new − e_old) on the needed correction (−e_old). Both are centred on their set or family mean, and the weights are the paper's weights. At check places: 7 families, full views.
- **Training places (2,295).** Counted as training-role places in the iLab index with at least one view that survives the drop rule: 2,306. Without the drop it is 2,348; with a kept full view it is 2,291.
- **L478.4, L478.5, L478.w2.** Share of full views dropped at check places, all seven families. Four families lose views: CARLA .4%, TartanAir V2 3.7%, MetricScenes 7.8%, PanoInfinigen 7.9%. Alternatives are in the rows.
- **L267.w1.** Only the number of sources tested (three Stage-1 record sets, with the two B2 models counted as one source) and the absence of any later-stage record were checked. The stop statistics were not recomputed.

## Cannot
- **L478.2 (.0469).** This needs MoGe-2 errors at its normal setting at the stop places. Only reduced-setting errors are stored, in `gate.jsonl` and the iLab index, and the two agree with each other.
- **L478.3 (1.4%).** This needs the 12 input shapes and the rule that assigns a view to one, which are in code, plus the per-sample training draws.

## Files read
These are listed in `recomputed.json`, field `files_read`. Not opened:
- NUMBERS.md, any code of the repository, any `*.out.txt`
- RESULT, verdict and audit files; `recount/`, `corr.json`
- `results/r4_B/score/`
- the contents of `block_d.json` (keys only)

Two files I opened hold aggregates that are not printed values:
- `best.json` of b0 (early-stopping macro)
- the head and tail of `log.jsonl` of b0 (per-family stop errors)
