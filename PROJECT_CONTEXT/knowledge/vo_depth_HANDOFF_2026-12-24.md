Here's a handoff you can paste into another model:

---

# Project context: monocular metric depth, VO-Depth campaign (as of 2026-12-24)

## 1. Who and what
- **Repo:** `/Users/Shared/Code/Projects/VisualOdometry` (git, branch `main`, git user Byte717).
- **Goal:** predict metric depth from a single image and beat or match established models such as MoGe-2, Depth Pro and UniDepth on standard benchmarks. The owner's words: "i just want to beat the established models on benchmarks, thats it".
- **Hard constraints from the owner:**
  - **Size:** the model must be at least 25% smaller than the teacher. Memory is the main concern; less compute is a bonus.
  - **No quantization.**
  - **Original architecture.** Do not copy a model, do not name anything after MoGe, and do not just trim a big model ("thats lazy"). Teachers and baselines are allowed. Borrowing elements, distillation, pruning and tied (looped) layers are allowed, but the new parts must carry the result.
  - **Build things.** No analysis-only plans.
  - **One write-up file.** All ideas and write-ups go in `reasonedIdeas/REASONED_IDEAS.md` (about 5,700 lines, uncommitted). No side reports.
- **Repo rules (AGENTS.md):**
  - Activate `/Users/Shared/Code/Globals/globalEnv/bin/activate` before any Python.
  - Never open credential files (`Globals/apikeys.txt`, recovery codes).
  - Never use ground-truth depth at test time.
  - Leave V2/V3/V4 unchanged.
  - Do not commit or push without the owner's OK. Nothing has been committed this session.
  - Run one heavy job at a time and monitor memory.
  - Log every result in the campaign records.
  - Never invent metrics.
  - Never accept licences for the owner. The owner accepted the dataset licences themselves.
- **This session's permissions:**
  - The owner allows tests on this Mac. It is an Apple Silicon machine using MPS; the owner says it's free and intense compute is OK.
  - Downloads are capped at 5.4 GB, must be logged in the ledger, and must be deleted afterwards.
  - GPU (Lambda) work needs the owner's approval.

## 2. Teacher and baselines
- **Teacher:** MoGe-2 ViT-L.
  - 330,901,544 params; weights licensed CC BY-NC-SA.
  - T_off = 3600 tokens: the pinned code matches upstream 74fbce05 (resolution_level 9, num_tokens_range [1200, 3600]).
- **Size cap:** ≤ 248,176,158 params (75% of the teacher).
- **Scaling-law worry:** error ∝ N^-0.12 to 0.125 in unknown-intrinsics mode (U) and N^-0.194 in known-intrinsics mode (K). Shrinking with the same recipe predicts about +7% error at 191M params. So we need a better recipe, not just a smaller copy.

## 3. Our architecture: VO-Depth (Round 15)
- **Trunk:** initialised from DINOv2-L.
  - **T22 tying:** blocks B0 and B23 stay untied. The middle blocks become 10 tied pairs, each with a private LoRA (r=32, taken from the SVD of the pair difference). 2 blocks are dropped.
  - **Variants:**
    - T24: no drops.
    - F9: 9 pairs over B1–B18; with r=64 it is 237.15M params.
    - I3 alignment: Hungarian matching plus Procrustes before averaging a pair.
    - 2r split: the two private LoRAs take singular components 1..r and r+1..2r.
- **Original parts (what must carry the result):**
  - our own ConvNeXt decoder;
  - a focal head that predicts σ (uncertainty);
  - a scale module with 64 anchors;
  - strip-based decoder memory (R3-6);
  - a low-rank shared MLP (R3-2).
- **Size:** T22 is 190,983,055 params.

## 4. Idea pipeline status
- **Round 16:**
  - Model capacity is not the wall; the scaling line is.
  - Only metadata that is not a function of the pixels can lower the error floor.
  - Survivors: C1-lite, C2 robust EXIF, C5 focus distance, D1 kNN teacher-residual retrieval bank.
- **Round 17:** five rounds produced 119 ideas.
  - 6 kept outright, 89 kept in weakened form, 24 killed.
  - 20 recipes; none reached p ≥ 0.40.
  - Best recipe: VO-Depth-F9K-v3 at p≈0.15. This is an estimate, not a measurement.
  - Conclusion: measure the unknowns that decide things:
    - **H_K:** the teacher's in-family advantage in K mode. Bands: UB<0.9%, UB<1.3%, LB≥1.62%, LB≥1.93%.
    - **P1f heal closure:** rule 6 requires closure ≥ 0.7.
    - **λ:** the worth of one tied-layer application.
    - **Memory model:** M1 vs M3.
- **Parity bar:** the one-sided 95% upper bound of the mean per-family log(AbsRel ratio) must be ≤ log 1.02 under both U and K, and no family may be worse than 1.10×.

## 5. Code built this session: `research_reset/vodepth/` (232 tests pass)
| File | What it does |
|---|---|
| `assets.py` | Budget ledger (5.4e9 B cap). Scratch folder: `DepthModelMax_Research/.scratch/v5_macos_20261216/vod/` |
| `cohort.py` | Subcommands plan, fetch and check. Takes `--role-cap` (added by me; it mutates ROLE_CAP) |
| `teacher_eval.py` | Subcommands run and analyze. MIN_PIXELS 50, joint ≤0.4 MP grid, H_K estimands, bootstrap, bands |
| `tying.py`, `p1.py` | Tying tests p1a (exactness, CPU float64), p1b (skip), p1c (fidelity, with I3, the 2r split and F8), p1d (ridge probe) |
| `memprofile.py` | Subcommands params, profile, sweep and teacher |

- **Code snapshot:** `experiments/VOD-code_snapshots/vodepth_20261224T1703.tgz`. It was taken before the role-cap edit.

## 6. Campaign records
- **Folder:** `DepthModelMax_Research/campaigns/v5_macos_20261216/`
  - RULES.md (owner messages quoted verbatim)
  - CURRENT_STATE.md
  - results.csv
  - events.jsonl
  - `experiments/VOD-PREREG.md`: preregistration, with Amendment 1 raising role caps to 1 GB, recorded before any data were seen.
  - `VOD-PASS_MARKS.md`
- **Decisions file:** `research_autonomy/DECISIONS.md`
  - D98: owner approvals.
  - D99: campaign start.

## 7. Results so far
**VOD-E001: memory profile, complete.** Random-weight students vs the real teacher, 480×640 input, MPS fp32.

| Model | Tokens | Allocated (GB) | Driver (GB) |
|---|---|---|---|
| Teacher L | 1200 | 1.636 | 2.320 |
| Teacher L | 3600 | 2.181 | 3.891 |
| T22 dense | 1200 | 1.283 (0.78×) | 2.384 (1.03×) |
| **T22 strips** | 1200 | **0.967 (0.59×)** | **1.310 (0.56×)** |
| F9-r64 strips | 1200 | 1.152 (0.70×) | 2.417 (1.04×) |

- Verdict: M3, memory follows activations (k=2.34). The decoder is the peak in every student run.
- Driver memory grows in heaps of about 1.07 GB, so whether a configuration passes depends on where it lands against that step.

**VOD-E002: assets, complete.**
- Weights:
  - MoGe-2 L (1.32 GB, sha 280741fd)
  - DINOv2-L (about 1.22 GB)
  - MoGe-2 B (419 MB, sha 16b8110e)
  - DINOv2-B, reused from the pre-existing `~/.cache/torch/hub` (do not delete)
- Cohort: 236 frames, 0 failures.

| Split | ARKitScenes | Argoverse2 | Taskonomy |
|---|---|---|---|
| dev_select | 32 frames / 8 groups | 36 / 9 | 36 / 9 |
| train | 44 / 11 | 44 / 11 | 44 / 11 |

- Ledger total: 4.93 GB of 5.4 GB.
- Frames file: `.../vod/data/native/frames.jsonl`.

## 8. Next steps (in order)
1. **Smoke test.** Run a 6-frame teacher smoke test with `teacher_eval run --model vitl --tokens 3600 --limit 6`. Its outcome is unknown because the session cut off mid-run.
2. **VOD-E003 teacher baselines.** Each row runs MPS fp32 in a fresh process with memory logging; 4 h cap in total.
   1. L@3600 dev_select
   2. L@1200 dev_select
   3. L@1200 train
   4. L@3600 train
   5. L@1800 dev_select
   6. B@3600 dev_select
   7. B@1200 dev_select

   Then run `teacher_eval analyze --t-off 3600` to get the H_K band and the T* rule.
3. **VOD-E004 tying tests:** p1a–p1d.
4. **VOD-E005:** P1f healing run, ≤ 6 h, closure ≥ 0.7. Optionally P1e (anchors) and the P4 smoke test.
5. **Record and decide.** Log everything, write the measured results back into REASONED_IDEAS.md, and include controls showing that the original parts beat a plain trimmed trunk.
6. **Clean up.** Delete the scratch downloads (ledger-listed paths only) and the leftover workflow temp files, then log the cleanup.
7. **Report.** Give the owner a go/no-go for GPU training.

---

I can also save this to a file in the repo if that's easier to hand over.