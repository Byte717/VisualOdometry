# X34b pre-freeze review (one fresh reviewer, two rounds, 2026-12-25) and what was done

The reviewer read RULES, BRIEF and all of code/, plus X22's reader and spec, X34's frozen functions, the CORP_METHOD lookup and CORP's code (read only). They ran only the CPU selftest and opened no result.

## Round 1: "freeze: yes, after fixes"
1. **(major) A cut by time kept the sets in step but not their places** (the stored order is by file name, so places were grouped). Done:
   - the job runs each set in round robin over its places, with a seeded place order;
   - a selftest check: the first half of every set covers min(places, n/2) places, and DIODE's first 100 photos are 49 indoor.
2. **(major) NOT DECIDED depended on done.json.** Done:
   - the totals come from sample_b.json;
   - the analysis needs done.json, which the job writes only when it ends normally (see round 2, finding 1).
3. **(major) The smoke run was analysed.** Done: the sbatch skips the analysis for `--smoke`, and `analyze_b.py` refuses a smoke done.json. smoke2's accidental analysis files were deleted unread.
4. **(major) Description arms could stop the verdict run, and the smoke did not test them.** Done:
   - pass 1 (full, W-F, ViT-B) runs first;
   - the description arms are built afterwards, each guarded, and not after 30 min;
   - the smoke's dev pool has one photo per set.
5. **(major, risk) G3 at 1e-4 could fail for TF32 reasons** (X22 ran on rlab7 with cuDNN TF32 on by default). Done: limit 1e-3, X22's own C2 tolerance; a wrong frame moves e by 1e-2 or more.
6. **(major) Which pooled ratio is primary.** Done: the mean of the six per-set ratios is primary, settled before the freeze; the ratio of set-equal means is printed beside it.
7. **(minor) The time limits and the budget disagreed.** Done: limits 47/43; RULES §6 gives the budget in GPU time actually used.
8. **(minor) CORP wording.** Done:
   - 1,537 units per block = 36,888 units, 6,108 parameters short of X32's cut;
   - the departures from the paper;
   - corp.log, and λ and condition per block printed;
   - the global schedule and why;
   - `subsample_tokens` 1,369, CORP's DINOv2 token count, for time.
9. **(minor) G0 checked too few files.** Done: x22_ref.json, x34_wf_ref.json and the 14 CORP files against `corp_files.sha256`.
10. **(minor) W-F-mix is partly in-domain.** Done: stated in RULES §8.
11. **(minor) A photo without truth would give NaN.** Done: such photos are excluded for every arm and listed; a non-finite AbsRel on a photo with truth gives NOT DECIDED.

## Round 2: "freeze: yes, after fixes"
1. **(major) Pass 2 could still erase a finished pass 1,** because done.json was written only at the end. Done:
   - done.json is written atomically right after pass 1, and rewritten after pass 2;
   - pass 2 is guarded;
   - a selftest case: pass 1 only still decides.
2. **(minor) A failed W-F-mix could leave the model changed before CORP-code was built from it.** Done: CORP-code is built first, from the untouched model, and its hook is removed in `finally`.
3. **(minor) CORP's seed field is unused by its code.** Done: the job seeds torch with 42 before CORP runs; RULES says so.
4. **(minor) The selftest did not check the frozen constants for the gate references.** Done: a check that the reference shas and the CORP manifest match (21 checks).
5. **(minor) The budget held only in actual use, not at Slurm's limits.** Done:
   - RULES §6 states the budget in actual use;
   - the smoke limit was cut to 6 min.
6. **(minor) Wording.** Done:
   - G1 for W-F-mix says the arm is dropped;
   - `analyze_b.py` prints the photos per arm;
   - the duplicate line about the query/key cut was removed.

**Card (found while placing the smoke):**
- The group may hold one node at a time, and rlab3 (RTX A4000) was held, so the job is no longer pinned to ilab3.
- G2's limit is 1e-6 on X34's card (RTX 4500 Ada) and 1e-4 on any other. smoke4 on the A4000 gave 4.8e-7.
