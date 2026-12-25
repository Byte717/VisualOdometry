# Runbook of the main test (claim 1), from the dry run to the one score
Rules: `PROTOCOL.md`, section 5 "Order". One lead types the commands. **Any STOP, crash or "no": halt, change nothing, tell the lead.** Nobody opens a photo, laser file, mask, truth or cells file; only step 2 shows drawings. Every command runs detached (`nohup ... &`); read its log. A block with `sbatch` is not pasted whole: the next line waits until the job has ended. The ilab3 blocks have run word for word on made-up scenes on ilab1, with stand-ins for Slurm, detector and models; `rehearse` has run through Slurm on ilab1.
```
# on the Mac, in bash (not zsh), in the repo folder
send() { c=$(git rev-parse HEAD); P='research_autonomy/code research_autonomy/experiments/X6_claim1'; { git rev-parse $c $c^{tree}; git ls-tree -rt $c | awk '$2 == "tree" {print $3}'; git ls-tree -r $c $P | awk '{print $3}'; } | git pack-objects -q --stdout | ilab run ilab3 "R=/freespace/local/\$USER/claim1/repo; mkdir -p \$R; cd \$R && git init -q . && git index-pack --stdin >/dev/null && git checkout -q $c -- $P && echo sent $c"; }
back() { ilab run ilab3 "cd /freespace/local/\$USER/claim1/repo/research_autonomy/experiments/X6_claim1 && tar cf - $*" | tar xf - -C research_autonomy/experiments/X6_claim1; }      # then git add, git commit, send
# on ilab3 (the photos lie there), first in every shell
F=/freespace/local/$USER/fresh_test; W=/freespace/local/$USER/claim1; B=$W/base; C=$W/repo/research_autonomy/code; X=$W/repo/research_autonomy/experiments/X6_claim1; G=$X/groups; L=$W/log; N=$W/names; mkdir -p $B $L $W/bands
export VO=/common/users/$USER/vo TMPDIR=/freespace/local/$USER/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1; . $VO/env/bin/activate
T="$F/truckscenes/raw"; RT="$F/ruler_only/truckscenes/raw"; M="$F/truckscenes/meta_small"; H="$F/wanderland/scenes"; RH="$F/ruler_only/wanderland/scenes"; K5="trucks wide_trucks wanderland wide_wanderland straight"; J=4      # J: jobs side by side, set in step 2
root() { case $1 in ruler_trucks) echo $RT;; ruler_wanderland) echo $RH;; *trucks) echo $T;; *) echo $H;; esac; }; names() { case $1 in ruler*) echo $1;; *trucks) echo trucks;; *) echo wanderland;; esac; }; list() { case $1 in ruler*) echo ruler_places.csv;; *trucks) echo truck_scored.json;; *) echo wanderland_scored166.json;; esac; }
A=; for k in $K5; do A="$A $k=$W/bands/$k,$B/$k"; done
```
**0. Mac: lists and code.** The review of the code is done. Section 10 lets the run wait for X5.2 or K44's STOP: K44 has stopped (D64), so this is met. `python x6_lists.py check` (no WRONG), `python x6_lists.py stored ../experiments/X6_claim1/groups/wanderland_extra12_photos.csv`, `check` again. Commit code, lists and plan; `send`. On ilab3: `python $C/x6_chain_test.py selftest` (wrong: none) and `python $C/x6_lists.py names $N` (327, 166, 165, 52, 3, 1). Then the five models on four exposed photos, one job after the other; all must end with EXIT 0, then the "join" line they print:
```
for m in moge2 metricanything_pointmap foundationgeo unidepth_v2 unik3d; do sbatch --parsable -w ilab3 -t 00:20:00 -J x6re -d singleton $C/gpu.sbatch python $C/x6_predict.py rehearse $W/rehearsal $m $VO/data/mb/DDAD $VO/data/g2/av2; done
```

**1. Dry run: four scenes, nine photos.**
```
python $C/x6_truth.py cut trucks $T $N/dry_trucks.txt $W/dry/trucks $M; python $C/x6_truth.py cut wanderland $H $N/dry_wanderland.txt $W/dry/wanderland
sbatch --parsable -w ilab3 -t 00:20:00 -J x6dry $C/gpu.sbatch bash -c "for k in trucks wanderland; do python $C/x6_masks.py make $W/dry/\$k $W/dry/masks_\$k || exit 1; done"
python $C/x6_truth.py dry $T $W/dry/trucks $W/dry/masks_trucks $W/drawings; python $C/x6_truth.py dry $H $W/dry/wanderland $W/dry/masks_wanderland $W/drawings
python -c "import json, sys; [print(r['channel'], r['side'][0]['file']) for r in map(json.loads, open(sys.argv[1]))]" $W/dry/trucks/photos.jsonl
```
**2. Who looks:** two readers, apart, look at the nine drawings only and write right or wrong for each. They also look at the colours: the photo's own must be natural, near laser points are red, far ones blue. The lead reads the yes/no lines, time and memory; "cannot be asked" counts as no. The lead also reads the list of names that the last line of step 1 prints: each left photo must stand beside a file of LIDAR_LEFT, each right photo beside one of LIDAR_RIGHT. A crash: repair, made-up test, review, back to 0. A reader says wrong and no fault is found: **stop, ask the owner.** Only a check says no and no fault is found: write it down, go on. After this step no limit or rule changes. Write into the block above J = 80 GB / memory of one photo, at most 12; if a job may need more than 24 CPU-hours, start it with `keep-job`.

**3. Cuts, masks, truth for all photos.** Only counts and names of lost photos are read.
```
for k in $K5 ruler_trucks ruler_wanderland; do m=; case $k in *trucks) m=$M;; esac; python $C/x6_truth.py cut ${k#ruler_} $(root $k) $N/$(names $k).txt $B/$k $m || break; done > $L/cut 2>&1
sbatch --parsable -w ilab3 -J x6mask $C/gpu.sbatch bash -c "for k in $K5 ruler_trucks ruler_wanderland; do python $C/x6_masks.py make $B/\$k $B/masks_\$k || exit 1; done"
for k in $K5 ruler_trucks ruler_wanderland; do python $C/x6_truth.py truth $(root $k) $B/$k $B/masks_$k $G/$(list $k) jobs=$J || break; done > $L/truth 2>&1
```
A file that cannot be read is fetched again once; then all of step 3 is made again in an empty $B. Also after any repair of the code (made-up test, review, commit, `send`).

**4. Ruler cells, missing scenes, hashes.**
```
for k in ruler_trucks ruler_wanderland; do for i in $(seq $J); do python $C/x6_tau.py cells $(root $k) $B/$k $B/masks_$k $B/cells $i/$J > $L/cells_${k}_$i 2>&1 & done; wait; done; tail -qn 1 $L/cells_*
python $C/x6_lists.py missing $B/cells $B/trucks $B/wanderland $B/ruler_trucks $B/ruler_wanderland
python $C/x6_table.py list $W/photos.jsonl $(for k in $K5; do echo $k=$B/$k; done) && python $C/x6_tau.py hashes $B
```
Before `missing`: every line that `tail` prints must read "... photos: ..."; 2 x J lines, or a share was killed and is run again. `list` asks all five kinds of cut for kind, scenes and photo names. `hashes` compares every truth file and mask with the hashes in truth.jsonl. If one of them stops, find out why before anything is made again. "FAILED" that is not counted as a data fault is a crash of ours: repair as above. No log or table may lie in $B. `back groups/ruler_missing.csv groups/ruler_files.sha256`, commit, `send`. No scene is named after this.

**5. The ruler error, ONCE.** `python $C/x6_tau.py tau $B/cells $W/photos.jsonl $B/trucks $B/wanderland > $L/tau 2>&1`. `back ruler_tau.json`, commit it whatever it says, `send`. The lead reads it. **NO RUN, tau_total above .025, or a STOP: no run; every slot stays empty; ask the owner.** From here `x6_truth.py` does not change.

**6. Bands and photo table.**
```
for k in $K5; do python $C/x6_tau.py bands $B/$k $W/bands/$k || break; done; python $C/x6_table.py make $W/table.jsonl $A | tee $L/table
```
Stop if it says UNDER THE MINIMUM (60 groups on foot, 30 map cells). **Stop and ask the owner if more than 3 of the 75 truck places or more than 5 of the 104 groups left for missing files** (section 3). They are counted with the line below. The lead reads counts and the places that left.

```
PYTHONPATH=$C python -c "import sys, x6_table as t; p=sys.argv[1]; h={r['unit'] for q in (p,p+'.left.jsonl') for r in t.rows_of(q) if r['input']=='cut' and r['lost']!='missing'}; [print(k,len(g),g) for k in ('TruckScenes','Wanderland') for g in [sorted({r['unit'] for r in t.lists().values() if r['set']==k and not r['motorway']}-h)]]" $W/table.jsonl
```

**7. Slots, odds, registration.** `python $C/x6_predict.py hashes $X/hashes.json; python $C/x6_predict.py slots $X/slots.json <date> $W/table.jsonl $X/ruler_tau.json $X/hashes.json`, then on the Mac after `back slots.json hashes.json`: `python x6_odds.py <tau_total trucks> <tau_total foot> <tau_place trucks> <tau_place foot>`. The owner hears tau, distances left, counts and odds. The lead fills every SLOT of the plan from slots.json (tau, bands, counts, all five model hashes, table hash, hash of ruler_tau.json); a second person compares them. Step 8 stops if one of the model hashes, `table_sha256` or `tau_sha256` does not stand in the plan in full. Paper draft and endings are frozen. The line REGISTERED <date> replaces "DRAFT, NOT REGISTERED"; the word SLOT may stand nowhere any more, also not in the head of the plan, or step 8 stops. The second person also looks for left-over words such as TBD and compares the date with slots.json. Commit this alone; slots.json and ruler_tau.json must be in that commit or an earlier one, unchanged, or step 8 stops. `send`; R=<that commit>. **From here no code, list or text changes.**

**8. The one run.** One job at a time, one model per job.
```
for m in moge2 metricanything_pointmap foundationgeo unidepth_v2 unik3d; do sbatch --parsable -w ilab3 -J x6run -d singleton $C/gpu.sbatch python $C/x6_predict.py run $R $X/slots.json $W/table.jsonl $W/predictions $m $A; done
python $C/x6_predict.py join $W/table.jsonl $W/predictions $A
```
A job that was cut off: the same line again, only missing photos are made. **A wrong or empty map stops the model and names the photo: halt, no score, ask the owner.** Nobody opens the prediction files; join prints counts only. `cp $W/predictions/hashes.json $X/hashes_predictions.json`, `back hashes_predictions.json`, commit it.

**9. The score, ONCE.** First, on ilab3: `git -C $W/repo diff --stat ${R:?} -- 'research_autonomy/code/x6_*.py' research_autonomy/experiments/X6_claim1/slots.json research_autonomy/experiments/X6_claim1/ruler_tau.json && echo checked`. Only "checked" may appear. If `join` was cut off between its two files, remove both by hand and join again. `sha256sum $W/predictions/predictions.jsonl` must give the committed hash; the script asks the same of the hashes.json beside the file. Then `python $C/x6_score.py score $X/slots.json $W/table.jsonl $W/predictions/predictions.jsonl $X/score.json > $X/score.txt 2>&1`. `back score.json score.txt`, commit at once, whatever it says. The lead and the owner read it; the sentence it prints is the one we may write. No second run, no other seed, no reason given for the result.
