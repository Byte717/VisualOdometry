# X26, result: stopped by its own positive control. No GPU job, 0 GPU hours

2026-12-24, about 22:35 EST.
- Rules: `RULES.md`, frozen and committed as 14d6960 before anything ran.
- Run: `run.sh` started once on ilab1 at about 22:26 EST, with the owner's permission given in this session for that one command.
- Records: `records/` (check.json, controls.json and the run log, copied from `$VO/results/x26/`).

## Verdict

**CONTROLS FAIL. By the rules: no GPU step, X26 stops, and it is reported rather than rerun.**

One gate failed: the positive size control. The other three passed.

| Gate (rules, section A) | Needed | Got | |
|---|---|---|---|
| 1. A size rise planted at c = .20 (twice the bar), with seed-sized noise: share of 60 trials that read **go on** | ≥ 80% | **43%** | **fails** |
| 2. Seed null, C1's three seed pairs, both directions | no pair reaches the bar | rises .025 [−.044, .112], .014 [−.032, .238], −.011 [−.096, .256] | passes |
| 3. Lens-drop leak, six ordered pairs | no go on | rises −.05 to −.10; none goes on | passes |
| 4. Site-level shuffled focal: share of b_lens intervals above 0 | ≤ 10% | 3.0% | passes |

**Power curve (report only)**, go-on share over 60 trials:
- c = 0: 5%, the false go-on rate;
- c = .10: 15%;
- c = .15: 32%;
- c = .20: 43%.

Lens plant coverage: 95%.

What gate B and the target, training and home steps would have done is not known. None of them ran: no Slurm job was submitted. Nothing was written outside `$VO/results/x26`, and `c1k` and `x52_0` do not exist.

## What it means

AMENDMENT_1's home look reads one seed at 147 home sites, with a 90% interval from redrawing sites. In this setup it cannot reliably see a size rise even twice its own .10 bar.

- Most planted trials at .20 had a point value above .10 (85%), but a lower end above 0 in only 43%. The interval is the limit: its median width was .49.
- So X26, run as written, would most likely have ended in an **uninformative HOME STOP** after about 2.5 GPU hours. The control kept that from happening.
- K44's question therefore stays where PA1 put it: **borderline**. Neither X26 nor K44 can tell whether a lens-free target helps the branch read size.

## Seen after the fact (decides nothing)

My noise model was harsher than real seed noise.
- The planted trials' intervals had a median width of .45 to .49.
- The real C1 seed pairs had widths of .157, .270 and .352, a median of .27, so about 1.7 times narrower.
- So 43% understates the power the home look would have with real seed noise.

But even the real widths make the half-interval .08 to .18, about the size of the .10 bar. With one seed, only rises well above .10 can be read, roughly .20 and up.

This was not planned. It cannot be used to rescue the gate. Changing the control now, for example by planting onto another seed's real corrections, would be a post-hoc rule and would need a new approval.

## Options for the lead (input, not a plan; none is started)

1. **Close X26 as "not readable at its bar" (my recommendation).** It costs nothing. The idea stays borderline, as PA1 has it.
2. **Make the home look powerful enough before training.** The rules would need changing first. Two possible changes:
   - Read three seeds of each arm. This needs X5.2 seeds 1 and 2, about 3 GPU hours more, over the 4.2 cap. S0's seeds already exist.
   - Widen home to all stop photos: 1,129 photos at 163 sites in seven families, against 673 at 147 in five. This changes AMENDMENT_1's mark.

   Either needs a power check first, on CPU, with C1's real seed differences as the noise.
3. **A post-hoc control with real seed noise,** labelled as such. If it passes, the original X26 could run. It would remain a rerun after seeing the control, and that is the reason to prefer option 1 or 2.

## Record

- **Commands:** `run.sh` with `X26_AFTER=afterany:2108250`, started detached on ilab1. `check` passed and wrote check.json. `controls` wrote controls.json, printed CONTROLS FAIL, and `run.sh` stopped before `sbatch` ("check or controls failed; no GPU job queued").
- **Code:** commit 14d6960, cluster copies verified identical: x26.py e683a7a3…, run.sh 69e1a706…. Inputs as in check.json: code md5s equal to EXPECT, and K44's stop targets copied read-only with sha256 recorded.
- **Data:** C1's saved corrections (b0, b1, b2) and K44's stop targets at the 673 home photos. All exposed [E].
- **GPU hours used:** 0. **CPU:** a few minutes on the ilab1 login node.
- **Blind recount:** not run. The home look never happened, and the controls' numbers are stored per trial in `records/controls.json` for anyone who wants to recount them.
