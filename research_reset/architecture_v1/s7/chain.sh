#!/bin/sh
# S7 remaining sequence; one MPS job at a time; stops at the first failure. Run from repo root.
set -e
P=.venv/bin/python
M=research_reset.architecture_v1.s7
L=research_reset/architecture_v1/s7/logs
for k in W U ce; do $P -m $M.fit dmc final $k >> $L/dmc_final.log 2>&1; done
for a in FT_s6 FT_lo FT_hi; do for s in 0 1 2; do
  if [ ! -f research_reset/architecture_v1/s7/runs/${a}_${s}.done ]; then
    $P -m $M.ft $a $s >> $L/ft.log 2>&1 && touch research_reset/architecture_v1/s7/runs/${a}_${s}.done
  fi
done; done
$P -m $M.score > $L/score.log 2>&1
$P -m $M.calib > $L/calib.log 2>&1
echo chain complete
