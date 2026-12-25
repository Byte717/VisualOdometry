#!/bin/bash
# X26: the commands of RULES.md. Run once on ilab1, detached:
#   X26_AFTER=afterany:<X22 job>:<X27 job> setsid nohup bash $VO/x26/run.sh > $VO/results/x26_run.log 2>&1 < /dev/null &
# X26_AFTER: the Slurm ids of the jobs X26 must queue behind (the lead's order: X22, then X27); empty if none is in Slurm.
# CPU steps (check, controls) run here and may be rerun safely. The four GPU steps run as ONE Slurm job on ilab1, in order,
# each under its own time limit (15 + 90 + 125 + 20 min = 4 h 10 min, under the 4.2 GPU-hour cap); the first failure ends the job.
set -u
. /common/users/$USER/vo/env/bin/activate
export VO=/common/users/$USER/vo
cd $VO/code/ra || exit 1
X=$VO/x26/x26.py; R=/freespace/local/$USER/train/c1/runs; N=/freespace/local/$USER/train/c1k; O=$VO/results/x26
[ -e $O/jobs.txt ] && { echo "X26: already queued as $(cat $O/jobs.txt); nothing done"; exit 1; }
python $X check && python $X controls || { echo "X26: check or controls failed; no GPU job queued"; exit 1; }
A=$(python -c "import json, sys; c = json.load(open(sys.argv[1])); print(*(f'{k}={v}' for k, v in c.items() if k not in ('dirs', 'key')))" $R/s0_700_0/config.json)
[ -n "$A" ] && [ ! -e $R/x52_0 ] || { echo "X26: S0 settings empty or x52_0 exists; no GPU job queued"; exit 1; }
echo "S0 settings: $A"
D=$N/ark,$N/av2,$N/ca,$N/hs,$N/pi,$N/ta,$N/ms1,$N/ms2
AFTER=${X26_AFTER:-}
j=$(sbatch --parsable -w ilab1 ${AFTER:+--dependency=$AFTER} --mem=40G -t 04:10:00 -J x26 gpu.sbatch bash -c \
  "set -e; timeout 15m python $X null; timeout 90m python $X targets; timeout 125m python train_c1.py fit $D $R/x52_0 $A; timeout 20m python $X home $R/s0_700_0 $R/x52_0") \
  || { echo "X26: sbatch refused"; exit 1; }
j=${j%%;*}
echo "$j" > $O/jobs.txt
echo "X26 queued as one job: $j (after: ${AFTER:-none})"
