#!/bin/bash
# X31: the one run on iLab CPU (RULES.md section 8). Start detached on the logged-in host:  cd /common/users/$USER/x31/experiments/X31_diode_axis_ray && nohup bash run.sh > run.out 2>&1 &
# Layout on the cluster mirrors the repository: x31/experiments/{X31_diode_axis_ray,X15_benchmark_check}, x31/code/{depth_guard.py,x22/list.json}.
set -u
J=$(cd "$(dirname "$0")" && pwd); T=/freespace/local/$USER/x31; VO=/common/users/$USER/vo; P=$VO/env/bin/python
CFG=$VO/code/FoundationGeo/configs/eval/all_benchmarks.json; D=$VO/data/moge_eval/DIODE; N=$J/../X15_benchmark_check/names.txt
export VO OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PYTHONDONTWRITEBYTECODE=1
cd "$J"; mkdir -p out "$T"; L=out/run.log
trap 'rm -rf "$T/made"; echo "made-up files removed $(date)" >> "$J/$L"; echo done > "$J/out/done.txt"' EXIT
echo "X31 run on $(hostname), start $(date)" > $L
sha256sum -c FROZEN.sha256 >> $L 2>&1 || { echo "exit 9: a file differs from FROZEN.sha256; nothing run" >> $L; exit 9; }
md5sum "$CFG" >> $L; md5sum "$CFG" | grep -q d201d76f22053aeec19d6f1752372696 || echo "note: benchmark config md5 differs from X24's record" >> $L
cpu() { $P -I -c "import json,re,os; s=sum(json.load(open(f))['cpu_seconds'] for f in ('out/made_k0.json','out/made_k1p.json','out/made_k1m.json','out/real.json') if os.path.exists(f)); m=[float(x) for x in re.findall(r'cpu seconds ([0-9.]+)', open('out/made.log').read())]; print(int(s+sum(m)))"; }
# 1. made-up gate (no real truth opened)
nice -n 19 $P -I axray.py made "$T/made" "$N" 3 26 > out/made.log 2>&1; echo "made exit $?" >> $L
nice -n 19 $P -I axray.py turn "$T/made/k0" "$T/made/names.txt" "$CFG" out/made_k0.json 3 depth.png,depth_g1.png,depth_gm1.png,depth_mk.png 50 3 > out/made_k0.log 2>&1; echo "made_k0 exit $?" >> $L
for c in k1p k1m; do nice -n 19 $P -I axray.py turn "$T/made/$c" "$T/made/names.txt" "$CFG" out/made_$c.json 3 depth.png 50 3 > out/made_$c.log 2>&1; echo "made_$c exit $?" >> $L; done
nice -n 19 $P -I axray.py gate out/made_k0.json out/made_k1p.json out/made_k1m.json out/gate.json > out/gate.log 2>&1
g=$?; echo "made-up gate exit $g" >> $L
if [ $g -ne 0 ]; then echo "exit 8: made-up gate failed; the DIODE truth was not opened" >> $L; exit 8; fi
used=$(cpu); echo "cpu seconds after the gate: $used" >> $L
if [ -z "$used" ] || [ "$used" -gt 900 ]; then echo "exit 6: the gate alone used over 15 CPU minutes; stopped before the DIODE truth" >> $L; exit 6; fi
# 2. the real turn pairs, then the verdict
nice -n 19 $P -I axray.py turn "$D" "$N" "$CFG" out/real.json 4 > out/real.log 2>&1; echo "real exit $?" >> $L
nice -n 19 $P -I axray.py verdict out/real.json out/gate.json out/verdict.json > out/verdict.log 2>&1; echo "verdict exit $?" >> $L
# 3. plane rows (secondary), only if under 45 CPU minutes so far
used=$(cpu); echo "cpu seconds before plane rows: $used" >> $L
if [ -n "$used" ] && [ "$used" -lt 2700 ]; then
  nice -n 19 $P -I axray.py planes "$VO" "$J/../../code/x22/list.json" "$N" "$CFG" out/planes.json 4 out/real.json > out/planes.log 2>&1; echo "planes exit $?" >> $L
else echo "plane rows not run: CPU budget" >> $L; fi
echo "end $(date)" >> $L
