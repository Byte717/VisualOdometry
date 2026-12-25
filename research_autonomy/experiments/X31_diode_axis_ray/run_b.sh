#!/bin/bash
# X31b: the one run on ilab3 CPU (AMENDMENT_X31b.md). Start detached on ilab3:  cd /common/users/$USER/x31/experiments/X31_diode_axis_ray && nohup bash run_b.sh > run_b.out 2>&1 &
set -u
J=$(cd "$(dirname "$0")" && pwd); T="/freespace/local/${USER:?}/x31b"; A="/freespace/local/${USER:?}/diode_val/val.tar.gz"; VO="/common/users/${USER:?}/vo"; P=$VO/env/bin/python; M=$VO/data/moge_eval/DIODE
export VO OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 PYTHONDONTWRITEBYTECODE=1
cd "$J"; L=out_b/run.log; C=0
if ls out_b/*.json > /dev/null 2>&1; then echo "exit 4: out_b already holds results; this is a one-run job" >&2; exit 4; fi
mkdir -p out_b
cpu() { times > "$J/out_b/.times"; C=$(awk 'END{split($1,a,/[ms]/); split($2,b,/[ms]/); print int(a[1]*60+a[2]+b[1]*60+b[2])}' "$J/out_b/.times"); }    # CPU seconds of all finished children, read in this shell
stop() { echo "$1" >> $L; echo done > out_b/done.txt; exit "$2"; }
cleanup() { rm -rf -- "/freespace/local/${USER:?}/x31b"; cpu; echo "scratch removed $(date); cpu seconds $C" >> "$J/$L"; echo done > "$J/out_b/done.txt"; }
echo "X31b run on $(hostname), start $(date)" > $L
[ "$(hostname -s)" = ilab3 ] || stop "exit 5: the makers' files are on ilab3 only" 5
sha256sum -c FROZEN_b.sha256 >> $L 2>&1 || stop "exit 9: a file differs from FROZEN_b.sha256; nothing run" 9
md5sum "$A" > out_b/archive.md5; cat out_b/archive.md5 >> $L; grep -q 5c895d09201b88973c8fe4552a67dd85 out_b/archive.md5 || stop "exit 9: archive md5 differs from the devkit's" 9
trap cleanup EXIT
mkdir -p "$T"
# 1. made-up gate for the npy reader (no real truth opened); the made-up MoGe-layout copy also exercises the comparison with MoGe's PNG
nice -n 19 $P -I x31b.py made "$T/made" ../X15_benchmark_check/names.txt > out_b/made.log 2>&1; echo "made exit $?" >> $L
nice -n 19 $P -I x31b.py npyfy "$T/made" "$T/made_npy" >> out_b/made.log 2>&1; echo "npyfy exit $?" >> $L
nice -n 19 $P -I x31b.py turn "$T/made_npy" "$T/made/names.txt" out_b/made.json 3 ,_g1,_gm1,_mk 50 3 "$T/made/k0" > out_b/made_turn.log 2>&1; echo "made turn exit $?" >> $L
nice -n 19 $P -I x31b.py gate out_b/made.json out_b/gate.json > out_b/gate.log 2>&1; g=$?; cpu; echo "made-up gate exit $g; cpu seconds $C" >> $L
[ $g -eq 0 ] || { echo "exit 8: made-up gate failed; the makers' truth was not opened" >> $L; exit 8; }
[ "$C" -le 600 ] || { echo "exit 6: the gate used over 10 CPU minutes; stopped before the makers' truth" >> $L; exit 6; }
# 2. the makers' val, extracted from LS1's archive into this run's own scratch (no download)
nice -n 19 tar -xzf "$A" -C "$T" val/ ; t=$?; cpu; nn=$(find "$T/val" -name '*_depth.npy' | wc -l); echo "tar exit $t; $nn npy, $(find "$T/val" -name '*.png' | wc -l) png; cpu seconds $C" >> $L
[ $t -eq 0 ] && [ "$nn" -eq 771 ] || { echo "exit 7: extraction failed or incomplete" >> $L; exit 7; }
grep '_indoors_' ../X15_benchmark_check/names.txt > out_b/names_indoor.txt; grep '_outdoor_' ../X15_benchmark_check/names.txt > out_b/names_outdoor.txt
nice -n 19 $P -I x31b.py turn "$T/val/indoors" out_b/names_indoor.txt out_b/indoor.json 4 '' 100 3 "$M" > out_b/indoor.log 2>&1; i=$?; echo "indoor exit $i" >> $L
[ $i -eq 0 ] || { echo "exit 3: the indoor run failed; no verdict" >> $L; exit 3; }
nice -n 19 $P -I x31b.py verdict out_b/indoor.json out_b/gate.json out_b/verdict.json > out_b/verdict.log 2>&1; v=$?; cpu; echo "verdict exit $v; cpu seconds $C" >> $L
# 3. outdoor val (secondary, no vote), only if its projected cost (1500 CPU s, from X31's outdoor scans) fits in .7 h
if [ $((C + 1500)) -le 2520 ]; then
  nice -n 19 $P -I x31b.py turn "$T/val/outdoor" out_b/names_outdoor.txt out_b/outdoor.json 4 '' 100 3 "$M" > out_b/outdoor.log 2>&1; o=$?; echo "outdoor exit $o" >> $L
  [ $o -eq 0 ] && nice -n 19 $P -I x31b.py verdict out_b/outdoor.json out_b/gate.json out_b/verdict_outdoor.json > /dev/null 2>&1
else echo "outdoor not run: CPU budget" >> $L; fi
echo "end $(date)" >> $L
