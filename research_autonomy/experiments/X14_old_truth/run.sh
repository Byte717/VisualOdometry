#!/bin/zsh
# X14 step by step, from the Mac, for the lead. usage: zsh run.sh <step>, in this order:
#   same                       are the programs here and on the cluster the same?
#   sample                     once, after the freeze (commit): draws the sample; put the line it prints into the record
#   draw                       starts the drawings on the cluster; call it again until it says 130 and 130
#   fetch <new folder>         brings them: <folder>/a/part1 to part5 and <folder>/b/part1 to part5, each with READER.txt. The key stays on the cluster
#   task <folder> <a|b> <1-5>  prints the words for one reading agent; ten agents, fresh ones; a = reader 1, b = reader 2
#   collect <folder>           checks the ten answer files and, if all are in order, copies them to answers/ here; then commit them
#   count                      after that commit: program number on the sample, the key and the words per set, all to result/
# TRY=1 leaves out the two checks for a commit; DATA and RUN name other folders under $VO (for a dry run).
set -e; SELF=${0:A}; cd ${0:A:h}; PY=${PY:-../../../.venv/bin/python}; DATA=${DATA:-data}; RUN=${RUN:-old_truth_run}; WHO=(sed 's/va[0-9]\{3\}/USER/g')
on() { perl -e 'alarm 28; exec @ARGV' ilab run ilab3 "export VO=/common/users/\$USER/vo OMP_NUM_THREADS=1; umask 077; . \$VO/env/bin/activate; cd \$VO/old_truth; D=\$VO/$DATA; W=\$VO/$RUN; $1"; }
frozen() { [[ -n $TRY ]] || { git ls-files --error-unmatch $@ > /dev/null && [[ -z $(git status --porcelain -- $@) ]]; } || { echo "not committed: $@"; exit 1; } }
FILES=(*.py size.json along.json units.json shift_test.json)
case $1 in
same) diff <(md5 -r $FILES | awk '{print $1, $2}') <(on "md5sum $FILES" | awk '{print $1, $2}') && echo 'the same' ;;
sample) frozen $FILES SPEC.md READER.txt run.sh; zsh $SELF same; on 'if test -e $W/key.json; then echo "drawn already"; sha256sum $W/key.json | cut -c1-64; else python sample.py $D $W; fi' | $WHO ;;
draw) on 'if test -e $W/draw.log; then cat $W/draw.log; ls $W/drawings/r1 | wc -l; ls $W/drawings/r2 | wc -l; else nohup nice -n 19 python draw.py $D $W/key.json $W/drawings > $W/draw.log 2>&1 & echo started; fi' | $WHO ;;
fetch) [[ ! -e $2 ]] || { echo "$2 is there already"; exit 1; }
  for q in 1 2; do r=$2/${${:-ab}[q]}; mkdir -p $r; on "cd \$W/drawings/r$q && tar --owner=0 --group=0 --mtime=2026-12-24 -cf - *.jpg" | tar xf - -C $r
    for p in 1 2 3 4 5; do mkdir $r/part$p; cp READER.txt $r/part$p/; for n in {$((26*p-25))..$((26*p))}; do mv $r/$(printf %03d $n).jpg $r/part$p/; done; done; done; ls $2/*/* | grep -c jpg ;;
task) P=${2:A}/$3/part$4; cat <<T
You look at 26 numbered drawings and say of each whether the measured depth lies on the things in the photo. Your folder: $P
Read READER.txt there first. It is the whole rule. Then open the drawings one by one with the Read tool, in the order of their numbers, and write your line for one before you open the next.
Open nothing else: no other folder, no project file, no history, nothing online. Start no agent. No program may measure or compare anything. To look closer you may cut out and enlarge a part of a drawing; save such pictures in $P/look and nowhere else.
If you know or guess where the photos come from or what the work is about, do not use it. Nobody expects a certain share of right or wrong. "cannot say" is a full answer.
Write your answers to $P/answers.csv: first the line number,verdict,side,size,where and then one line for each of the 26 drawings.
At the end reply only with the path of that file, the number of lines, and anything that went wrong. Tell no impression of the drawings.
T
;;
collect) mkdir -p answers; $PY - $2 <<'T'
import os, shutil, sys, count
bad, take = 0, []
for r in 'ab':
    for p in range(1, 6):
        f = f'{sys.argv[1]}/{r}/part{p}/answers.csv'; want = {f'{n:03d}' for n in range(26*p-25, 26*p+1)}
        try:
            got = set(count.table(f)); assert got == want, ('missing', want-got, 'too many', got-want); assert not os.path.exists(f'answers/{r}{p}.csv'), 'already collected'; take.append((f, f'answers/{r}{p}.csv'))
        except Exception as e:
            bad += 1; print(r, p, repr(e)[:300])
if not bad:
    [shutil.copy(*x) for x in take]
print('all ten parts are in answers/: commit them now' if not bad else f'{bad} parts are not in order, nothing copied'); sys.exit(bad > 0)
T
;;
count) frozen answers/{a,b}{1..5}.csv; mkdir result; on 'nice -n 19 python shift.py sample $D $W/key.json $W/shift.json > $W/shift.log 2>&1; tail -n 12 $W/shift.log' | $WHO; for f in key shift; do on "cat \$W/$f.json" > result/$f.json; done
  $PY count.py result/key.json ${(j:,:)${:-answers/a{1..5}.csv}} ${(j:,:)${:-answers/b{1..5}.csv}} result/shift.json result/words.json; md5 -r result/key.json; shasum -a 256 result/key.json ;;
*) sed -n 2,10p $SELF ;;
esac
