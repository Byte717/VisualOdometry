#!/bin/zsh
# After VOD-E030: analyses (CPU), u250 export count, delete latest.pt, merge --tie-lr (A32, own checks), then VOD-E030b.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
C=DepthModelMax_Research/campaigns/v5_macos_20261216; X=$C/experiments; EV=$C/events.jsonl
E=$X/VOD-E030_hyb221_heal_heads; LOG=$X/VOD-E030_logs/e030; N=VOD-E030_hyb221_heal_heads
CK=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/checkpoints/heal/$N
while pgrep -f "heal run --exp-dir $E" >/dev/null; do sleep 30; done
for i in {1..20}; do grep -q "^rc=" $LOG/heal.log && break; sleep 3; done
grep -q "^rc=0" $LOG/heal.log || { echo "E030 did not exit 0: $(grep '^rc=' $LOG/heal.log | tail -1)"; exit 10; }
echo "E030 rc=0 $(date +%T)"
an() { python -m research_reset.vodepth.harness analyze --rows $E/harness_reads,$2/harness_reads --controls $E/harness_reads --allow-mixed-code --h17 $N@u0250,$3@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E030 --name $1 --e003 $X/VOD-E003_teacher_baselines > $LOG/$1.log 2>&1; echo "$1 rc=$?"; }
an analysis $X/VOD-E031_b1_heal_tied_heads_lr4e6 VOD-E031_b1_heal_tied_heads_lr4e6
an vs_b1    $X/VOD-E022_b1_heal_tied_heads       VOD-E022_b1_heal_tied_heads
an vs_e027  $X/VOD-E027_b1c_heal_tied_heads_wm1  VOD-E027_b1c_heal_tied_heads_wm1
python -m research_reset.vodepth.teacherdist analyze --rows $E/harness_reads --controls $E/harness_reads --pairs $N@u0250,@u0000 $N@u0100,@u0000 --exp-id VOD-E030 --name teacherdist > $LOG/teacherdist.log 2>&1; echo "teacherdist rc=$?"
$PY -m research_reset.vodepth.heal export --exp-dir $E --update 250 --device mps > $LOG/export_u250.log 2>&1; echo "export rc=$?"; tail -2 $LOG/export_u250.log
python - <<PYEOF
import json,datetime
r=json.load(open('$E/exports/u0250.json')); n=r['backbone_params']; tot=n+26532904
ev=dict(t=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),kind='export_count',id='VOD-E030',update=250,backbone_params=n,neck_heads=26532904,total=tot,cap=248176158,within_cap=tot<=248176158,matches_harness_read=r.get('matches_harness_read'),backbone_sha256=r.get('backbone_sha256'),record='$E/exports/u0250.json',note='Amendment 31 export count; export file deleted after this record (regenerable from u0250.pt + base_u0.pt)')
open('$EV','a').write(json.dumps(ev)+'\n'); print(ev)
PYEOF
python - <<PYEOF
import os,json,datetime
root=os.path.realpath('DepthModelMax_Research/.scratch/v5_macos_20261216')
out=[]
for f in ('$CK/latest.pt','$CK/export_u0250.pt'):
    rp=os.path.realpath(f)
    if os.path.isfile(f) and not os.path.islink(f) and rp.startswith(root+'/'):
        out.append([f,os.path.getsize(f)]); os.remove(f)
open('$EV','a').write(json.dumps(dict(t=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),kind='cleanup',id='VOD-E030',removed=out,kept='base_u0.pt, u0000/u0100/u0250 milestones, harness read dumps',reason='Amendment 31: latest.pt after the run; export regenerable'))+'\n'); print(out)
PYEOF
$X/VOD-A30merge_logs/merge_tielr.sh > $X/VOD-A32merge_logs/merge.log 2>&1; mrc=$?; tail -3 $X/VOD-A32merge_logs/merge.log
[ $mrc = 0 ] || { echo "tie-lr merge stopped rc=$mrc: E030b not run"; exit 20; }
ID=$(grep "^identity" $X/VOD-A32merge_logs/identity.txt | cut -d' ' -f2); SNAP=$(tail -1 $X/VOD-A32merge_logs/snapshot.txt)
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'code_merge','what':'heal.py --tie-lr (per-group lr) + tests/test_heal_tielr.py (17 tests)','reviews':'experiments/VOD-A32merge_logs/a32_records (build.md, review.md: 27/27 mutants killed) + lead diff read + export test','code_identity':'$ID','previous':'3f8dde86d7885a495715a9fe37cea3c4287b37b95be80ce782318918f1a1cb96','snapshot':'$SNAP','tests':'experiments/VOD-A32merge_logs/live_tests.log','bit_identity':{'C2_b1_u0_default_path':'IDENTICAL (VOD-A32merge_logs/c2_b1u0.json)'},'enables':'VOD-E030b (Amendment 31)'})+'\n')"
python -c "import json,datetime; open('$EV','a').write(json.dumps({'t':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'kind':'experiment_start','id':'VOD-E030b','code_identity':'$ID','prereg':'Amendment 31','driver':'experiments/VOD-E030_logs/run_e030.sh e030b'})+'\n')"
E030B_IDENTITY=$ID $X/VOD-E030_logs/run_e030.sh e030b; echo "E030b driver rc=$?"
