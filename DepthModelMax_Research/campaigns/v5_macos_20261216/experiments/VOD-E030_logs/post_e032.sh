#!/bin/zsh
# After VOD-E032 (Amendment 31 arm E030b): G30d, analyses (CPU), export count, cleanup of latest.pt and the export.
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
export PYTHONWARNINGS=ignore
PY=/Users/Shared/Code/Globals/globalEnv/bin/python
C=DepthModelMax_Research/campaigns/v5_macos_20261216; X=$C/experiments; EV=$C/events.jsonl
N=VOD-E032_hyb221_heal_heads_tielr; E=$X/$N; LOG=$X/VOD-E030_logs/e030b; N0=VOD-E030_hyb221_heal_heads; E0=$X/$N0
CK=DepthModelMax_Research/.scratch/v5_macos_20261216/vod/checkpoints/heal/$N
N_RC=$(grep -c "^rc=" $LOG/heal.log)     # rc lines already present (the stopped first attempt)
until [ $(grep -c "^rc=" $LOG/heal.log) -gt $N_RC ]; do sleep 30; done
[ "$(grep '^rc=' $LOG/heal.log | tail -1)" = "rc=0" ] || { echo "E032 did not exit 0: $(grep '^rc=' $LOG/heal.log | tail -1)"; exit 10; }
echo "E032 rc=0 $(date +%T)"
# G30d: config equal to E030's except lr, tie_lr, tie_group, paths and run-identity keys
python - <<PYEOF | tee $LOG/g30d.json
import json
a=json.load(open('$E0/config.json')); b=json.load(open('$E/config.json'))
skip={'lr','tie_lr','tie_group','exp_dir','ckpt_dir','resume','registered','record_dir'}
diff=sorted(k for k in set(a)|set(b) if k not in skip and a.get(k)!=b.get(k))
print(json.dumps(dict(gate='G30d',pass_=not diff,differing_keys=diff,e030_lr=a.get('lr'),e032_lr=b.get('lr'),e032_tie_lr=b.get('tie_lr'),tie_params=(b.get('tie_group') or {}).get('params'))))
PYEOF
python $X/VOD-E022_logs/ctrl_eq.py $E0/harness_reads $E/harness_reads > $LOG/g30b_ctrl_eq_vs_e030.json 2>&1; echo "ctrl_eq vs E030 rc=$?"
an() { python -m research_reset.vodepth.harness analyze --rows $E/harness_reads,$2/harness_reads --controls $E/harness_reads --allow-mixed-code --h17 $N@u0250,$3@u0250 --h17-early u0000 --h17-zero u0100 --exp-id VOD-E032 --name $1 --e003 $X/VOD-E003_teacher_baselines > $LOG/$1.log 2>&1; echo "$1 rc=$?"; }
an analysis $E0 $N0
an vs_e031  $X/VOD-E031_b1_heal_tied_heads_lr4e6 VOD-E031_b1_heal_tied_heads_lr4e6
python -m research_reset.vodepth.teacherdist analyze --rows $E/harness_reads,$E0/harness_reads --controls $E/harness_reads --pairs $N@u0250,@u0000 $N@u0100,@u0000 $N@u0250,$N0@u0250 --exp-id VOD-E032 --name teacherdist > $LOG/teacherdist.log 2>&1; echo "teacherdist rc=$?"
$PY -m research_reset.vodepth.heal export --exp-dir $E --update 250 --device mps > $LOG/export_u250.log 2>&1; echo "export rc=$?"; tail -1 $LOG/export_u250.log | cut -c1-300
python - <<PYEOF
import json,datetime,os
r=json.load(open('$E/exports/u0250.json')); n=r['backbone_params']; tot=n+26532904
ev=dict(t=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),kind='export_count',id='VOD-E032',update=250,backbone_params=n,neck_heads=26532904,total=tot,cap=248176158,within_cap=tot<=248176158,matches_harness_read=r.get('matches_harness_read'),backbone_sha256=r.get('backbone_sha256'),record='$E/exports/u0250.json')
open('$EV','a').write(json.dumps(ev)+'\n'); print(ev)
root=os.path.realpath('DepthModelMax_Research/.scratch/v5_macos_20261216'); out=[]
for f in ('$CK/latest.pt','$CK/export_u0250.pt'):
    if os.path.isfile(f) and not os.path.islink(f) and os.path.realpath(f).startswith(root+'/'):
        out.append([f,os.path.getsize(f)]); os.remove(f)
open('$EV','a').write(json.dumps(dict(t=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),kind='cleanup',id='VOD-E032',removed=out,kept='base_u0.pt, milestones, read dumps',reason='Amendment 31: latest.pt after the run; export regenerable'))+'\n'); print(out)
PYEOF
echo "post_e032 done $(date +%T)"
