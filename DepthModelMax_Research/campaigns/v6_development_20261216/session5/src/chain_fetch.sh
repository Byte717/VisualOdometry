#!/bin/zsh
cd /Users/Shared/Code/Projects/VisualOdometry
source /Users/Shared/Code/Globals/globalEnv/bin/activate
S5=DepthModelMax_Research/campaigns/v6_development_20261216/session5
until [ -f $S5/logs/guard_terrace.log ]; do sleep 5; done
# account any partial terrace bytes as a failed transfer (never completed; scene is locked) and remove them
python - <<'P'
import sys, glob, os, json
sys.path.insert(0, 'DepthModelMax_Research/campaigns/v6_development_20261216/session5/src')
import s5net
tot = 0
for f in glob.glob(str(s5net.S5 / 'data' / 'eth3d_archives' / 'terrace*')):
    tot += os.path.getsize(f); os.remove(f)
if tot:
    s5net.ledger_add({'kind': 'failed_transfers', 'session': 'S5', 'what': 'terrace partial download (locked confirm scene; aborted by guard, deleted unread)', 'actual_bytes': tot})
print('terrace partial bytes recorded', tot)
P
python $S5/src/fetch_eth3d.py courtyard kicker > $S5/logs/fetch_eth3d_2.log 2>&1
python $S5/src/build_eth3d_views.py meadow office courtyard kicker > $S5/logs/build_eth3d_views.log 2>&1
