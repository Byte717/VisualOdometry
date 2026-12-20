#!/bin/zsh
# stop the running fetch right after office_dslr_depth completes (terrace is a locked 'confirm' scene: must not be downloaded)
cd /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v6_development_20261216/session5
until grep -q "office_dslr_depth" logs/fetch_eth3d.log 2>/dev/null; do sleep 2; done
pkill -f fetch_eth3d.py
sleep 2
ls -la data/eth3d_archives | grep terrace >> logs/guard_terrace.log
