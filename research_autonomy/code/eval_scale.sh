#!/bin/bash
# usage: eval_scale.sh <ckpt> <out dir>   scores one branch on the exposed benchmark panels
mkdir -p $2; for d in NYUv2 KITTI ETH3D iBims-1 DDAD DIODE HAMMER; do python train_scale.py eval $1 ../../data/mb/$d ../../results/mb/$d/moge2.jsonl $2/$d.jsonl || exit 1; done
