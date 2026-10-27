#!/bin/bash
# Step 1 (2026-10-26): evaluate every saved checkpoint on validation seeds 200000+ (10 ep).
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R4=sumo_files/grid4/turn18_dynamic.rou.xml
R8=sumo_files/grid8/turn18_dynamic.rou.xml
E8="20 40 60 80 100 120 140 160 180 200 220 240 260 280 300 final"
E4="20 40 60 80 100 120 140 final"
run() { python tools/select_checkpoint.py --system $1 --episodes $3 --route-file $2 --out outputs/selection/$1.csv > logs/select_$1.log 2>&1; echo "$1 DONE" >> logs/selection.log; }
run grid8 $R8 "$E8" &
run supervisor $R8 "$E8" &
run global_supervisor $R8 "$E8" &
( run grid4 $R4 "$E4"; run cooperative $R4 "$E4" ) &
wait
echo "SELECTION ALL DONE" >> logs/selection.log
