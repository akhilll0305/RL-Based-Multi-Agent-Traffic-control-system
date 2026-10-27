#!/bin/bash
# 2026-10-26: grid4 with moving-vehicle (approach) inputs, 150 ep from the Phase 0 model (widened, new inputs start at 0).
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R4=sumo_files/grid4/turn18_dynamic.rou.xml
E4="20 40 60 80 100 120 140 final"
exp() {  # system, extra flags
  python scripts/phase1_grid4/run.py --mode train --episodes 150 --route-file $R4 --run-name approach --approach ${@:2} > logs/approach_$1.log 2>&1
  python tools/select_checkpoint.py --system $1 --approach --ckpt-dir outputs/checkpoints/$1_approach --episodes $E4 \
     --route-file $R4 --out outputs/selection/$1_approach.csv > logs/select_$1_approach.log 2>&1
  echo "$1 approach DONE: $(grep BEST logs/select_$1_approach.log)" >> logs/approach.log
}
exp grid4 &
exp cooperative --cooperative &
wait
echo "APPROACH GRID4 ALL DONE" >> logs/approach.log
