#!/bin/bash
# Step 2 (2026-10-26): training-stability variants, grid4 independent, 150 ep from the Phase 0 model.
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R4=sumo_files/grid4/turn18_dynamic.rou.xml
E4="20 40 60 80 100 120 140 final"
exp() {  # name, extra flags
  python scripts/phase1_grid4/run.py --mode train --episodes 150 --route-file $R4 --run-name $1 ${@:2} > logs/step2_$1.log 2>&1
  python tools/select_checkpoint.py --system grid4 --ckpt-dir outputs/checkpoints/grid4_$1 --episodes $E4 \
     --route-file $R4 --out outputs/selection/grid4_$1.csv > logs/select_grid4_$1.log 2>&1
  echo "$1 DONE: $(grep BEST logs/select_grid4_$1.log)" >> logs/step2.log
}
exp e1_huber --loss huber --reward-scale 0.1
exp e2_tu2 --target-update 2
exp e3_both --loss huber --reward-scale 0.1 --target-update 2
echo "STEP2 GRID4 ALL DONE" >> logs/step2.log
