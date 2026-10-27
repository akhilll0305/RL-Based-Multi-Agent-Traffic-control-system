#!/bin/bash
# Test seeds (100000+, 20 ep) for the checkpoints chosen on validation seeds.
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R8=sumo_files/grid8/turn18_dynamic.rou.xml
for s in grid8 supervisor global_supervisor; do
  python tools/select_checkpoint.py --system $s --episodes 260 --route-file $R8 --eval-seed 100000 --eval-episodes 20 \
     --out outputs/selection/test/$s.csv > logs/test_selected_$s.log 2>&1 &
done
wait
echo "TEST SELECTED DONE" >> logs/selection.log
