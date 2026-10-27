#!/bin/bash
# 2026-10-26: Phase 2 with moving-vehicle (approach) inputs. Same settings as the paper runs (300 ep each).
# grid8 starts from cooperative_approach episode 80 (picked on validation); supervisors from the best grid8_approach
# checkpoint on validation. Every row is chosen on validation seeds 200000, then run once on test seeds 100000.
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R8=sumo_files/grid8/turn18_dynamic.rou.xml
L=logs/approach8.log
OLD_BEST=185.12     # old grid8 plain DDQN, best checkpoint on validation
# RESUME 2026-10-27: first run stopped because the merge step crashed (duplicate index) and left .best empty.
# Real grid8 best on validation: episode 280 = 184.52 s (< 185.12), so the gate passes.
select4() {   # system, ckpt-dir: 16 checkpoints in 4 parallel parts, merged into outputs/selection/<system>_approach.csv
  local parts=("20 40 60 80" "100 120 140 160" "180 200 220 240" "260 280 300 final")
  for i in 0 1 2 3; do
    python tools/select_checkpoint.py --system $1 --approach --ckpt-dir $2 --episodes ${parts[$i]} \
      --route-file $R8 --out outputs/selection/$1_approach_p$i.csv > logs/select_$1_approach_p$i.log 2>&1 &
  done
  wait
  python - "$1" <<'PY'
import sys, pandas as pd
s = sys.argv[1]
d = pd.concat([pd.read_csv(f'outputs/selection/{s}_approach_p{i}.csv') for i in range(4)], ignore_index=True)
d.to_csv(f'outputs/selection/{s}_approach.csv', index=False)
b = d.loc[d.mean_time_in_system_all.idxmin()]
open(f'outputs/selection/{s}_approach.best', 'w').write(f"{b.checkpoint} {b.mean_time_in_system_all:.2f}")
PY
  echo "$1 approach selection: $(cat outputs/selection/$1_approach.best)" >> $L
}
tag() { [ "$1" = final ] && echo final || echo episode_$1; }

echo "RESUME $(date)" >> $L
echo "280 184.52" > outputs/selection/grid8_approach.best
echo "grid8 approach selection (fixed): 280 184.52" >> $L
G8EP=280
python tools/select_checkpoint.py --system grid8 --approach --ckpt-dir outputs/checkpoints/grid8_approach --episodes 280 --route-file $R8 --eval-seed 100000 --eval-episodes 20 --out outputs/selection/test/grid8_approach.csv > logs/test_grid8_approach.log 2>&1 &
INIT="outputs/checkpoints/grid8_approach/{tls}_$(tag $G8EP).pth"
python scripts/phase2_hierarchy/local_supervisor.py --mode train --episodes 300 --route-file $R8 --approach \
   --run-name approach --init-ckpt "$INIT" > logs/approach8_local.log 2>&1 &
python scripts/phase2_hierarchy/global_supervisor.py --mode train --episodes 300 --route-file $R8 --approach \
   --run-name approach --init-ckpt "$INIT" > logs/approach8_global.log 2>&1 &
wait
echo "supervisors trained $(date)" >> $L
select4 supervisor outputs/checkpoints/supervisor_approach
select4 global_supervisor outputs/checkpoints/global_supervisor_approach
for s in supervisor global_supervisor; do
  read EP VAL < outputs/selection/${s}_approach.best
  python tools/select_checkpoint.py --system $s --approach --ckpt-dir outputs/checkpoints/${s}_approach --episodes $EP \
     --route-file $R8 --eval-seed 100000 --eval-episodes 20 --out outputs/selection/test/${s}_approach.csv > logs/test_${s}_approach.log 2>&1 &
done
wait
echo "test: $(grep -h BEST logs/test_*_approach.log | tr '\n' ' ')" >> $L
echo "APPROACH8 ALL DONE $(date)" >> $L
