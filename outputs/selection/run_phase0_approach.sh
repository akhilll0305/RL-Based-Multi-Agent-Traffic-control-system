#!/bin/bash
# 2026-10-27: Phase 0 (single) with approach features: same settings as the paper run (900 ep, seed 42, calibrated demand).
# Checkpoints 100..900 of the old and the new run are scored on validation seeds 200000 (10 ep); the best of each
# is then run once on test seeds 100000 (20 ep).
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
L=logs/phase0_approach.log
V=outputs/selection/phase0
mkdir -p $V
echo "START $(date)" >> $L
python scripts/phase0_single/run.py --mode train --episodes 900 --seed 42 --approach --run-name approach \
  --model-path outputs/models/ddqn_traffic_final_approach.pth > logs/phase0_approach_train.log 2>&1
echo "trained $(date)" >> $L
for run in old new; do
  if [ $run = old ]; then CK=outputs/checkpoints/single; FL=""; else CK=outputs/checkpoints/single_approach; FL="--approach"; fi
  for ep in 100 200 300 400 500 600 700 800 900; do
    python scripts/evaluate_rl.py --phase 0 --model $CK/ddqn_episode_$ep.pth $FL --episodes 10 --workers 5 \
      --eval-seed 200000 --label val_${run}_$ep > /dev/null 2>&1
    mv outputs/results/rl_eval/single_val_${run}_$ep.csv $V/
  done
done
python - <<'PY' > $V/best.txt
import pandas as pd
for run in ('old', 'new'):
    r = {ep: pd.read_csv(f'outputs/selection/phase0/single_val_{run}_{ep}.csv').mean_time_in_system_all.mean()
         for ep in range(100, 1000, 100)}
    best = min(r, key=r.get)
    print(run, best, f'{r[best]:.3f}', ' '.join(f'{k}:{v:.2f}' for k, v in r.items()))
PY
cat $V/best.txt >> $L
while read run ep val rest; do
  if [ $run = old ]; then CK=outputs/checkpoints/single; FL=""; else CK=outputs/checkpoints/single_approach; FL="--approach"; fi
  python scripts/evaluate_rl.py --phase 0 --model $CK/ddqn_episode_$ep.pth $FL --episodes 20 --workers 5 \
    --label test_${run}_best >> $L 2>&1
done < $V/best.txt
echo "PHASE0 APPROACH DONE $(date)" >> $L
