#!/bin/bash
# Re-run grid4 (independent) validation selection + test for s1042/s2042: SUMO crashed during selection,
# the .best file was not written and the test step reused a stale episode number.
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R4=$(grep '^R4=' outputs/selection/run_multiseed.sh | cut -d= -f2)
SEL=outputs/selection/multiseed
for S in 1042 2042; do
  python tools/select_checkpoint.py --system grid4 --approach --ckpt-dir outputs/checkpoints/grid4_approach_s$S \
    --episodes 20 40 60 80 100 120 140 final --route-file $R4 --out $SEL/grid4_s$S.csv > logs/ms_sel_grid4_s${S}_fix.log 2>&1
  python - $SEL/grid4_s$S <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1] + '.csv'); b = d.loc[d.mean_time_in_system_all.idxmin()]
open(sys.argv[1] + '.best', 'w').write(f"{b.checkpoint} {b.mean_time_in_system_all:.2f}\n")
PY
  read EP VAL < $SEL/grid4_s$S.best || continue
  python tools/select_checkpoint.py --system grid4 --approach --ckpt-dir outputs/checkpoints/grid4_approach_s$S \
    --episodes $EP --route-file $R4 --eval-seed 100000 --eval-episodes 20 --out $SEL/test/grid4_s$S.csv > logs/ms_test_grid4_s${S}_fix.log 2>&1
  echo "fix grid4_s$S: $EP $VAL $(date)" >> logs/multiseed.log
done
