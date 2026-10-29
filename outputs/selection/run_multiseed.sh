#!/bin/bash
# Multi-seed run: 4 new training seeds (seed 42 is the committed run), full independent chain per seed,
# same settings and selection rules as seed 42 (commit a644aa8):
#   Phase 0 (900 ep, scratch) -> grid4 indep + coop (150 ep, from that seed's Phase 0 ep900, approach inputs)
#   -> grid8 (300 ep, from that seed's val-best coop) -> local + global supervisors (300 ep, from val-best grid8)
#   -> Phase 3 on the val-best local supervisor.
# Every reported model is picked on validation seeds 200000 and tested once on 100000 (20 ep).
# Max 4 heavy processes at a time. Safe to rerun: finished steps are skipped.
#   nohup bash outputs/selection/run_multiseed.sh > logs/multiseed.out 2>&1 &
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
SEEDS="1042 2042 3042 4042"
R4=sumo_files/grid4/turn18_dynamic.rou.xml
R8=sumo_files/grid8/turn18_dynamic.rou.xml
E4="20 40 60 80 100 120 140 final"
P8=("20 40 60 80" "100 120 140 160" "180 200 220 240" "260 280 300 final")
SEL=outputs/selection/multiseed
L=logs/multiseed.log
mkdir -p $SEL $SEL/test logs
log() { echo "$* $(date)" >> $L; }
tag() { [ "$1" = final ] && echo final || echo episode_$1; }
run4() {   # run the commands in the given file, 4 at a time
  tr '\n' '\0' < "$1" | xargs -0 -P 4 -I@@ bash -c "@@"
}
best() {   # merge part CSVs ($2...) into $1.csv and write "<ckpt> <val>" to $1.best
  python - "$@" <<'PY'
import sys, pandas as pd
out, parts = sys.argv[1], sys.argv[2:]
d = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
d.to_csv(out + '.csv', index=False)
b = d.loc[d.mean_time_in_system_all.idxmin()]
open(out + '.best', 'w').write(f"{b.checkpoint} {b.mean_time_in_system_all:.2f}")
PY
}

log "START"

# ---------------- Phase 0 ----------------
J=$SEL/jobs_p0.txt; : > $J
for S in $SEEDS; do
  [ -f outputs/checkpoints/single_s$S/ddqn_episode_900.pth ] || echo "python scripts/phase0_single/run.py --mode train --episodes 900 --seed $S --run-name s$S --model-path outputs/models/ddqn_traffic_final_s$S.pth > logs/ms_p0_s$S.log 2>&1" >> $J
done
run4 $J; log "phase0 trained"
J=$SEL/jobs_p0val.txt; : > $J
for S in $SEEDS; do for ep in 100 200 300 400 500 600 700 800 900; do
  [ -f $SEL/single_val_s${S}_$ep.csv ] || echo "python scripts/evaluate_rl.py --phase 0 --model outputs/checkpoints/single_s$S/ddqn_episode_$ep.pth --episodes 10 --workers 2 --eval-seed 200000 --label val_s${S}_$ep > /dev/null 2>&1 && mv outputs/results/rl_eval/single_val_s${S}_$ep.csv $SEL/" >> $J
done; done
run4 $J
J=$SEL/jobs_p0test.txt; : > $J
for S in $SEEDS; do
  python - $S <<'PY' > $SEL/single_s$S.best
import sys, pandas as pd
s = sys.argv[1]
r = {ep: pd.read_csv(f'outputs/selection/multiseed/single_val_s{s}_{ep}.csv').mean_time_in_system_all.mean() for ep in range(100, 1000, 100)}
b = min(r, key=r.get); print(b, f'{r[b]:.2f}')
PY
  read EP VAL < $SEL/single_s$S.best
  [ -f $SEL/test/single_s$S.csv ] || echo "python scripts/evaluate_rl.py --phase 0 --model outputs/checkpoints/single_s$S/ddqn_episode_$EP.pth --episodes 20 --workers 2 --label test_s$S > /dev/null 2>&1 && mv outputs/results/rl_eval/single_test_s$S.csv $SEL/test/single_s$S.csv" >> $J
done
run4 $J; log "phase0 selected+tested: $(cat $SEL/single_s*.best | tr '\n' ' ')"

# ---------------- Phase 1 grid4 ----------------
J=$SEL/jobs_g4.txt; : > $J
for S in $SEEDS; do for sys in grid4 cooperative; do
  F=""; [ $sys = cooperative ] && F="--cooperative"
  [ -f outputs/checkpoints/${sys}_approach_s$S/tls_1_final.pth ] || echo "python scripts/phase1_grid4/run.py --mode train --episodes 150 --seed $S --route-file $R4 --approach --run-name approach_s$S $F --pretrained-model outputs/checkpoints/single_s$S/ddqn_episode_900.pth > logs/ms_${sys}_s$S.log 2>&1" >> $J
done; done
run4 $J; log "grid4 trained"
J=$SEL/jobs_g4sel.txt; : > $J
for S in $SEEDS; do for sys in grid4 cooperative; do
  echo "python tools/select_checkpoint.py --system $sys --approach --ckpt-dir outputs/checkpoints/${sys}_approach_s$S --episodes $E4 --route-file $R4 --out $SEL/${sys}_s$S.csv > logs/ms_sel_${sys}_s$S.log 2>&1" >> $J
done; done
run4 $J
J=$SEL/jobs_g4test.txt; : > $J
for S in $SEEDS; do for sys in grid4 cooperative; do
  best $SEL/${sys}_s$S $SEL/${sys}_s$S.csv; read EP VAL < $SEL/${sys}_s$S.best
  echo "python tools/select_checkpoint.py --system $sys --approach --ckpt-dir outputs/checkpoints/${sys}_approach_s$S --episodes $EP --route-file $R4 --eval-seed 100000 --eval-episodes 20 --out $SEL/test/${sys}_s$S.csv > logs/ms_test_${sys}_s$S.log 2>&1" >> $J
done; done
run4 $J; log "grid4 selected+tested: $(cd $SEL && grep -H . grid4_s*.best cooperative_s*.best | tr '\n' ' ')"

# ---------------- Phase 2 grid8 ----------------
J=$SEL/jobs_g8.txt; : > $J
for S in $SEEDS; do
  read EP VAL < $SEL/cooperative_s$S.best
  [ -f outputs/checkpoints/grid8_approach_s$S/tls_1_final.pth ] || echo "python scripts/phase2_hierarchy/baseline.py --mode train --episodes 300 --seed $S --route-file $R8 --approach --run-name approach_s$S --init-ckpt outputs/checkpoints/cooperative_approach_s$S/{tls}_$(tag $EP).pth > logs/ms_grid8_s$S.log 2>&1" >> $J
done
run4 $J; log "grid8 trained"
sel8() {   # system, ckpt-dir prefix: 4 parts per seed, then merge
  local J=$SEL/jobs_sel_$1.txt; : > $J
  for S in $SEEDS; do for i in 0 1 2 3; do
    echo "python tools/select_checkpoint.py --system $1 --approach --ckpt-dir $2_s$S --episodes ${P8[$i]} --route-file $R8 --out $SEL/$1_s${S}_p$i.csv > logs/ms_sel_$1_s${S}_p$i.log 2>&1" >> $J
  done; done
  run4 $J
  for S in $SEEDS; do best $SEL/$1_s$S $SEL/$1_s${S}_p{0,1,2,3}.csv; done
}
sel8 grid8 outputs/checkpoints/grid8_approach
log "grid8 selected: $(cd $SEL && grep -H . grid8_s*.best | tr '\n' ' ')"

# ---------------- Phase 2 supervisors ----------------
J=$SEL/jobs_sup.txt; : > $J
for S in $SEEDS; do
  read EP VAL < $SEL/grid8_s$S.best
  for sys in local_supervisor global_supervisor; do
    short=${sys%_supervisor}; dir=supervisor; [ $short = global ] && dir=global_supervisor
    [ -f outputs/checkpoints/${dir}_approach_s$S/supervisors/supervisor_a_final.pth ] || echo "python scripts/phase2_hierarchy/$sys.py --mode train --episodes 300 --seed $S --route-file $R8 --approach --run-name approach_s$S --init-ckpt outputs/checkpoints/grid8_approach_s$S/{tls}_$(tag $EP).pth > logs/ms_${short}_s$S.log 2>&1" >> $J
  done
done
run4 $J; log "supervisors trained"
sel8 supervisor outputs/checkpoints/supervisor_approach
sel8 global_supervisor outputs/checkpoints/global_supervisor_approach
log "supervisors selected: $(cd $SEL && grep -H . supervisor_s*.best global_supervisor_s*.best | tr '\n' ' ')"

J=$SEL/jobs_g8test.txt; : > $J
for S in $SEEDS; do for sys in grid8 supervisor global_supervisor; do
  read EP VAL < $SEL/${sys}_s$S.best
  echo "python tools/select_checkpoint.py --system $sys --approach --ckpt-dir outputs/checkpoints/${sys}_approach_s$S --episodes $EP --route-file $R8 --eval-seed 100000 --eval-episodes 20 --out $SEL/test/${sys}_s$S.csv > logs/ms_test_${sys}_s$S.log 2>&1" >> $J
done; done
run4 $J; log "PHASE 0-2 DONE"

# ---------------- Phase 3 ----------------
for S in $SEEDS; do
  read EP VAL < $SEL/supervisor_s$S.best
  D=data/security_approach_s$S; OUT=outputs/results/main_turn18_dynamic/security_approach_s$S
  LSTM=outputs/checkpoints/security_approach_s$S/lstm_predictor.pth
  MODEL="--route-file $R8 --approach --ckpt-root outputs/checkpoints/supervisor_approach_s$S --ckpt-tag $(tag $EP)"
  mkdir -p $D $OUT
  if [ ! -f $LSTM ]; then
    J=$SEL/jobs_p3c_s$S.txt; : > $J
    for i in 0 1 2 3; do
      echo "python scripts/phase3_security/collect_data.py --episodes 25 --sumo-seed $((300000 + 25*i)) $MODEL --output-dir $D/part$i > logs/ms_p3collect_s${S}_$i.log 2>&1" >> $J
    done
    run4 $J
    python - $D <<'PY'
import sys, numpy as np
D = sys.argv[1]; states, lengths = [], []
for i in range(4):
    states.append(np.load(f'{D}/part{i}/baseline_states.npy'))
    m = np.load(f'{D}/part{i}/baseline_metadata.npz'); lengths += m['episode_lengths'].tolist(); tls = m['tls_ids']
lengths = np.array(lengths, dtype=np.int32)
starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int32)
np.save(f'{D}/baseline_states.npy', np.concatenate(states).astype(np.float32))
np.savez(f'{D}/baseline_metadata.npz', episode_lengths=lengths, episode_start_indices=starts, tls_ids=tls)
PY
    python scripts/phase3_security/split_data.py --states-path $D/baseline_states.npy --meta-path $D/baseline_metadata.npz --output-dir $D > logs/ms_p3split_s$S.log 2>&1
    python scripts/phase3_security/train_lstm.py --train-states $D/train_states.npy --train-meta $D/train_metadata.npz \
      --val-states $D/val_states.npy --val-meta $D/val_metadata.npz --checkpoint-path $LSTM \
      --history-path $OUT/lstm_training_history.csv > logs/ms_p3lstm_s$S.log 2>&1
  fi
  J=$SEL/jobs_p3_s$S.txt; : > $J
  for a in random detector_aware ramp replay hide; do
    [ -f $OUT/${a}_residual_v2/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py --episodes 20 $MODEL --lstm-checkpoint $LSTM --results-dir $OUT --attack-type $a --detector residual --residual-threshold 5 --persistence 2 --spike-rollback --tag _residual_v2 > logs/ms_p3_s${S}_${a}_final.log 2>&1" >> $J
    [ -f $OUT/$a/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py --episodes 20 $MODEL --lstm-checkpoint $LSTM --results-dir $OUT --attack-type $a --scenarios guard defense secure > logs/ms_p3_s${S}_${a}_z.log 2>&1" >> $J
  done
  run4 $J; log "phase3 s$S done"
done
log "MULTISEED ALL DONE"
