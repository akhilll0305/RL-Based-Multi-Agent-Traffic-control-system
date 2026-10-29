#!/bin/bash
# 2026-10-29: Phase 3 with the full-sensor threat model (--full-sensor) on all 5 seeds.
# The attacker fakes the queue AND moving-vehicle counts of an approach (same road sensor), and the
# detector (8-channel LSTM residual) screens both. Detector settings are picked on validation seeds
# (200000+, 10 episodes, seed-42 model) over threshold x persistence, then every seed is tested once
# on test seeds (100000+, 20 episodes). Skips steps whose outputs exist.
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R8=sumo_files/grid8/turn18_dynamic.rou.xml
SEEDS="42 1042 2042 3042 4042"
SEL=outputs/selection/multiseed
RES=outputs/results/main_turn18_dynamic
J=outputs/selection/phase3_full_jobs
L=logs/phase3_full.log
ATTACKS="random detector_aware ramp replay hide"
mkdir -p $J logs
log() { echo "$* $(date)" >> $L; }
run4() { tr '\n' '\0' < "$1" | xargs -0 -P 4 -I@@ bash -c "@@"; }
sfx() { [ "$1" = 42 ] && echo "" || echo "_s$1"; }
model() {   # model flags for seed $1
  local S=$1 EP
  if [ $S = 42 ]; then echo "--route-file $R8 --approach --ckpt-root outputs/checkpoints/supervisor_approach --ckpt-tag episode_60"; return; fi
  read EP VAL < $SEL/supervisor_s$S.best; [ -n "$EP" ] || { echo "MISSING_BEST"; return; }
  [ "$EP" = final ] && T=final || T=episode_$EP
  echo "--route-file $R8 --approach --ckpt-root outputs/checkpoints/supervisor_approach_s$S --ckpt-tag $T"
}
log "START"
for S in $SEEDS; do model $S | grep -q MISSING_BEST && { log "STOP: no supervisor .best for seed $S"; exit 1; }; done

# ---- 1. clean data (100 episodes, seeds 300000+) with queue + moving counts, all seeds ----
: > $J/collect.txt
for S in $SEEDS; do D=data/security_full$(sfx $S); for i in 0 1 2 3; do
  [ -f $D/part$i/baseline_states.npy ] || echo "python scripts/phase3_security/collect_data.py --episodes 25 --sumo-seed $((300000 + 25*i)) $(model $S) --full-sensor --output-dir $D/part$i > logs/p3f_collect$(sfx $S)_$i.log 2>&1" >> $J/collect.txt
done; done
run4 $J/collect.txt
for S in $SEEDS; do
  D=data/security_full$(sfx $S)
  [ -f $D/baseline_states.npy ] || python - $D <<'PY'
import sys, numpy as np
D = sys.argv[1]; states, lengths = [], []
for i in range(4):
    states.append(np.load(f'{D}/part{i}/baseline_states.npy'))
    m = np.load(f'{D}/part{i}/baseline_metadata.npz'); lengths += m['episode_lengths'].tolist(); tls = m['tls_ids']
lengths = np.array(lengths, dtype=np.int32)
starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int32)
np.save(f'{D}/baseline_states.npy', np.concatenate(states).astype(np.float32))
np.savez(f'{D}/baseline_metadata.npz', episode_lengths=lengths, episode_start_indices=starts, tls_ids=tls)
print(D, np.concatenate(states).shape)
PY
  [ -f $D/train_states.npy ] || python scripts/phase3_security/split_data.py --states-path $D/baseline_states.npy --meta-path $D/baseline_metadata.npz --output-dir $D > logs/p3f_split$(sfx $S).log 2>&1
done
log "collected"

# ---- 2. 8-channel LSTM per seed ----
: > $J/lstm.txt
for S in $SEEDS; do D=data/security_full$(sfx $S); OUT=$RES/security_full$(sfx $S); LSTM=outputs/checkpoints/security_full$(sfx $S)/lstm_predictor.pth
  mkdir -p $OUT
  [ -f $LSTM ] || echo "python scripts/phase3_security/train_lstm.py --train-states $D/train_states.npy --train-meta $D/train_metadata.npz --val-states $D/val_states.npy --val-meta $D/val_metadata.npz --checkpoint-path $LSTM --history-path $OUT/lstm_training_history.csv > logs/p3f_lstm$(sfx $S).log 2>&1" >> $J/lstm.txt
done
run4 $J/lstm.txt
for S in $SEEDS; do [ -f outputs/checkpoints/security_full$(sfx $S)/lstm_predictor.pth ] || { log "STOP: LSTM missing for seed $S"; exit 1; }; done
log "lstm trained"

# ---- 3. tune the detector on validation seeds (seed-42 model) ----
TUNE=$RES/security_full_tune
COMMON="--episodes 10 --eval-seed 200000 $(model 42) --full-sensor --lstm-checkpoint outputs/checkpoints/security_full/lstm_predictor.pth --results-dir $TUNE"
: > $J/tune.txt
for a in $ATTACKS; do
  [ -f $TUNE/${a}_attack/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py $COMMON --attack-type $a --scenarios attack --tag _attack > logs/p3f_tune_${a}_attack.log 2>&1" >> $J/tune.txt
  for th in 3 5 8; do for p in 1 2; do
    [ -f $TUNE/${a}_t${th}_p$p/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py $COMMON --attack-type $a --scenarios defense --detector residual --residual-threshold $th --persistence $p --spike-rollback --tag _t${th}_p$p > logs/p3f_tune_${a}_t${th}_p$p.log 2>&1" >> $J/tune.txt
  done; done
done
run4 $J/tune.txt
python - $TUNE "$ATTACKS" > $TUNE/choice.txt <<'PY'
import sys, pandas as pd
T, attacks = sys.argv[1], sys.argv[2].split()
tis = lambda f: pd.read_csv(f).mean_time_in_system_all.iloc[0]
att = sum(tis(f'{T}/{a}_attack/scenario_comparison.csv') for a in attacks) / len(attacks)
res = {(th, p): sum(tis(f'{T}/{a}_t{th}_p{p}/scenario_comparison.csv') for a in attacks) / len(attacks)
       for th in (3, 5, 8) for p in (1, 2)}
for k, v in sorted(res.items(), key=lambda kv: kv[1]):
    print(f'# threshold {k[0]} persistence {k[1]}: defense {v:.2f} s (attack, no defense {att:.2f} s)', file=sys.stderr)
th, p = min(res, key=res.get)
print(th, p, f'{res[(th, p)]:.2f}', f'{att:.2f}')
PY
read TH P DEF ATT < $TUNE/choice.txt; [ -n "$P" ] || { log "STOP: tuning failed"; exit 1; }
log "tuned: threshold $TH persistence $P (val defense $DEF s vs attack $ATT s)"

# ---- 4. test every seed once (seeds 100000+, 20 episodes) ----
: > $J/test.txt
for S in $SEEDS; do
  OUT=$RES/security_full$(sfx $S); LSTM=outputs/checkpoints/security_full$(sfx $S)/lstm_predictor.pth
  BASE="--episodes 20 $(model $S) --full-sensor --lstm-checkpoint $LSTM --results-dir $OUT --detector residual --residual-threshold $TH --persistence $P --spike-rollback"
  [ -f $OUT/clean/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py $BASE --attack-type hide --scenarios baseline guard unreliable --tag _clean > logs/p3f_test$(sfx $S)_clean.log 2>&1 && mv $OUT/hide_clean $OUT/clean" >> $J/test.txt
  for a in $ATTACKS; do
    [ -f $OUT/$a/scenario_comparison.csv ] || echo "python scripts/phase3_security/run_scenarios.py $BASE --attack-type $a --scenarios attack defense secure > logs/p3f_test$(sfx $S)_$a.log 2>&1" >> $J/test.txt
  done
done
run4 $J/test.txt
for S in $SEEDS; do for d in clean $ATTACKS; do
  [ -f $RES/security_full$(sfx $S)/$d/scenario_comparison.csv ] || log "MISSING seed $S $d"
done; done
log "PHASE3 FULL DONE"
