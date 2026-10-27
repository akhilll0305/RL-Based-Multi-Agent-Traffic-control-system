#!/bin/bash
# 2026-10-27: Phase 3 (security) rerun on the new local-supervisor model with approach features
# (supervisor_approach episode_60, picked on validation). Same steps and settings as the 2026-10-22 run:
# 100 clean episodes (seeds 300000+) -> split -> LSTM -> every attack on test seeds 100000+, 20 episodes,
# final detector (residual 5 veh, persistence 2, spike rollback) and the original z-score detector as ablation.
# Detector settings are NOT retuned (they were chosen on validation seeds for the old model).
cd "D:/My Stuff/Projects/RL-Based-Multi-Agent-Traffic-control-system"
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 MPLBACKEND=Agg
R8=sumo_files/grid8/turn18_dynamic.rou.xml
L=logs/phase3_approach.log
D=data/security_approach
OUT=outputs/results/main_turn18_dynamic/security_approach
LSTM=outputs/checkpoints/security_approach/lstm_predictor.pth
MODEL="--route-file $R8 --approach --ckpt-root outputs/checkpoints/supervisor_approach --ckpt-tag episode_60"
mkdir -p $D $OUT

echo "START $(date)" >> $L
for i in 0 1 2 3; do
  python scripts/phase3_security/collect_data.py --episodes 25 --sumo-seed $((300000 + 25*i)) $MODEL \
    --output-dir $D/part$i > logs/p3a_collect_$i.log 2>&1 &
done
wait
python - <<'PY'
import numpy as np
D = 'data/security_approach'
states, lengths = [], []
for i in range(4):
    states.append(np.load(f'{D}/part{i}/baseline_states.npy'))
    m = np.load(f'{D}/part{i}/baseline_metadata.npz')
    lengths.extend(m['episode_lengths'].tolist()); tls = m['tls_ids']
lengths = np.array(lengths, dtype=np.int32)
starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int32)
np.save(f'{D}/baseline_states.npy', np.concatenate(states).astype(np.float32))
np.savez(f'{D}/baseline_metadata.npz', episode_lengths=lengths, episode_start_indices=starts, tls_ids=tls)
print('merged', len(lengths), 'episodes')
PY
echo "collected $(date)" >> $L

python scripts/phase3_security/validate_data.py --states-path $D/baseline_states.npy --meta-path $D/baseline_metadata.npz \
  --output-dir $D/validation > logs/p3a_validate.log 2>&1
python scripts/phase3_security/split_data.py --states-path $D/baseline_states.npy --meta-path $D/baseline_metadata.npz \
  --output-dir $D > logs/p3a_split.log 2>&1
python scripts/phase3_security/train_lstm.py --train-states $D/train_states.npy --train-meta $D/train_metadata.npz \
  --val-states $D/val_states.npy --val-meta $D/val_metadata.npz --checkpoint-path $LSTM \
  --history-path $OUT/lstm_training_history.csv > logs/p3a_lstm.log 2>&1
A=outputs/analysis/security/lstm_eval; cp -r $A ${A}_old_backup 2>/dev/null   # evaluate_lstm writes its figures here
python scripts/phase3_security/evaluate_lstm.py --val-states $D/val_states.npy --val-meta $D/val_metadata.npz \
  --checkpoint $LSTM > logs/p3a_lstm_eval.log 2>&1
mv outputs/results/security/lstm_eval_*.csv $OUT/ 2>/dev/null; rmdir outputs/results/security 2>/dev/null
mkdir -p $OUT/lstm_eval; mv $A/* $OUT/lstm_eval/ 2>/dev/null; [ -d ${A}_old_backup ] && { rm -rf $A; mv ${A}_old_backup $A; }
echo "lstm trained $(date)" >> $L

# 10 scenario runs, 4 at a time
{
  for a in random detector_aware ramp replay hide; do
    echo "--attack-type $a --detector residual --residual-threshold 5 --persistence 2 --spike-rollback --tag _residual_v2"
    echo "--attack-type $a --scenarios guard defense secure"
  done
} | xargs -P 4 -I{} sh -c "python scripts/phase3_security/run_scenarios.py --episodes 20 $MODEL --lstm-checkpoint $LSTM --results-dir $OUT {} > \"logs/p3a_run_\$(echo '{}' | tr -c 'a-z0-9_' '_' | cut -c1-60).log\" 2>&1"
echo "PHASE3 APPROACH DONE $(date)" >> $L
