**Phase 3, queue-only threat model (attacker fakes queue counts only; 4-channel LSTM detector, threshold 5 veh, persistence 2, settings from the old model) - superseded, kept for transparency**

No attack: 183.26 ± 0.31 s; unreliable network only: 192.95 ± 0.55 s.

| Attack | Attack (no defence) | Attack + defence | Defence gain | Seeds where defence helps | p (Holm) | Secure (+ unreliable network) | Recall | Precision | FPR |
|---|---|---|---|---|---|---|---|---|---|
| random | 183.39 ± 0.36 | 183.79 ± 0.41 | -0.40 | 0/5 | 0.0211 | 194.29 ± 1.65 | 0.02 ± 0.00 | 0.13 ± 0.03 | 0.00 ± 0.00 |
| detector_aware | 183.74 ± 0.34 | 183.64 ± 0.41 | +0.09 | 4/5 | 0.0769 | 193.78 ± 0.91 | 0.07 ± 0.01 | 0.21 ± 0.01 | 0.01 ± 0.00 |
| ramp | 183.51 ± 0.38 | 183.79 ± 0.35 | -0.28 | 0/5 | 0.269 | 194.10 ± 0.93 | 0.03 ± 0.01 | 0.22 ± 0.07 | 0.00 ± 0.00 |
| replay | 183.97 ± 0.37 | 184.24 ± 0.60 | -0.27 | 2/5 | 0.605 | 194.38 ± 0.69 | 0.00 ± 0.00 | 0.23 ± 0.09 | 0.00 ± 0.00 |
| hide | 184.11 ± 0.54 | 184.24 ± 0.44 | -0.12 | 1/5 | 0.286 | 194.22 ± 0.66 | 0.05 ± 0.01 | 0.09 ± 0.01 | 0.01 ± 0.00 |

Time in system (s), mean ± sd over the 5 training seeds, 20 test episodes each. Defence gain = attack − defence (positive = the defence helps). p = Wilcoxon attack vs defence on the 20 episodes averaged over seeds, Holm-corrected over the 5 attacks. Recall / precision / FPR per screened sensor value.
