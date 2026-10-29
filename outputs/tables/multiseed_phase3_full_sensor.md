**Phase 3, full-sensor threat model (attacker fakes queue and moving counts; 8-channel LSTM detector, threshold 8 veh, persistence 1, picked on validation seeds)**

No attack: 183.26 ± 0.31 s; unreliable network only: 192.95 ± 0.55 s.

| Attack | Attack (no defence) | Attack + defence | Defence gain | Seeds where defence helps | p (Holm) | Secure (+ unreliable network) | Recall | Precision | FPR |
|---|---|---|---|---|---|---|---|---|---|
| random | 183.39 ± 0.36 | 183.23 ± 0.38 | +0.15 | 4/5 | 0.398 | 193.49 ± 0.55 | 0.98 ± 0.00 | 0.93 ± 0.06 | 0.00 ± 0.00 |
| detector_aware | 183.58 ± 0.40 | 183.73 ± 0.34 | -0.15 | 2/5 | 0.461 | 194.10 ± 0.67 | 0.75 ± 0.02 | 0.67 ± 0.11 | 0.01 ± 0.00 |
| ramp | 183.51 ± 0.38 | 183.95 ± 0.39 | -0.44 | 0/5 | 0.000525 | 194.46 ± 0.93 | 0.03 ± 0.00 | 0.06 ± 0.02 | 0.01 ± 0.00 |
| replay | 183.95 ± 0.44 | 183.99 ± 0.30 | -0.04 | 2/5 | 0.461 | 194.64 ± 0.53 | 0.01 ± 0.00 | 0.28 ± 0.03 | 0.00 ± 0.00 |
| hide | 186.14 ± 0.26 | 185.82 ± 0.45 | +0.32 | 4/5 | 0.131 | 195.55 ± 0.71 | 0.24 ± 0.02 | 0.49 ± 0.03 | 0.01 ± 0.00 |

Time in system (s), mean ± sd over the 5 training seeds, 20 test episodes each. Defence gain = attack − defence (positive = the defence helps). p = Wilcoxon attack vs defence on the 20 episodes averaged over seeds, Holm-corrected over the 5 attacks. Recall / precision / FPR per screened sensor value.
