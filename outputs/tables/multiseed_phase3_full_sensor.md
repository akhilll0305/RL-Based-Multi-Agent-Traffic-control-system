**Phase 3, full-sensor threat model (attacker fakes queue and moving counts; 8-channel LSTM detector, threshold 8 veh, persistence 1, picked on validation seeds)**

No attack: 183.26 ± 0.31 s; unreliable network only: 192.95 ± 0.55 s; guard (detector on, no attack): 183.28 ± 0.33 s (guard − no attack +0.02 s, 4/5 seeds worse, Wilcoxon p=0.116).

| Attack | Attack (no defence) | Attack cost | Seeds hurt | p cost (Holm) | Attack + defence | Defence gain | Seeds where defence helps | p (Holm) | Secure (+ unreliable network) | Recall | Precision | FPR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 183.39 ± 0.36 | +0.13 | 4/5 | 0.312 | 183.23 ± 0.38 | +0.15 | 4/5 | 0.398 | 193.49 ± 0.55 | 0.98 ± 0.00 | 0.93 ± 0.06 | 0.00 ± 0.00 |
| detector_aware | 183.58 ± 0.40 | +0.32 | 5/5 | 0.00698 | 183.73 ± 0.34 | -0.15 | 2/5 | 0.461 | 194.10 ± 0.67 | 0.75 ± 0.02 | 0.67 ± 0.11 | 0.01 ± 0.00 |
| ramp | 183.51 ± 0.38 | +0.25 | 5/5 | 0.0479 | 183.95 ± 0.39 | -0.44 | 0/5 | 0.000525 | 194.46 ± 0.93 | 0.03 ± 0.00 | 0.06 ± 0.02 | 0.01 ± 0.00 |
| replay | 183.95 ± 0.44 | +0.69 | 5/5 | 0.000107 | 183.99 ± 0.30 | -0.04 | 2/5 | 0.461 | 194.64 ± 0.53 | 0.01 ± 0.00 | 0.28 ± 0.03 | 0.00 ± 0.00 |
| hide | 186.14 ± 0.26 | +2.88 | 5/5 | 9.54e-06 | 185.82 ± 0.45 | +0.32 | 4/5 | 0.131 | 195.55 ± 0.71 | 0.24 ± 0.02 | 0.49 ± 0.03 | 0.01 ± 0.00 |

Time in system (s), mean ± sd over the 5 training seeds, 20 test episodes each. Attack cost = attack − no attack (positive = the attack hurts); p cost = Wilcoxon attack vs no attack, Holm over the 5 attacks. Defence gain = attack − defence (positive = the defence helps). p = Wilcoxon attack vs defence on the 20 episodes averaged over seeds, Holm-corrected over the 5 attacks. Recall / precision / FPR per screened sensor value.
