# Phase 3 security, old vs new local-supervisor model (new = approach features, episode 60 picked on validation)
Test seeds 100000-100019, 20 episodes per cell, mean_time_in_system_all (s). Paired Wilcoxon on episode seed.
Detector settings unchanged from 2026-10-22 (residual 5 veh, persistence 2, spike rollback). New LSTM: MAE 0.70, p95 2.29 veh
(old 0.78 / 2.5). Attacks change only the 4 queue readings; the 4 moving-vehicle inputs are not attacked.

| | Old model | New model |
|---|---|---|
| No attack | 190.81 | 183.77 |
| Unreliable network | 199.57 | 193.11 |
| Guard, final detector (FPR) | 190.83 (0.1%, p=0.32) | 183.81 (0.0%, p=0.18) |
| Guard, z-score detector (FPR) | 195.76 (13%) | 184.95 (12.8%) |

| Attack | Attack, no defence: old → new | Final defence: old → new | Z-score defence: old → new | Secure (final): old → new |
|---|---|---|---|---|
| random | 190.51 → 184.03 (p=0.22) | 190.81 → 184.16 | 196.07 → 185.25 | 200.7 → 194.5 |
| detector-aware | 190.94 → 184.29 (p=0.008) | 191.01 → 184.28 | 197.22 → 184.89 | 200.1 → 194.0 |
| ramp | 191.73 → 184.16 (p=0.012) | 191.25 → 184.20 | 197.15 → 187.17 | 201.9 → 194.0 |
| replay | 191.68 → 184.55 (p=0.003) | 191.84 → 184.39 | 197.68 → 186.54 | 202.8 → 195.1 |
| hide | 197.96 → 185.01 (p<0.001) | 195.88 → 184.72 (new: p=0.35 vs attack, 23% recovered) | 210.16 → 188.38 | 203.7 → 194.2 |

p in the attack column = attack vs no attack (new model). Hide damage: old +7.2 s, new +1.2 s.
