| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| Webster (reference) | 156.98 | 15.72 | 5040.60 |
| Independent DDQN | 152.28 ± 0.38 (Δ -4.70, 5/5 seeds better, p=7.63e-06) | 13.05 ± 0.23 (Δ -2.67, 5/5 seeds better, p=3.81e-06) | 5038.66 ± 0.89 (Δ -1.94, 0/5 seeds better, p=0.0296) |
| Cooperative DDQN | 153.58 ± 1.38 (Δ -3.40, 5/5 seeds better, p=0.00143) | 13.90 ± 0.74 (Δ -1.81, 5/5 seeds better, p=0.000586) | 5037.65 ± 1.83 (Δ -2.95, 0/5 seeds better, p=0.00731) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "Webster"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
