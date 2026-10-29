| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| Max-pressure (reference) | 45.32 | 4.14 | 3375.41 |
| DDQN | 45.21 ± 0.02 (Δ -0.10, 5/5 seeds better, p=0.00315) | 4.01 ± 0.02 (Δ -0.13, 5/5 seeds better, p=1.91e-05) | 3376.00 ± 0.20 (Δ +0.59, 5/5 seeds better, p=0.469) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "Max-pressure"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
