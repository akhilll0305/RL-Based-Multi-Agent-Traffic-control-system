| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| DDQN (reference) | 184.43 | 14.86 | 8701.11 |
| Local supervisor | 183.26 ± 0.31 (Δ -1.17, 5/5 seeds better, p=5.72e-06) | 14.17 ± 0.06 (Δ -0.69, 5/5 seeds better, p=3.81e-06) | 8701.14 ± 1.37 (Δ +0.03, 3/5 seeds better, p=0.668) |
| Global supervisor | 183.38 ± 0.33 (Δ -1.05, 5/5 seeds better, p=3.81e-06) | 14.29 ± 0.18 (Δ -0.57, 5/5 seeds better, p=3.81e-06) | 8701.98 ± 2.38 (Δ +0.88, 3/5 seeds better, p=0.558) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "DDQN"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
