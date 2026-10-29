| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| Webster (reference) | 45.47 | 4.36 | 3375.96 |
| DDQN | 45.21 ± 0.02 (Δ -0.25, 5/5 seeds better, p=1.91e-06) | 4.03 ± 0.05 (Δ -0.34, 5/5 seeds better, p=1.91e-06) | 3375.97 ± 0.23 (Δ +0.01, 2/5 seeds better, p=0.869) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "Webster"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
