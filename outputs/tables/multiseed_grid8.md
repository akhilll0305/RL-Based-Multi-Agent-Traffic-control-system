| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| Webster (reference) | 193.98 | 21.05 | 8702.23 |
| DDQN | 184.43 ± 0.45 (Δ -9.56, 5/5 seeds better, p=5.72e-06) | 14.86 ± 0.22 (Δ -6.19, 5/5 seeds better, p=5.72e-06) | 8701.11 ± 0.58 (Δ -1.13, 0/5 seeds better, p=0.568) |
| Local supervisor | 183.26 ± 0.31 (Δ -10.73, 5/5 seeds better, p=5.72e-06) | 14.17 ± 0.06 (Δ -6.88, 5/5 seeds better, p=5.72e-06) | 8701.14 ± 1.37 (Δ -1.10, 1/5 seeds better, p=0.568) |
| Global supervisor | 183.38 ± 0.33 (Δ -10.61, 5/5 seeds better, p=5.72e-06) | 14.29 ± 0.18 (Δ -6.76, 5/5 seeds better, p=5.72e-06) | 8701.98 ± 2.38 (Δ -0.25, 1/5 seeds better, p=0.568) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "Webster"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
