| Row | Time in system (s) | Waiting (s) | Throughput (veh/h) |
|---|---|---|---|
| Independent DDQN (reference) | 152.28 | 13.05 | 5038.66 |
| Cooperative DDQN | 153.58 ± 1.38 (Δ +1.30, 1/5 seeds better, p=0.000322) | 13.90 ± 0.74 (Δ +0.86, 1/5 seeds better, p=8.2e-05) | 5037.65 ± 1.83 (Δ -1.01, 2/5 seeds better, p=0.153) |

mean ± sd over 5 training seeds (42, 1042, 2042, 3042, 4042) of each seed's mean over the 20 test episodes. Δ vs "Independent DDQN"; "seeds better" = seeds whose mean beats the reference (the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, Holm-corrected over the rows.
