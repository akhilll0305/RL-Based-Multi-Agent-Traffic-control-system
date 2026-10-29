"""Section 7 numbers: full-sensor Phase 3 on the 4x2 local-supervisor system, five training seeds, 20 test episodes.

Same files and the same test as tools/multiseed_tables.py (phase3), extended from time in system to waiting time
and throughput. For every metric and every attack:
  cost = attack - no attack, gain = attack - defence (sign: positive = worse for time/waiting, i.e. the attack
  hurts / the defence helps; for throughput the signs are flipped so that "positive = hurts / helps" holds too),
  seed counts, and a Wilcoxon test on the 20 episodes averaged over seeds, Holm-corrected over the 5 attacks.
Run from the repository root:  python tools/paper_figs/security_data.py
Writes security_summary.csv (one row per attack x metric), security_per_seed.csv and security_detection.csv.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = 'outputs/results/main_turn18_dynamic'
SEEDS = [42, 1042, 2042, 3042, 4042]
ATTACKS = ['random', 'detector_aware', 'ramp', 'replay', 'hide']
METRICS = {'mean_time_in_system_all': 1, 'mean_waiting_time': 1, 'throughput_veh_h': -1}   # +1: lower is better
DET = ['recall', 'precision', 'f1', 'mcc', 'roc_auc', 'false_positive_rate']


def root(s):
    return f'{RES}/security_full' + ('' if s == 42 else f'_s{s}')


def episodes(path, m):
    return pd.read_csv(path).groupby('episode_seed')[m].mean()


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        out[i] = run
    return out


def files(s, scen, attack=None):
    d = f'{root(s)}/clean' if attack is None else f'{root(s)}/{attack}'
    return f'{d}/{scen}_results.csv'


def main():
    seed_rows, rows, det = [], [], []
    for m, sign in METRICS.items():
        per = lambda scen, a=None: np.array([episodes(files(s, scen, a), m).mean() for s in SEEDS])
        avg = lambda scen, a=None: sum(episodes(files(s, scen, a), m) for s in SEEDS) / len(SEEDS)
        base, guard, unrel = per('baseline'), per('guard'), per('unreliable')
        eb = avg('baseline')
        for s, b, g, u in zip(SEEDS, base, guard, unrel):
            seed_rows += [dict(metric=m, seed=s, attack='none', scenario=k, value=v)
                          for k, v in (('baseline', b), ('guard', g), ('unreliable', u))]
        res = []
        for a in ATTACKS:
            att, dfn, sec = per('attack', a), per('defense', a), per('secure', a)
            ea, ed = avg('attack', a), avg('defense', a)
            for s, x, y, z in zip(SEEDS, att, dfn, sec):
                seed_rows += [dict(metric=m, seed=s, attack=a, scenario=k, value=v)
                              for k, v in (('attack', x), ('defense', y), ('secure', z))]
            res.append(dict(metric=m, attack=a, baseline=base.mean(), attack_mean=att.mean(), attack_sd=att.std(ddof=1),
                            defense_mean=dfn.mean(), defense_sd=dfn.std(ddof=1), secure_mean=sec.mean(),
                            secure_sd=sec.std(ddof=1),
                            cost=sign * (att - base).mean(), seeds_hurt=int((sign * (att - base) > 0).sum()),
                            p_cost=wilcoxon(ea.values, eb.values).pvalue,
                            gain=sign * (att - dfn).mean(), seeds_helped=int((sign * (att - dfn) > 0).sum()),
                            p_gain=wilcoxon(ea.values, ed.values).pvalue,
                            secure_minus_unreliable=sign * (sec - unrel).mean()))
        for r, pc, pg in zip(res, holm([r['p_cost'] for r in res]), holm([r['p_gain'] for r in res])):
            r['p_cost_holm'], r['p_gain_holm'] = pc, pg
        rows += res
        rows.append(dict(metric=m, attack='none', baseline=base.mean(), baseline_sd=base.std(ddof=1),
                         guard_mean=guard.mean(), guard_sd=guard.std(ddof=1),
                         guard_cost=sign * (guard - base).mean(),
                         p_guard=wilcoxon(avg('guard').values, eb.values).pvalue,
                         unreliable_mean=unrel.mean(), unreliable_sd=unrel.std(ddof=1),
                         unreliable_cost=sign * (unrel - base).mean(), seeds_hurt=int((sign * (unrel - base) > 0).sum()),
                         p_unreliable=wilcoxon(avg('unreliable').values, eb.values).pvalue))
    for a in ATTACKS:
        for scen in ('defense', 'secure'):
            v = pd.DataFrame([pd.read_csv(f'{root(s)}/{a}/scenario_comparison.csv').set_index('scenario').loc[scen, DET]
                              for s in SEEDS])
            det.append(dict(attack=a, scenario=scen, **{f'{k}_mean': v[k].mean() for k in DET},
                            **{f'{k}_sd': v[k].std(ddof=1) for k in DET}))
    v = pd.DataFrame([pd.read_csv(f'{root(s)}/clean/scenario_comparison.csv').set_index('scenario').loc['guard']
                      for s in SEEDS])
    det.append(dict(attack='none', scenario='guard', false_positive_rate_mean=v.false_positive_rate.mean(),
                    false_positive_rate_sd=v.false_positive_rate.std(ddof=1), fp_mean=v.fp.mean(), tn_mean=v.tn.mean()))
    pd.DataFrame(rows).to_csv(f'{OUT}/security_summary.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(f'{OUT}/security_per_seed.csv', index=False)
    pd.DataFrame(det).to_csv(f'{OUT}/security_detection.csv', index=False)
    s = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    for m in METRICS:
        print(f'## {m}')
        print(s[s.metric == m].drop(columns='metric').dropna(axis=1, how='all').round(4).to_string(index=False))
    print(pd.DataFrame(det).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
