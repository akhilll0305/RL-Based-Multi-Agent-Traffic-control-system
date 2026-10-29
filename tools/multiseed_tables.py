"""Multi-seed tables (training seeds 42, 1042, 2042, 3042, 4042), all on the 20 test episodes (seeds 100000+).

For every row: mean ± sd over the 5 seed means, how many seeds beat the reference, and a paired Wilcoxon
test on the 20 episodes after averaging each episode over the seeds (5 seeds alone cannot reach p < 0.05),
Holm-corrected over the rows of a table. Writes outputs/tables/multiseed_*.md and .csv.
"""
import pathlib as _pathlib, sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from traffic_rl.paths import bootstrap as _bootstrap
_bootstrap()

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SEEDS = [42, 1042, 2042, 3042, 4042]
MS = 'outputs/selection/multiseed'
T42 = 'outputs/selection/test'
C = 'outputs/results/candidate_turn18_dynamic'
RES = 'outputs/results/main_turn18_dynamic'
OUT = _pathlib.Path('outputs/tables')
LOWER_BETTER = {'mean_time_in_system_all': True, 'mean_waiting_time': True, 'throughput_veh_h': False}
NAMES = {'mean_time_in_system_all': 'Time in system (s)', 'mean_waiting_time': 'Waiting (s)',
         'throughput_veh_h': 'Throughput (veh/h)'}


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k])); adj[k] = run
    return adj


def best_file(sys_dir):
    """The one *_trips.csv a select_checkpoint test run wrote."""
    f = sorted(_pathlib.Path(sys_dir).glob('*_trips.csv'))
    assert len(f) == 1, (sys_dir, f)
    return str(f[0])


def files(system):
    """Per-episode test CSV of every seed for one system."""
    if system == 'single':
        # 6-input Phase 0 (the new seeds are 6-input too); seed 42 = its val-selected ep200
        return ['outputs/results/rl_eval/single_test_old_best.csv'] + [f'{MS}/test/single_s{s}.csv' for s in SEEDS[1:]]
    seed42 = {'grid4': 'grid4_approach', 'cooperative': 'cooperative_approach', 'grid8': 'grid8_approach',
              'supervisor': 'supervisor_approach', 'global_supervisor': 'global_supervisor_approach'}[system]
    return [best_file(f'{T42}/{seed42}')] + [picked(system, s) for s in SEEDS[1:]]


def picked(system, seed):
    """Test trips of the checkpoint that validation picked (the .best file) for this seed."""
    ep = (pathlib_read(f'{MS}/{system}_s{seed}.best')).split()[0]
    path = f"{MS}/test/{system}_s{seed}/{'final' if ep == 'final' else 'episode_' + ep}_trips.csv"
    assert _pathlib.Path(path).exists(), path
    return path


def pathlib_read(path):
    return _pathlib.Path(path).read_text().strip()


def load(path, metrics):
    d = pd.read_csv(path)
    return d.groupby('episode_seed')[metrics].mean()   # one row per test episode


def table(name, ref_label, ref_path, rows, metrics, note=''):
    """rows: [(label, [5 csv paths])]; ref: one csv (a baseline) or a list of 5 (an RL system)."""
    ref_runs = [load(p, metrics) for p in (ref_path if isinstance(ref_path, list) else [ref_path])]
    ref_ep = sum(ref_runs) / len(ref_runs)
    out, pvals = [], {m: [] for m in metrics}
    for label, paths in rows:
        runs = [load(p, metrics) for p in paths]
        assert all(len(r) == 20 for r in runs), (label, [len(r) for r in runs])
        avg_ep = sum(runs) / len(runs)
        rec = {'Row': label, 'seeds': len(runs)}
        for m in metrics:
            seed_means = np.array([r[m].mean() for r in runs])
            ref_seed = np.array([r[m].mean() for r in ref_runs])
            better = (seed_means < ref_seed) if LOWER_BETTER[m] else (seed_means > ref_seed)
            a, b = avg_ep[m].align(ref_ep[m], join='inner')
            pvals[m].append(wilcoxon(a.values, b.values).pvalue if np.any(a.values != b.values) else 1.0)
            rec[m] = f'{seed_means.mean():.2f} ± {seed_means.std(ddof=1):.2f}'
            rec[m + '_delta'] = seed_means.mean() - ref_ep[m].mean()
            rec[m + '_beat'] = f'{int(better.sum())}/{len(runs)}'
        out.append(rec)
    for m in metrics:
        for rec, p in zip(out, holm(pvals[m])):
            rec[m + '_p'] = p
    df = pd.DataFrame(out)
    df.to_csv(OUT / f'{name}.csv', index=False)
    ref_txt = ' / '.join(f'{ref_ep[m].mean():.2f}' for m in metrics)
    head = '| Row | ' + ' | '.join(f'{NAMES[m]}' for m in metrics) + ' |'
    lines = [head, '|' + '---|' * (len(metrics) + 1),
             f'| {ref_label} (reference) | ' + ' | '.join(f'{ref_ep[m].mean():.2f}' for m in metrics) + ' |']
    for rec in out:
        cells = [f"{rec[m]} (Δ {rec[m + '_delta']:+.2f}, {rec[m + '_beat']} seeds better, p={rec[m + '_p']:.3g})"
                 for m in metrics]
        lines.append(f"| {rec['Row']} | " + ' | '.join(cells) + ' |')
    lines += ['', f'mean ± sd over {len(SEEDS)} training seeds ({", ".join(map(str, SEEDS))}) of each seed\'s mean '
              f'over the 20 test episodes. Δ vs "{ref_label}"; "seeds better" = seeds whose mean beats the reference '
              '(the same seed for an RL reference); p = Wilcoxon on the 20 episodes averaged over seeds, '
              'Holm-corrected over the rows.' + (' ' + note if note else '')]
    (OUT / f'{name}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'### {name}\n' + '\n'.join(lines) + '\n')


M = list(LOWER_BETTER)
table('multiseed_phase0', 'Webster', 'outputs/results/baselines/single_webster.csv',
      [('DDQN', files('single'))], M)
# max-pressure is the best baseline on the single intersection (45.32 s vs Webster 45.47 s)
table('multiseed_phase0_vs_mp', 'Max-pressure', 'outputs/results/baselines/single_max_pressure.csv',
      [('DDQN', files('single'))], M)
table('multiseed_grid4', 'Webster', f'{C}/baselines/grid4_webster.csv',
      [('Independent DDQN', files('grid4')), ('Cooperative DDQN', files('cooperative'))], M)
# is cooperation better than independent control on grid4? (paired by training seed)
table('multiseed_grid4_coop_vs_indep', 'Independent DDQN', files('grid4'),
      [('Cooperative DDQN', files('cooperative'))], M)
table('multiseed_grid8', 'Webster', f'{C}/grid8_run/baselines/grid8_webster.csv',
      [('DDQN', files('grid8')), ('Local supervisor', files('supervisor')),
       ('Global supervisor', files('global_supervisor'))], M)
table('multiseed_grid8_vs_ddqn', 'DDQN', files('grid8'),
      [('Local supervisor', files('supervisor')), ('Global supervisor', files('global_supervisor'))], M)


# ---------------- Phase 3 ----------------
ATTACKS = ['random', 'detector_aware', 'ramp', 'replay', 'hide']


def phase3(name, root, clean_of, title, suffix=''):
    sfx = lambda s: '' if s == 42 else f'_s{s}'
    ep = lambda path: pd.read_csv(path).groupby('episode_seed').mean_time_in_system_all.mean()
    summ = lambda path, sc, col: pd.read_csv(path).set_index('scenario').loc[sc, col]
    ms = lambda v: f'{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}'
    clean = [clean_of(f'{RES}/{root}{sfx(s)}') for s in SEEDS]
    base = [summ(c, 'baseline', 'mean_time_in_system_all') for c in clean]
    unrel = [summ(c, 'unreliable', 'mean_time_in_system_all') for c in clean]
    guard = [summ(c, 'guard', 'mean_time_in_system_all') for c in clean]
    eb = sum(ep(c.replace('scenario_comparison.csv', 'baseline_results.csv')) for c in clean) / len(clean)
    eg = sum(ep(c.replace('scenario_comparison.csv', 'guard_results.csv')) for c in clean) / len(clean)
    p_guard = wilcoxon(eb.values, eg.values).pvalue
    lines = [f'**{title}**', '',
             f'No attack: {ms(base)} s; unreliable network only: {ms(unrel)} s; guard (detector on, no attack): '
             f'{ms(guard)} s (guard − no attack {np.mean(np.array(guard) - base):+.2f} s, '
             f'{int((np.array(guard) > base).sum())}/{len(SEEDS)} seeds worse, Wilcoxon p={p_guard:.3g}).', '',
             '| Attack | Attack (no defence) | Attack cost | Seeds hurt | p cost (Holm) | Attack + defence '
             '| Defence gain | Seeds where defence helps | p (Holm) '
             '| Secure (+ unreliable network) | Recall | Precision | FPR |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    rows, pv, pc = [], [], []
    for a in ATTACKS:
        d = [f'{RES}/{root}{sfx(s)}/{a}{suffix}' for s in SEEDS]
        comp = [f'{x}/scenario_comparison.csv' for x in d]
        att = np.array([summ(c, 'attack', 'mean_time_in_system_all') for c in comp])
        dfn = np.array([summ(c, 'defense', 'mean_time_in_system_all') for c in comp])
        ea = sum(ep(f'{x}/attack_results.csv') for x in d) / len(d)
        ed = sum(ep(f'{x}/defense_results.csv') for x in d) / len(d)
        pv.append(wilcoxon(ea.values, ed.values).pvalue)
        a_, b_ = ea.align(eb, join='inner')
        pc.append(wilcoxon(a_.values, b_.values).pvalue)
        rows.append(dict(attack=a, attack_tis=ms(att), cost=float(np.mean(att - np.array(base))),
                         hurt=f'{int((att > np.array(base)).sum())}/{len(SEEDS)}',
                         defense_tis=ms(dfn), gain=float(np.mean(att - dfn)),
                         helps=f'{int((dfn < att).sum())}/{len(SEEDS)}',
                         secure=ms([summ(c, 'secure', 'mean_time_in_system_all') for c in comp]),
                         recall=ms([summ(c, 'defense', 'recall') for c in comp]),
                         precision=ms([summ(c, 'defense', 'precision') for c in comp]),
                         fpr=ms([summ(c, 'defense', 'false_positive_rate') for c in comp])))
    for r, p, q in zip(rows, holm(pv), holm(pc)):
        r['p_holm'], r['p_cost_holm'] = p, q
        lines.append(f"| {r['attack']} | {r['attack_tis']} | {r['cost']:+.2f} | {r['hurt']} | {q:.3g} "
                     f"| {r['defense_tis']} | {r['gain']:+.2f} | {r['helps']} "
                     f"| {p:.3g} | {r['secure']} | {r['recall']} | {r['precision']} | {r['fpr']} |")
    lines += ['', 'Time in system (s), mean ± sd over the 5 training seeds, 20 test episodes each. Attack cost = '
              'attack − no attack (positive = the attack hurts); p cost = Wilcoxon attack vs no attack, Holm over the '
              '5 attacks. Defence gain = attack − defence (positive = the defence helps). p = Wilcoxon attack vs defence on the 20 episodes '
              'averaged over seeds, Holm-corrected over the 5 attacks. Recall / precision / FPR per screened sensor '
              'value.']
    pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)
    (OUT / f'{name}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'### {name}\n' + '\n'.join(lines) + '\n')


phase3('multiseed_phase3_full_sensor', 'security_full', lambda d: f'{d}/clean/scenario_comparison.csv',
       'Phase 3, full-sensor threat model (attacker fakes queue and moving counts; 8-channel LSTM detector, '
       'threshold 8 veh, persistence 1, picked on validation seeds)')
phase3('multiseed_phase3_queue_only', 'security_approach',
       lambda d: f'{d}/random_residual_v2/scenario_comparison.csv',
       'Phase 3, queue-only threat model (attacker fakes queue counts only; 4-channel LSTM detector, '
       'threshold 5 veh, persistence 2, settings from the old model) - superseded, kept for transparency',
       suffix='_residual_v2')
