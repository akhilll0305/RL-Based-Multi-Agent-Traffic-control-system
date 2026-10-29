"""Per-seed scores of every controller on the 20 test episodes, from the per-episode CSVs.

Resolves the same files as tools/multiseed_tables.py (seed 42 = the committed selected run, other seeds = the
checkpoint named in outputs/selection/multiseed/<system>_s<seed>.best). Baselines have no training seed: one
score each. Run from the repository root. `python tools/paper_figs/results_data.py` writes results_per_seed.csv.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import pathlib
import numpy as np
import pandas as pd

SEEDS = [42, 1042, 2042, 3042, 4042]
MS, T42 = 'outputs/selection/multiseed', 'outputs/selection/test'
C = 'outputs/results/candidate_turn18_dynamic'
METRICS = ['mean_time_in_system_all', 'mean_waiting_time', 'throughput_veh_h']

BASELINES = {
    'single': {c: f'outputs/results/baselines/single_{c}.csv' for c in ('fixed_time', 'webster', 'max_pressure')},
    'grid4': {c: f'{C}/baselines/grid4_{c}.csv' for c in ('fixed_time', 'webster', 'max_pressure')},
    'grid8': {c: f'{C}/grid8_run/baselines/grid8_{c}.csv' for c in ('fixed_time', 'webster', 'max_pressure')},
}
RL = {'single': ['single'], 'grid4': ['grid4', 'cooperative'],
      'grid8': ['grid8', 'supervisor', 'global_supervisor']}
LABEL = {'fixed_time': 'Fixed-time', 'webster': 'Webster', 'max_pressure': 'Max-pressure', 'single': 'DDQN',
         'grid4': 'Independent DDQN', 'cooperative': 'Cooperative DDQN', 'grid8': 'DDQN',
         'supervisor': 'Local supervisor', 'global_supervisor': 'Global supervisor'}
SEED42 = {'grid4': 'grid4_approach', 'cooperative': 'cooperative_approach', 'grid8': 'grid8_approach',
          'supervisor': 'supervisor_approach', 'global_supervisor': 'global_supervisor_approach'}


def _one(glob_dir):
    f = sorted(pathlib.Path(glob_dir).glob('*_trips.csv'))
    assert len(f) == 1, (glob_dir, f)
    return str(f[0])


def rl_files(system):
    if system == 'single':
        return ['outputs/results/rl_eval/single_test_old_best.csv'] + [f'{MS}/test/single_s{s}.csv' for s in SEEDS[1:]]
    out = [_one(f'{T42}/{SEED42[system]}')]
    for s in SEEDS[1:]:
        ep = pathlib.Path(f'{MS}/{system}_s{s}.best').read_text().split()[0]
        out.append(f"{MS}/test/{system}_s{s}/{'final' if ep == 'final' else 'episode_' + ep}_trips.csv")
    return out


def score(path):
    d = pd.read_csv(path).groupby('episode_seed')[METRICS].mean()
    assert len(d) == 20 and d.index.min() == 100000, path
    return d.mean()


def table():
    rows = []
    for net in BASELINES:
        for c, p in BASELINES[net].items():
            rows.append({'net': net, 'controller': c, 'label': LABEL[c], 'learned': False, 'seed': np.nan, **score(p)})
        for sysname in RL[net]:
            for s, p in zip(SEEDS, rl_files(sysname)):
                rows.append({'net': net, 'controller': sysname, 'label': LABEL[sysname], 'learned': True, 'seed': s,
                             **score(p)})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    d = table()
    d.to_csv(OUT / 'results_per_seed.csv', index=False)
    print(d.groupby(['net', 'label'], sort=False)[METRICS].agg(['mean', 'std']).round(2).to_string())
