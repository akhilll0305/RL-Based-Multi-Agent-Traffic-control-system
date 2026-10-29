"""Baselines of the main grid scenario: plan on the hourly mean, run on time-varying demand
===========================================================================================
Fixed-time 30 s, Webster and max-pressure on the 20 test episodes (SUMO seeds 100000-100019). Webster is planned
on the hourly-mean demand (turn18.rou.xml) and run on the time-varying demand (turn18_dynamic.rou.xml).

These are the runs behind the baseline rows of the paper. The original runs (2026-10-21) were started from
outputs/archive/diagnostics_2026-10-21/scripts/chain_t33dyn.sh (grid4) and dyn_baselines_grid8.py (grid8),
with route files identical to the ones in sumo_files/ (same MD5), and wrote
    outputs/results/candidate_turn18_dynamic/baselines/grid4_<controller>.csv
    outputs/results/candidate_turn18_dynamic/grid8_run/baselines/grid8_<controller>.csv
This copy writes to --out-dir (default a new folder) so it never overwrites those files.

    python tools/run_dynamic_baselines.py --net grid4
    python tools/run_dynamic_baselines.py --net grid8
"""
import pathlib as _pathlib, sys as _sys
_ROOT = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'tools'), str(_ROOT / 'scripts')]
from traffic_rl.paths import bootstrap as _bootstrap
_bootstrap()

import argparse
import os
from multiprocessing import Pool

import pandas as pd

from evaluate_baselines import _job, plans  # noqa: E402

CONTROLLERS = ['fixed_time', 'webster', 'max_pressure']


def run(a):
    net, ctl, k, seed_base = a
    return _job((net, ctl, f'sumo_files/{net}/turn18_dynamic.rou.xml', k,
                 plans(net, ctl, f'sumo_files/{net}/turn18.rou.xml'), seed_base))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--net', choices=['grid4', 'grid8'], required=True)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed-base', type=int, default=100_000)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--out-dir', default='outputs/results/baselines_turn18_dynamic')
    args = p.parse_args()
    with Pool(args.workers) as pool:
        rows = pool.map(run, [(args.net, c, k, args.seed_base) for c in CONTROLLERS for k in range(args.episodes)])
    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    for c, g in df.groupby('controller'):
        g.sort_values('episode').to_csv(f'{args.out_dir}/{args.net}_{c}.csv', index=False)
    print(df.groupby('controller')[['mean_time_in_system_all', 'mean_waiting_time', 'throughput_veh_h']].mean())


if __name__ == '__main__':
    main()
