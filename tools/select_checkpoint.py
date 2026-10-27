"""
Checkpoint selection on validation seeds
========================================
Training is noisy (20-episode blocks jump by 20-40 s), and every result so far used
whatever weights the last episode left. This evaluates each saved checkpoint of a run
greedily on the validation seeds (200000+, never the test seeds) and writes one row of
trip metrics per checkpoint, so the checkpoint for the final test table can be chosen
without touching the test seeds.

Example:
  python tools/select_checkpoint.py --system global_supervisor --episodes 20 40 ... final \
      --route-file sumo_files/grid8/turn18_dynamic.rou.xml --out outputs/selection/global.csv
"""

# --- repo bootstrap: make `traffic_rl` importable and anchor the CWD at the repo root ---
import pathlib as _pathlib, sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))
from traffic_rl.paths import bootstrap as _bootstrap
_bootstrap()
# --------------------------------------------------------------------------

import argparse
import importlib.util
import os
import tempfile

import numpy as np
import pandas as pd
import torch

from traffic_rl.core.agent import DDQNAgent

SCRIPTS = {
    'grid4': 'scripts/phase1_grid4/run.py',
    'cooperative': 'scripts/phase1_grid4/run.py',
    'grid8': 'scripts/phase2_hierarchy/baseline.py',
    'supervisor': 'scripts/phase2_hierarchy/local_supervisor.py',
    'global_supervisor': 'scripts/phase2_hierarchy/global_supervisor.py',
}
METRICS = ['mean_time_in_system_all', 'mean_travel_time', 'mean_waiting_time',
           'throughput_veh_h', 'mean_queue', 'pending_insertion']


def load_script(path):
    spec = importlib.util.spec_from_file_location(_pathlib.Path(path).stem + '_mod', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def redirect_log(env, path):
    """The scripts' evaluate() writes to fixed result folders; send the trip log to `path`."""
    save = env.save_episode_log
    env.save_episode_log = lambda _ignored: save(path)
    env.print_trip_summary = lambda _ignored: None


def tag(ep):
    return 'final' if ep == 'final' else f'episode_{ep}'


def evaluate_checkpoint(system, ep, args, mod, log_path):
    if system in ('grid4', 'cooperative'):
        from traffic_rl.envs.grid4 import MultiAgentSumoEnvironment
        env = MultiAgentSumoEnvironment(num_seconds=args.num_seconds, delta_time=5,
                                        cooperative=(system == 'cooperative'), seed=args.eval_seed,
                                        route_file=args.route_file, approach=args.approach)
        ckpt_dir = args.ckpt_dir or f'outputs/checkpoints/{system}'
        agents = {}
        for tls in env.tls_ids:
            agents[tls] = DDQNAgent(state_dim=env.get_state_dim(), action_dim=2, hidden_dim=128)
            agents[tls].load(f'{ckpt_dir}/{tls}_{tag(ep)}.pth')
        redirect_log(env, log_path)
        mod.evaluate_multiagent(env, agents, num_episodes=args.eval_episodes)
        return

    if system == 'grid8':
        from traffic_rl.envs.grid8 import EightIntersectionEnv
        env = EightIntersectionEnv(num_seconds=args.num_seconds, delta_time=5, seed=args.eval_seed,
                                   route_file=args.route_file, approach=args.approach)
        ckpt_dir = args.ckpt_dir or 'outputs/checkpoints/grid8'
        agents = {}
        for tls in env.tls_ids:
            agents[tls] = DDQNAgent(state_dim=env.get_state_dim(), action_dim=2, hidden_dim=128)
            agents[tls].load(f'{ckpt_dir}/{tls}_{tag(ep)}.pth')
        redirect_log(env, log_path)
        mod.evaluate(env, agents, num_episodes=args.eval_episodes)
        return

    from traffic_rl.envs.grid8_supervisor import SupervisorSumoEnvironment
    from traffic_rl.supervisor.agent import SupervisorAgent
    env = SupervisorSumoEnvironment(num_seconds=args.num_seconds, delta_time=5, seed=args.eval_seed,
                                    route_file=args.route_file, approach=args.approach)
    root = args.ckpt_dir or f'outputs/checkpoints/{system}'
    agents = {}
    for tls in env.tls_ids:
        agents[tls] = DDQNAgent(state_dim=env.get_state_dim(), action_dim=2, hidden_dim=128)
        agents[tls].load(f'{root}/agents/{tls}_{tag(ep)}.pth')
    extra = {'global_summary_dim': 4} if system == 'global_supervisor' else {}
    sups = []
    for name, group in (('a', env.group_a), ('b', env.group_b)):
        s = SupervisorAgent(group_tls_ids=group, state_dim_per_agent=env.get_local_state_dim(),
                            hidden_dim=64, **extra)
        s.load(f'{root}/supervisors/supervisor_{name}_{tag(ep)}.pth')
        sups.append(s)
    redirect_log(env, log_path)
    mod.RESULTS_DIR = os.path.dirname(log_path)      # its eval_results.csv goes next to the log
    mod.evaluate(env, agents, sups[0], sups[1], num_episodes=args.eval_episodes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', required=True, choices=list(SCRIPTS))
    p.add_argument('--episodes', nargs='+', required=True, help="checkpoint episodes, or 'final'")
    p.add_argument('--ckpt-dir', default=None, help='default: the standard checkpoint folder')
    p.add_argument('--route-file', required=True)
    p.add_argument('--approach', action='store_true', help='model trained with --approach')
    p.add_argument('--eval-seed', type=int, default=200_000, help='validation seeds (default 200000)')
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--num-seconds', type=int, default=3600)
    p.add_argument('--out', required=True, help='summary CSV, one row per checkpoint')
    args = p.parse_args()

    if args.eval_seed == 100_000:
        print('WARNING: 100000 are the test seeds; use them only for the final table.')
    torch.manual_seed(0)
    mod = load_script(SCRIPTS[args.system])
    out_dir = os.path.splitext(args.out)[0]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for ep in args.episodes:
        log_path = os.path.join(out_dir, f'{tag(ep)}_trips.csv')
        if not os.path.exists(log_path):
            evaluate_checkpoint(args.system, ep, args, mod, log_path)
        d = pd.read_csv(log_path)
        row = {'checkpoint': ep, 'n': len(d)}
        for m in METRICS:
            row[m] = d[m].mean()
        rows.append(row)
        print(f"[{args.system}] {tag(ep)}: time in system {row['mean_time_in_system_all']:.2f} s", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    best = min(rows, key=lambda r: r['mean_time_in_system_all'])
    print(f"BEST {args.system}: {tag(best['checkpoint'])} ({best['mean_time_in_system_all']:.2f} s)")


if __name__ == '__main__':
    main()
