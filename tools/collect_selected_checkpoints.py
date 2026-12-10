"""Copy the checkpoints reported in the paper (the validation-selected model of every system and training seed,
plus the per-seed LSTM forecasters) into outputs/selected_checkpoints/, with a MANIFEST.csv.

The full checkpoint folder (outputs/checkpoints/, ~1 GB, every saved episode) is not in git; this small set is
enough to reproduce every test result. Selections come from the files written during selection:
    seed 42:    outputs/selection/{grid8,supervisor,global_supervisor}_approach.best, phase0/best.txt ("old" =
                the 6-input run), and the minimum of outputs/selection/{grid4,cooperative}_approach.csv
    seeds 1042..4042: outputs/selection/multiseed/<system>_s<seed>.best
Run from anywhere:  python tools/collect_selected_checkpoints.py
"""
import csv
import hashlib
import os
import pathlib
import shutil

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)
CK = pathlib.Path('outputs/checkpoints')
SEL = pathlib.Path('outputs/selection')
OUT = pathlib.Path('outputs/selected_checkpoints')
SEEDS = [42, 1042, 2042, 3042, 4042]
SYSTEMS = ['single', 'grid4', 'cooperative', 'grid8', 'supervisor', 'global_supervisor']


def tag(ep):
    return 'final' if ep == 'final' else f'episode_{ep}'


def best_file(path):
    ep, val = path.read_text().split()[:2]
    return ep, float(val)


def best_csv(path):
    d = pd.read_csv(path)
    b = d.loc[d.mean_time_in_system_all.idxmin()]
    return str(b.checkpoint), float(b.mean_time_in_system_all)


def selection(system, seed):
    """(episode or 'final', validation mean time in system) of the selected checkpoint."""
    if seed != 42:
        return best_file(SEL / 'multiseed' / f'{system}_s{seed}.best')
    if system == 'single':
        line = next(l for l in (SEL / 'phase0' / 'best.txt').read_text().splitlines() if l.startswith('old '))
        _, ep, val = line.split()[:3]
        return ep, float(val)
    if system in ('grid4', 'cooperative'):
        return best_csv(SEL / f'{system}_approach.csv')
    return best_file(SEL / f'{system}_approach.best')


def sources(system, seed, ep):
    """[(source path, path inside the system folder)] for one selected model."""
    sfx = '' if seed == 42 else f'_s{seed}'
    t = tag(ep)
    if system == 'single':
        d = CK / ('single' if seed == 42 else f'single_s{seed}')
        return [(d / f'ddqn_{t}.pth', f'ddqn_{t}.pth')]
    if system in ('grid4', 'cooperative'):
        d = CK / f'{system}_approach{sfx}'
        return [(d / f'tls_{k}_{t}.pth', f'tls_{k}_{t}.pth') for k in range(1, 5)]
    if system == 'grid8':
        d = CK / f'grid8_approach{sfx}'
        return [(d / f'tls_{k}_{t}.pth', f'tls_{k}_{t}.pth') for k in range(1, 9)]
    d = CK / f'{system}_approach{sfx}'
    return ([(d / 'agents' / f'tls_{k}_{t}.pth', f'agents/tls_{k}_{t}.pth') for k in range(1, 9)] +
            [(d / 'supervisors' / f'supervisor_{g}_{t}.pth', f'supervisors/supervisor_{g}_{t}.pth') for g in 'ab'])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    for seed in SEEDS:
        for system in SYSTEMS:
            ep, val = selection(system, seed)
            files = sources(system, seed, ep)
            missing = [str(s) for s, _ in files if not s.exists()]
            if missing:
                raise FileNotFoundError(missing)
            for src, rel in files:
                dst = OUT / f'seed_{seed}' / system / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                rows.append(dict(seed=seed, system=system, selected=tag(ep), file=dst.as_posix(),
                                 source=src.as_posix(), val_time_in_system_s=round(val, 2), sha256=sha(src)))
        lstm = CK / ('security_full' if seed == 42 else f'security_full_s{seed}') / 'lstm_predictor.pth'
        dst = OUT / f'seed_{seed}' / 'lstm_full_sensor' / 'lstm_predictor.pth'
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(lstm, dst)
        rows.append(dict(seed=seed, system='lstm_full_sensor', selected='best validation epoch', file=dst.as_posix(),
                         source=lstm.as_posix(), val_time_in_system_s='', sha256=sha(lstm)))
    with (OUT / 'MANIFEST.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    size = sum(pathlib.Path(r['file']).stat().st_size for r in rows)
    print(f'{len(rows)} files, {size / 1e6:.1f} MB -> {OUT}')


if __name__ == '__main__':
    main()
