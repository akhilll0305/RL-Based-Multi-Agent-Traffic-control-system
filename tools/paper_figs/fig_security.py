"""Figure of Section 7 from security_per_seed.csv (written by security_data.py). Run from the repository root:
    python tools/paper_figs/security_data.py && python tools/paper_figs/fig_security.py
For each attack and metric: attack minus no attack (orange) and attack with defence minus no attack (blue), per
training seed (paired by seed), mean tick and mean ± sd line. The unreliable network (+9.7 s) is left out of the
plot because it would compress the scale; it is in the text and in security_summary.csv.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import sys
import pathlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from fig_traffic import seed_marks, save, MLABEL, BLUE, ORANGE, MUTED, OUT  # noqa: E402

ATTACKS = {'random': 'Random', 'detector_aware': 'Detector-aware', 'ramp': 'Ramp', 'replay': 'Replay',
           'hide': 'Hide-the-queue'}


def main():
    d = pd.read_csv(OUT / 'security_per_seed.csv')
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 3.0), sharey=True, gridspec_kw={'wspace': 0.15})
    for ax, m in zip(axes, MLABEL):
        g = d[d.metric == m]
        base = g[g.scenario == 'baseline'].set_index('seed').value
        for i, a in enumerate(ATTACKS):
            for scen, col, mk, off in (('attack', ORANGE, 'o', -0.4), ('defense', BLUE, 's', 0.4)):
                v = g[(g.attack == a) & (g.scenario == scen)].set_index('seed').value
                seed_marks(ax, 2 * i + off, (v - base.loc[v.index]).values, col, mk)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(f'Δ {MLABEL[m].lower()}\n' +
                      ('(higher is better)' if m == 'throughput_veh_h' else '(lower is better)'))
        ax.grid(axis='x', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(0, 2 * len(ATTACKS), 2), list(ATTACKS.values()))
    axes[0].set_ylim(2 * len(ATTACKS) - 0.6, -1.0)
    fig.legend(handles=[Line2D([], [], color=ORANGE, marker='o', lw=1.6, label='Attack, no defence'),
                        Line2D([], [], color=BLUE, marker='s', lw=1.6, label='Attack + defence')],
               loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    save(fig, 'fig_security')
    print('written: fig_security.pdf')


if __name__ == '__main__':
    main()
