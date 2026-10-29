"""Figures of Section 6 from the per-episode CSVs (via results_data.py). Run from the repository root:
    python tools/paper_figs/fig_traffic.py
Writes fig_tis.pdf, fig_delta.pdf, fig_supervisor.pdf (and .png previews) into OUT (see paths.py).
Classical controllers: one grey diamond (no training seed). Learned controllers: the 5 seed scores as dots,
the mean as a bar tick, and mean ± sd as a line.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import sys
import pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from results_data import table, METRICS  # noqa: E402

BLUE, ORANGE, GREY, INK, MUTED = '#2a78d6', '#eb6834', '#8a8984', '#0b0b0b', '#52514e'
NETS = {'single': 'Isolated intersection', 'grid4': r'$2\times2$ grid', 'grid8': r'$4\times2$ grid'}
REF = {'single': 'max_pressure', 'grid4': 'webster', 'grid8': 'webster'}       # best baseline per network
MLABEL = {'mean_time_in_system_all': 'Time in system (s)', 'mean_waiting_time': 'Waiting time (s)',
          'throughput_veh_h': 'Throughput (veh/h)'}
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
rng = np.random.default_rng(0)


def seed_marks(ax, y, vals, color, marker='o'):
    """5 seed dots (small vertical jitter), mean tick, mean ± sd line."""
    m, sd = np.mean(vals), np.std(vals, ddof=1)
    ax.hlines(y, m - sd, m + sd, color=color, lw=1.6, zorder=2)
    ax.scatter(vals, y + rng.uniform(-0.18, 0.18, len(vals)), s=14, color=color, marker=marker,
               edgecolor='white', linewidth=0.5, zorder=3)
    ax.vlines(m, y - 0.32, y + 0.32, color=INK, lw=1.0, zorder=4)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def fig_tis(d):
    """Absolute time in system, every controller, one panel per network (own x-scale)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2), gridspec_kw={'wspace': 0.75})
    for ax, (net, title) in zip(axes, NETS.items()):
        g = d[d.net == net]
        labels = list(dict.fromkeys(g.label))
        for y, lab in enumerate(labels):
            r = g[g.label == lab]
            if r.learned.iloc[0]:
                seed_marks(ax, y, r.mean_time_in_system_all.values, BLUE)
            else:
                ax.scatter(r.mean_time_in_system_all, [y], marker='D', s=22, color=GREY, zorder=3)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel('Time in system (s)')
        ax.grid(axis='x', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
    save(fig, 'fig_tis')


def fig_delta(d):
    """Difference of each learned system to the best baseline of its network, for three metrics."""
    rows = [(net, c) for net in NETS for c in dict.fromkeys(d[(d.net == net) & d.learned].controller)]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True, gridspec_kw={'wspace': 0.12})
    for ax, m in zip(axes, METRICS):
        for y, (net, c) in enumerate(rows):
            ref = d[(d.net == net) & (d.controller == REF[net])][m].iloc[0]
            seed_marks(ax, y, d[(d.net == net) & (d.controller == c)][m].values - ref, BLUE)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(f'Δ {MLABEL[m].lower()}\n' +
                      ('(higher is better)' if m == 'throughput_veh_h' else '(lower is better)'))
        ax.grid(axis='x', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
    lab = {'single': 'Iso.', 'grid4': '2×2', 'grid8': '4×2'}
    names = d.drop_duplicates('controller').set_index('controller').label
    axes[0].set_yticks(range(len(rows)), [f'{lab[n]}: {names[c]}' for n, c in rows])
    axes[0].invert_yaxis()
    save(fig, 'fig_delta')


def fig_supervisor(d):
    """4x2 grid: supervisor system minus plain DDQN of the same training seed, for three metrics."""
    g = d[(d.net == 'grid8') & d.learned]
    piv = {m: g.pivot(index='seed', columns='controller', values=m) for m in METRICS}
    rows = [('supervisor', 'Local supervisor', BLUE, 'o'), ('global_supervisor', 'Global supervisor', ORANGE, 's')]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.5), sharey=True, gridspec_kw={'wspace': 0.12})
    for ax, m in zip(axes, METRICS):
        for y, (c, _, col, mk) in enumerate(rows):
            seed_marks(ax, y, (piv[m][c] - piv[m]['grid8']).values, col, mk)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(f'Δ {MLABEL[m].lower()} vs DDQN\n' +
                      ('(higher is better)' if m == 'throughput_veh_h' else '(lower is better)'))
        ax.grid(axis='x', color='#e6e5e0', lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(rows)), [r[1] for r in rows])
    axes[0].set_ylim(1.6, -0.6)
    save(fig, 'fig_supervisor')


if __name__ == '__main__':
    d = table()
    d.to_csv(OUT / 'results_per_seed.csv', index=False)
    fig_tis(d)
    fig_delta(d)
    fig_supervisor(d)
    print('written:', ', '.join(f'{n}.pdf' for n in ('fig_tis', 'fig_delta', 'fig_supervisor')))
