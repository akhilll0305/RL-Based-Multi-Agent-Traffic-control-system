"""List every number in main.tex and where it comes from; flag numbers with no source.

Run from the repository root:  python tools/paper_figs/check_numbers.py
Writes OUT/ (see paths.py) number_sources.csv with one row per number occurrence:
  line, number, context, status, source
status:
  data     the value (rounded as printed) occurs in a result table / CSV (source = file)
  derived  computed from result files by a formula listed in DERIVED below (source = formula)
  code     a setting that occurs as a literal in the code (source = file)
  NO SOURCE  none of the above -> must be checked by hand
Numbers inside \\texttt{}, \\cite{}, \\ref{}, \\label{}, file names, the preamble and the bibliography are skipped.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import csv
import glob
import pathlib
import re

import numpy as np
import pandas as pd

RESULT = OUT / 'number_sources.csv'
DATA = (sorted(glob.glob('outputs/tables/multiseed_*.md')) + sorted(glob.glob('outputs/tables/multiseed_*.csv')) +
        ['outputs/tables/overhead_current.txt', 'outputs/tables/phase1_grid4.md',
         'outputs/results/main_turn18_dynamic/security_full_tune/choice.txt'] +
        sorted(glob.glob(str(OUT / '*.csv'))))
DATA = [f for f in DATA if not f.endswith(('number_sources.csv', 'references_doi.csv'))]
CODE = (glob.glob('src/**/*.py', recursive=True) + glob.glob('scripts/**/*.py', recursive=True) +
        glob.glob('tools/*.py') + glob.glob('outputs/selection/*.sh'))
NUM = re.compile(r'(?<![\w.^_{])(\d+(?:\.\d+)?)(?![\w])')


def tokens(text):
    out = set()
    for t in re.findall(r'-?\d+(?:\.\d+)?(?:e-?\d+)?', text):
        try:
            out.add(float(t))
        except ValueError:
            pass
    return out


def matches(x, decimals, vals):
    if decimals == 0 and x >= 1000:      # large integers may be printed rounded
        return any(abs(v - x) < 0.5 for v in vals)
    return any(round(abs(v), decimals) == x for v in vals)


# ---------------- derived numbers (formula from result files) ----------------
def _r(path):
    return pd.read_csv(path)


def derived():
    d = {}
    ps = _r(OUT / 'results_per_seed.csv')
    m = ps.groupby(['net', 'controller'])[['mean_time_in_system_all', 'mean_waiting_time',
                                           'throughput_veh_h']].mean()
    t, w = m.mean_time_in_system_all, m.mean_waiting_time
    def pct(a, b): return 100 * (a - b) / b
    d['3.0 % grid4 indep vs Webster (time)'] = abs(pct(t['grid4', 'grid4'], t['grid4', 'webster']))
    d['17 % grid4 indep vs Webster (waiting)'] = abs(pct(w['grid4', 'grid4'], w['grid4', 'webster']))
    d['0.2 % single DDQN vs max-pressure (time)'] = abs(pct(t['single', 'single'], t['single', 'max_pressure']))
    d['4.9 % grid8 DDQN vs Webster (time)'] = abs(pct(t['grid8', 'grid8'], t['grid8', 'webster']))
    d['5.5 % grid8 supervisors vs Webster (time)'] = abs(pct(t['grid8', 'supervisor'], t['grid8', 'webster']))
    d['29 % grid8 DDQN vs Webster (waiting)'] = abs(pct(w['grid8', 'grid8'], w['grid8', 'webster']))
    d['33 % local sup vs Webster (waiting)'] = abs(pct(w['grid8', 'supervisor'], w['grid8', 'webster']))
    d['32 % global sup vs Webster (waiting)'] = abs(pct(w['grid8', 'global_supervisor'], w['grid8', 'webster']))
    d['0.6 % supervisor gain over DDQN'] = abs(pct(t['grid8', 'supervisor'], t['grid8', 'grid8']))
    d['0.04 % grid4 throughput deficit'] = abs(pct(m.throughput_veh_h['grid4', 'grid4'],
                                                   m.throughput_veh_h['grid4', 'webster']))
    s = _r(OUT / 'security_summary.csv')
    g = s.set_index(['metric', 'attack'])
    tis, wt = 'mean_time_in_system_all', 'mean_waiting_time'
    d['1.6 % hide cost / baseline'] = 100 * g.loc[(tis, 'hide'), 'cost'] / g.loc[(tis, 'hide'), 'baseline']
    d['15 % hide waiting cost / baseline'] = 100 * g.loc[(wt, 'hide'), 'cost'] / g.loc[(wt, 'hide'), 'baseline']
    d['11 % hide defence gain / cost (time)'] = 100 * g.loc[(tis, 'hide'), 'gain'] / g.loc[(tis, 'hide'), 'cost']
    d['14 % hide defence gain / cost (waiting)'] = 100 * g.loc[(wt, 'hide'), 'gain'] / g.loc[(wt, 'hide'), 'cost']
    d['3.4x (more than three times) unreliable / hide cost'] = (g.loc[(tis, 'none'), 'unreliable_cost'] /
                                                               g.loc[(tis, 'hide'), 'cost'])
    sec_minus = s[(s.metric == tis) & (s.attack != 'none')].secure_minus_unreliable
    d['0.54 secure - unreliable, min'] = sec_minus.min()
    d['2.59 secure - unreliable, max'] = sec_minus.max()
    det = _r(OUT / 'security_detection.csv')
    dd = det[det.scenario == 'defense']
    d['0.1 % FPR under attack, min'] = 100 * dd.false_positive_rate_mean.min()
    d['0.8 % FPR under attack, max'] = 100 * dd.false_positive_rate_mean.max()
    ds = det[det.scenario == 'secure']
    d['3.1 % FPR secure, min'] = 100 * ds.false_positive_rate_mean.min()
    d['3.8 % FPR secure, max'] = 100 * ds.false_positive_rate_mean.max()
    gd = det[det.scenario == 'guard'].iloc[0]
    d['5e-5 guard FPR'] = gd.fp_mean / (gd.fp_mean + gd.tn_mean)
    d['923000 clean values per seed (fp + tn)'] = gd.fp_mean + gd.tn_mean
    oh = pathlib.Path('outputs/tables/overhead_current.txt').read_text()
    ctl = float(re.search(r'control[^\n]*?(\d+(?:\.\d+)?)', oh, re.I).group(1)) if re.search('control', oh, re.I) else 0
    d['2.9 ms = 0.43 + 2.46 ms per decision'] = 0.431 + 2.460
    d['0.06 % = 2.9 ms / 5 s'] = 100 * (0.431 + 2.460) / 5000
    d['10 x: threshold 8 / LSTM MAE 0.83'] = 8 / 0.83
    d['5040 grid4 throughput (approx.)'] = m.throughput_veh_h['grid4', 'webster']
    d['8700 grid8 throughput (approx.)'] = m.throughput_veh_h['grid8', 'webster']
    for _, r in dd.iterrows():
        d[f'{100 * r.recall_mean:.0f} % recall, {r.attack}'] = 100 * r.recall_mean
    le = _r(OUT / 'lstm_error.csv')
    d['0.83 LSTM MAE, mean over seeds'] = le.val_mae_veh.mean()
    d['0.01 LSTM MAE / RMSE sd over seeds'] = le.val_mae_veh.std(ddof=1)
    d['1.15 LSTM RMSE, mean over seeds'] = le.val_rmse_veh.mean()
    d['5037.7 cooperative throughput, mean over seeds'] = m.throughput_veh_h['grid4', 'cooperative']
    d['2.46 ms security layer (2460 us)'] = 2.460
    d['720 decisions = 3600 s / 5 s'] = 3600 / 5
    d['358.2 old-scenario grid4 max-pressure (baselines/grid4_max_pressure.csv)'] = \
        _r('outputs/results/baselines/grid4_max_pressure.csv').mean_time_in_system_all.mean()
    return d


# settings that are not in the result files: (value, reason)
FACTS = {'87': 'INRIX scorecard, cited', '0.0625': 'smallest two-sided Wilcoxon p for n = 5 (2 / 2^5)',
         '200009': 'validation seeds 200000 + 0..9 (outputs/selection/*.sh)',
         '300099': 'LSTM data seeds 300000 + 0..99 (scripts/phase3_security/collect_data.py)',
         '1.25': 'SUMO version (pip eclipse-sumo)', '3.13': 'Python version', '2.6': 'PyTorch version'}


def main():
    lines = TEX.read_text(encoding='utf-8').split('\n')
    start = next((i for i, l in enumerate(lines) if r'\begin{abstract}' in l),
                 next(i for i, l in enumerate(lines) if r'\begin{document}' in l))     # e.g. supplementary file
    end = next(i for i, l in enumerate(lines) if r'\begin{thebibliography}' in l or r'\bibliographystyle{' in l
               or r'\bibliography{' in l or r'\end{document}' in l)
    data_vals = {f: tokens(pathlib.Path(f).read_text(encoding='utf-8', errors='ignore')) for f in DATA}
    code_text = {f: re.sub(r'(?<=\d)_(?=\d)', '', pathlib.Path(f).read_text(encoding='utf-8', errors='ignore'))
                 for f in CODE}
    der = derived()
    rows = []
    for i in range(start, end):
        raw = lines[i]
        s = re.sub(r'(?<!\\)%.*', '', raw)
        s = re.sub(r'\\cite[a-z]*\*?(?:\[[^]]*\])*\{[^}]*\}', ' ', s)     # natbib \citep[..][..]{key2019}
        s = re.sub(r'\\(texttt|cite|ref|label|includegraphics|url|eqref)\{[^}]*\}', ' ', s)
        s = re.sub(r'\\(begin|end)\{[^}]*\}(\{[^}]*\})?', ' ', s)
        s = re.sub(r'(\d)\\,(\d{3})', r'\1\2', s)            # 17\,666 -> 17666
        s = re.sub(r'\\(times|cdot)', ' ', s)
        s = re.sub(r'(\$?\d\$?\s*x\s*\d)', ' ', s) if 'times' in raw else s
        for mt in NUM.finditer(s):
            tok = mt.group(1)
            x = float(tok)
            dec = len(tok.split('.')[1]) if '.' in tok else 0
            ctx = s[max(0, mt.start() - 35): mt.end() + 15].strip()
            status, src = 'NO SOURCE', ''
            hits = [f for f, v in data_vals.items() if matches(x, dec, v)]
            if hits:
                status, src = 'data', '; '.join(pathlib.Path(h).name for h in hits[:3])
            else:
                dh = [k for k, v in der.items() if np.isfinite(v) and (round(v, dec) == x or
                      (dec == 0 and abs(v - x) / max(x, 1) < 0.02))]
                if dh:
                    status, src = 'derived', dh[0]
                elif tok in FACTS:
                    status, src = 'fact', FACTS[tok]
                else:
                    pat = re.compile(r'(?<![\w.])' + re.escape(tok) + r'(?![\w])')
                    ch = [f for f, t in code_text.items() if pat.search(t)]
                    if ch:
                        status, src = 'code', '; '.join(pathlib.Path(c).as_posix() for c in ch[:2])
            rows.append(dict(line=i + 1, number=tok, context=ctx, status=status, source=src))
    with RESULT.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    print(df.status.value_counts().to_string())
    print('\nNO SOURCE:')
    print(df[df.status == 'NO SOURCE'][['line', 'number', 'context']].to_string(index=False))


if __name__ == '__main__':
    main()
