"""Shared paths of the paper scripts (tables, figures and checks of the journal article).

All scripts read the result files under outputs/ and write into OUT:
    OUT  = $PAPER_FIGS_OUT, default outputs/paper_figs/
    TEX  = $PAPER_TEX, default paper/journal/main.tex (the article source; used by the check scripts only)
The working directory is set to the repository root, so the scripts can be started from anywhere, e.g.
    python tools/paper_figs/fig_traffic.py
    PAPER_FIGS_OUT=paper/journal/figs python tools/paper_figs/fig_traffic.py     # figures next to main.tex
"""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = pathlib.Path(os.environ.get('PAPER_FIGS_OUT', 'outputs/paper_figs'))
OUT.mkdir(parents=True, exist_ok=True)
TEX = pathlib.Path(os.environ.get('PAPER_TEX', 'paper/journal/main.tex'))
