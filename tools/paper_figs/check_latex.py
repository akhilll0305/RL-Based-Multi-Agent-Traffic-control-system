"""Static checks of main.tex when no LaTeX compiler is available (run from the repository root):
undefined / duplicate labels, undefined citations, uncited bibitems, missing figure files, unbalanced
environments, braces and inline math, and non-ASCII characters.
    python tools/paper_figs/check_latex.py
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import collections
import pathlib
import re

s = TEX.read_text(encoding='utf-8')
body = re.sub(r'(?<!\\)%.*', '', s)
labels = re.findall(r'\\label\{([^}]+)\}', body)
refs = set(re.findall(r'\\(?:ref|eqref|autoref)\{([^}]+)\}', body))
cites = {k.strip() for g in re.findall(r'\\cite[pt]?\{([^}]+)\}', body) for k in g.split(',')}
bibs = re.findall(r'\\bibitem\{([^}]+)\}', body)
print('undefined refs:', sorted(refs - set(labels)))
print('duplicate labels:', [k for k, v in collections.Counter(labels).items() if v > 1])
print('labels never referenced:', sorted(set(labels) - refs))
print('undefined cites:', sorted(cites - set(bibs)))
print('uncited bibitems:', sorted(set(bibs) - cites))
figs = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', body)
print('figure files missing:', [f for f in figs if not (TEX.parent / 'figs' / f).exists()])
stack, bad = [], []
for kind, e in re.findall(r'\\(begin|end)\{([^}]+)\}', body):
    if kind == 'begin':
        stack.append(e)
    elif not stack or stack.pop() != e:
        bad.append(e)
print('environment mismatches:', bad, '| unclosed:', stack)
nb = re.sub(r'\\[{}]', '', body)
print('brace balance ({ minus }):', nb.count('{') - nb.count('}'))
for para in re.split(r'\n\s*\n', body.replace('\\$', '')):
    if para.count('$') % 2:
        print('odd number of $ in paragraph:', para.strip()[:90])
print('non-ASCII characters:', sorted({c for c in body if ord(c) > 127}))
