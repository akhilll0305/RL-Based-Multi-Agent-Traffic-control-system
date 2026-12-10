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
CITE = r'\\cite[a-z]*\*?(?:\[[^]]*\])*\{([^}]+)\}'          # \cite, natbib \citep[e.g.][]{..}, \citet, ...
cites = {k.strip() for g in re.findall(CITE, body) for k in g.split(',')}
bibs = re.findall(r'\\bibitem(?:\[[^]]*\])?\{([^}]+)\}', body)
for name in re.findall(r'\\bibliography\{([^}]+)\}', body):     # BibTeX version: keys of the .bib file
    bibfile = TEX.parent / (name if name.endswith('.bib') else name + '.bib')
    print('bib file:', bibfile, 'found' if bibfile.exists() else 'MISSING')
    if bibfile.exists():
        bibs += re.findall(r'@\w+\{([^,\s]+),', bibfile.read_text(encoding='utf-8'))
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
for para in re.split(r'\n\s*\n', re.sub(r'(?<!\\)\\\$', '', body)):
    if para.count('$') % 2:
        print('odd number of $ in paragraph:', para.strip()[:90])
print('non-ASCII characters:', sorted({c for c in body if ord(c) > 127}))

# ---- line-level checks (comments removed; math, verbatim-like and command arguments masked) ----
lines = s.split('\n')
bib_start = next(i for i, l in enumerate(lines) if r'\begin{thebibliography}' in l or r'\bibliography{' in l)
problems = []
math_open = False          # display math spans lines
tab_open = False           # inside a tabular, & separates cells
for n, raw in enumerate(lines, 1):
    line = re.sub(r'(?<!\\)%.*', '', raw)
    if r'\begin{tabular}' in line:
        tab_open = True
    if r'\end{tabular}' in line:
        tab_open = False
    if re.search(r'\\begin\{(equation|align|algorithmic)\*?\}', line):
        math_open = True
    if re.search(r'\\end\{(equation|align|algorithmic)\*?\}', line):
        math_open = False
        continue
    if math_open or n > bib_start + 1 and r'\url' in line:
        continue
    t = re.sub(r'(?<!\\)\\\$', '', line)
    if t.count('$') % 2 and not re.search(r'\\(begin|end)\{tabular', t):
        problems.append((n, 'odd number of $ on the line (inline math split over lines?)', raw.strip()[:90]))
    text = re.sub(r'\$[^$]*\$', ' ', t)                                   # drop inline math
    text = re.sub(CITE, ' ', text)
    text = re.sub(r'\\(label|ref|eqref|cite|includegraphics|url|graphicspath|begin|end|bibitem|input)(\[[^]]*\])?'
                  r'\{[^}]*\}', ' ', text)
    for ch, msg in (('#', 'unescaped #'), ('_', 'unescaped _ outside math'), ('^', '^ outside math')):
        if re.search(r'(?<!\\)' + re.escape(ch), text):
            problems.append((n, msg, raw.strip()[:90]))
    if re.search(r'(?<!\\)&', text) and not tab_open:
        problems.append((n, 'unescaped & outside a table', raw.strip()[:90]))
print('line problems:')
for p_ in problems:
    print('  ', p_)

# ---- table column counts ----
def braced(text, i):
    """Content of the {...} group starting at text[i] == '{', and the index after it."""
    depth, j = 0, i
    while True:
        depth += {'{': 1, '}': -1}.get(text[j], 0)
        j += 1
        if depth == 0:
            return text[i + 1:j - 1], j


for m in re.finditer(r'\\begin\{tabular\}', body):
    spec, k0 = braced(body, m.end())
    content = body[k0:body.index(r'\end{tabular}', k0)]
    spec = re.sub(r'@\{\}', '', spec)
    spec = re.sub(r'[pmb]\{[^}]*\}', 'c', spec)
    ncol = len(re.findall(r'[lcrX]', spec))
    start_line = body[:m.start()].count('\n') + 1
    for k, row in enumerate(re.split(r'\\\\', content)):
        row_t = re.sub(r'\\(toprule|midrule|bottomrule|hline|cmidrule(\([^)]*\))?\{[^}]*\})', '', row).strip()
        if not row_t:
            continue
        cells = len(re.findall(r'(?<!\\)&', row_t)) + 1
        for mc in re.finditer(r'\\multicolumn\{(\d+)\}', row_t):
            cells += int(mc.group(1)) - 1
        if cells != ncol:
            print(f'   table at line {start_line}: row {k + 1} has {cells} cells, spec has {ncol}: {row_t[:70]!r}')
print('table check done')

# ---- floats: every figure/table has a caption and a label after it ----
for m in re.finditer(r'\\begin\{(figure|table)\}(.*?)\\end\{\1\}', body, re.S):
    blk = m.group(2).replace(r'\tbl{', r'\caption{')     # T&F interact: tables are captioned with \tbl{..}{..}
    if r'\caption' not in blk or r'\label' not in blk:
        print('   float without caption or label at line', body[:m.start()].count('\n') + 1)
    elif blk.index(r'\label') < blk.index(r'\caption'):
        print('   label before caption (wrong number) at line', body[:m.start()].count('\n') + 1)
print('float check done')

# ---- files pulled in with \input (e.g. the TikZ architecture figure) ----
for name in re.findall(r'\\input\{([^}]+)\}', body):
    f = TEX.parent / name
    if not f.exists():
        print('   input file missing:', f)
        continue
    t = f.read_text(encoding='utf-8')
    tb = re.sub(r'(?<!\\)%.*', '', t)
    nb = re.sub(r'\\[{}]', '', tb)
    stack, bad = [], []
    for kind, e in re.findall(r'\\(begin|end)\{([^}]+)\}', tb):
        if kind == 'begin':
            stack.append(e)
        elif not stack or stack.pop() != e:
            bad.append(e)
    # an escaped dollar is \$ but not \\$ (a line break followed by math)
    odd = [n for n, l in enumerate(tb.split('\n'), 1) if re.sub(r'(?<!\\)\\\$', '', l).count('$') % 2]
    print(f'{name}: braces {nb.count("{") - nb.count("}")}, brackets {tb.count("[") - tb.count("]")}, '
          f'parentheses {tb.count("(") - tb.count(")")}, environments {bad or "ok"} unclosed {stack or "none"}, '
          f'lines with odd $: {odd or "none"}, non-ASCII: {sorted({c for c in t if ord(c) > 127}) or "none"}')
