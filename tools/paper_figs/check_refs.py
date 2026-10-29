"""Look up a DOI for every \\bibitem of main.tex on Crossref and write references_doi.csv.
For each entry: the DOI already in the text (checked to resolve on Crossref), else the best Crossref match for
the title, with its title, year and a title-similarity score. similarity < 0.9 -> "not found" (check by hand).
    python tools/paper_figs/check_refs.py      (from the repository root; needs internet)
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
from paths import OUT, TEX  # noqa: E402,F401
import csv
import difflib
import pathlib
import re
import time

import requests

RESULT = OUT / 'references_doi.csv'
API = 'https://api.crossref.org/works'
HDR = {'User-Agent': 'reference-check/1.0 (paper DOI check)'}


def clean(t):
    t = re.sub(r'\\url\{[^}]*\}', '', t)
    t = re.sub(r'\\[a-zA-Z]+\s*', ' ', t).replace('~', ' ').replace('{', '').replace('}', '')
    t = t.replace("\\'", '').replace('\\`', '').replace('\\&', '&').replace('--', '-')
    return re.sub(r'\s+', ' ', t).strip()


def title_of(entry):
    # "Authors, Title, Venue ..." : the title is the part after the author list (authors end at the first
    # comma followed by a word that is not an initial / et al.)
    parts = [p.strip() for p in entry.split(',')]
    i = 0
    while i < len(parts) and (re.match(r'^([A-Z][a-z]?\.?[ -]?)+\s*(van |de |von )?\S*$', parts[i])
                              and len(parts[i].split()) <= 4 or parts[i].startswith('et al')):
        i += 1
    return parts[i] if i < len(parts) else entry


def sim(a, b):
    n = lambda x: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', '', re.sub(r'<[^>]+>', '', x).lower())).strip()
    return difflib.SequenceMatcher(None, n(a), n(b)).ratio()


def full_title(m):
    t = (m.get('title') or [''])[0]
    sub = (m.get('subtitle') or [''])[0]
    return f'{t}: {sub}' if sub else t


def year_of(m):
    # print year when there is one (journals often issue online in the year before the printed volume)
    for k in ('published-print', 'issued'):
        y = (m.get(k, {}).get('date-parts') or [['']])[0][0]
        if y:
            return y
    return ''


def main():
    body = TEX.read_text(encoding='utf-8')
    bib = body[body.index(r'\begin{thebibliography}'):body.index(r'\end{thebibliography}')]
    items = re.findall(r'\\bibitem\{([^}]+)\}(?:\s*%[^\n]*)?\n(.*?)(?=\n\s*\n|\Z)', bib, re.S)
    rows = []
    for key, raw in items:
        text = clean(raw)
        given = re.search(r'doi:\s*(10\.\S+?)\.?(\s|$)', raw)
        title = title_of(text)
        no_doi = re.sub(r'doi:\s*\S+', '', text)
        years = re.findall(r'(?<![-\d])(19[5-9]\d|20[0-2]\d)(?![-\d])', no_doi)   # not page ranges, not DOIs
        paper_year = int(years[-1]) if years else None
        row = dict(key=key, title_in_paper=title, year_in_paper=paper_year, doi='', status='', crossref_title='',
                   year='', similarity='')

        def check_year(status):   # a match from another year is probably another version or another paper
            return status if not paper_year or row['year'] == paper_year else status + ' BUT year differs - check'
        try:
            if given and given.group(1).startswith('10.48550/'):   # arXiv DOIs are DataCite, not Crossref
                r = requests.head(f'https://doi.org/{given.group(1)}', headers=HDR, timeout=30)
                row.update(doi=given.group(1), status='arXiv DOI resolves at doi.org' if r.status_code in (301, 302)
                           else f'arXiv DOI does NOT resolve ({r.status_code})')
            elif given:
                r = requests.get(f'{API}/{given.group(1)}', headers=HDR, timeout=30)
                if r.ok:
                    m = r.json()['message']
                    row.update(doi=given.group(1), crossref_title=full_title(m), year=year_of(m))
                    row['similarity'] = round(sim(title, row['crossref_title']), 2)
                    row['status'] = check_year('DOI in paper resolves' + ('' if row['similarity'] >= 0.9 else
                                                                          ' BUT title differs - check'))
                else:   # not a Crossref DOI (e.g. another registration agency): ask the DOI resolver itself
                    h = requests.get(f'https://doi.org/api/handles/{given.group(1)}', headers=HDR, timeout=30)
                    ok = h.ok and h.json().get('responseCode') == 1
                    row.update(doi=given.group(1), status='DOI resolves at doi.org (not in Crossref; check title by hand)'
                               if ok else f'DOI in paper does NOT resolve ({r.status_code})')
            else:
                cands = []
                for q in ({'query.bibliographic': text}, {'query.title': title}):   # second search: title only
                    r = requests.get(API, params={**q, 'rows': 5}, headers=HDR, timeout=30)
                    cands += r.json()['message']['items']
                best = max(cands, key=lambda m: (sim(title, full_title(m)), year_of(m) == paper_year))
                s = sim(title, full_title(best))
                row.update(crossref_title=full_title(best), similarity=round(s, 2), year=year_of(best))
                if s >= 0.9:
                    row.update(doi=best['DOI'], status=check_year('found'))
                else:
                    row['status'] = 'not found'
        except Exception as e:  # network errors: report, do not guess
            row['status'] = f'lookup failed: {type(e).__name__}'
        rows.append(row)
        print(f"{key:28s} {row['status']:35s} {row['doi']}")
        time.sleep(0.3)
    with RESULT.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
