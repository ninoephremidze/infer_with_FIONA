"""Paper II, Table tab:dm_constraints: offset of the posterior median from the injected value, in units of the
posterior standard deviation, (median - truth) / std, for log10 M_Lz, y and the shape parameter l, of the LIGO runs
injected with M_Lz = 100 Msun and y = 0.3 (same noise realization).

Inputs (committed, results/posteriors/fiona/):
  PBH_glworia_repro_mlz100_y0.3_..._0.npz, CIS_glworia_repro_mlz100_xc0.02_y0.3_..._wtabv4lal_0.npz,
  ULA_glworia_repro_mlz100_rs0.5_y0.3_..._0.npz, NFW_glworia_repro_mlz100_kappa8_y0.3_..._0.npz
Prints the table rows in LaTeX and writes them to outputs/figures/paper/table_dm_constraints.tex.
"""
from pathlib import Path

import numpy as np

from _posteriors import FIG, Y_TRUE, load

MLZ = 100
ROWS = [('PBH', None, 'PBH (none)'), ('CIS', 0.02, r'CIS ($\xc=0.02$)'), ('ULA', 0.5, r'ULA ($\rs=0.5$)'),
        ('NFW', 8.0, r'NFW ($\kappa=8$)')]
# values in paper2_dm_constraints.tex, for the check below
PAPER = {'PBH': (-1.26, +0.41, None), 'CIS': (-0.80, -0.35, +0.34), 'ULA': (-1.00, +0.51, -0.59),
         'NFW': (-0.38, +0.36, +0.54)}


def offset(x, truth):
    return (np.median(x) - truth) / np.std(x)


def make(out_dir=None):
    """Compute the table, write its LaTeX rows to <out_dir>/table_dm_constraints.tex (default outputs/figures/paper/)
    and return (rows, latex_lines, ok): rows is a list of dicts with the offsets (None where the lens has no shape
    parameter), ok whether all entries match the paper."""
    out = FIG if out_dir is None else Path(out_dir)
    rows, lines, ok = [], [], True
    for lens, shape, name in ROWS:
        s, _ = load(lens, shape, mlz=MLZ)
        vals = [offset(np.log10(s['MLz']), np.log10(MLZ)), offset(s['y'], Y_TRUE),
                None if shape is None else offset(s['lp'], shape)]
        cells = ['--' if v is None else f'${v:+.2f}$' for v in vals]
        lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
        rows.append(dict(lens=lens, shape=shape, log10_MLz=vals[0], y=vals[1], l=vals[2]))
        for v, p in zip(vals, PAPER[lens]):
            ok &= (v is None and p is None) or (v is not None and p is not None and round(v, 2) == p)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'table_dm_constraints.tex').write_text('\n'.join(lines) + '\n')
    return rows, lines, ok


if __name__ == '__main__':
    _, lines, ok = make()
    print('\n'.join(lines))
    print('all entries match the paper:', ok)
