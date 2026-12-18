"""Paper II, Table tab:dm_constraints: offset of the posterior median from the injected value, in units of the
posterior standard deviation, (median - truth) / std, for log10 M_Lz, y and the shape parameter l, of the LIGO runs
injected with M_Lz = 100 Msun and y = 0.3 (same noise realization). For the collapsed SIDM halo (xi_core = 0) the
posterior of xi_core is its flat prior on [0, 1] (median ~0.5, std ~1/sqrt(12)), so the table quotes 'prior' instead of
an offset, which would only measure the distance of the injected value from the prior centre. The script checks this.

Inputs (committed, results/posteriors/fiona/):
  PBH_glworia_repro_mlz100_y0.3_..._0.npz, CIS_glworia_repro_mlz100_xc0.02_y0.3_..._wtabv4lal_0.npz,
  ULA_glworia_repro_mlz100_rs0.5_y0.3_..._0.npz, NFW_glworia_repro_mlz100_kappa8_y0.3_..._0.npz,
  SIDM_glworia_repro_mlz100_xi0_y0.3_..._0.npz
Prints the table rows in LaTeX and writes them to outputs/figures/paper/table_dm_constraints.tex.
"""
from pathlib import Path

import numpy as np

from _posteriors import FIG, Y_TRUE, load

MLZ = 100
ROWS = [('PBH', None, 'PBH (none)'), ('CIS', 0.02, r'CIS ($\xc=0.02$)'), ('ULA', 0.5, r'ULA ($\rs=0.5$)'),
        ('NFW', 8.0, r'NFW ($\kappa=8$)'), ('SIDM', 0, r'SIDM ($\xi_{\rm core}=0$)')]
PRIOR_ONLY = {'SIDM'}    # shape posterior equals its flat prior on [0, 1]: quoted as 'prior'
# values in paper2_dm_constraints.tex, for the check below
PAPER = {'PBH': (-1.26, +0.41, None), 'CIS': (-0.80, -0.35, +0.34), 'ULA': (-1.00, +0.51, -0.59),
         'NFW': (-0.38, +0.36, +0.54), 'SIDM': (-1.38, +0.33, 'prior')}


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
        if lens in PRIOR_ONLY:
            l = s['lp']
            flat = abs(np.median(l) - 0.5) < 0.05 and abs(np.std(l) - 12 ** -0.5) < 0.02
            print(f'{lens}: shape posterior median {np.median(l):.3f}, std {np.std(l):.3f} '
                  f'(flat prior: 0.5, {12 ** -0.5:.3f}); offset would be {vals[2]:+.2f}; consistent with prior: {flat}')
            ok &= flat
            vals[2] = 'prior'
        cells = ['--' if v is None else v if isinstance(v, str) else f'${v:+.2f}$' for v in vals]
        lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
        rows.append(dict(lens=lens, shape=shape, log10_MLz=vals[0], y=vals[1], l=vals[2]))
        for v, p in zip(vals, PAPER[lens]):
            ok &= (v is None and p is None) or (isinstance(v, str) and v == p) or \
                  (isinstance(v, float) and isinstance(p, float) and round(v, 2) == p)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'table_dm_constraints.tex').write_text('\n'.join(lines) + '\n')
    return rows, lines, ok


if __name__ == '__main__':
    _, lines, ok = make()
    print('\n'.join(lines))
    print('all entries match the paper:', ok)
