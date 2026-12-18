"""Paper II, Table tab:sidm_mc: model comparison for a core-collapsed (G26) halo with M_Lz = 100 Msun at y = 0.3,
injected into the LIGO benchmark data (direct FIONA evaluation, xi_core = 0 and 1) and fit with no lens, a point mass,
an NFW lens (C24 prior 0.1 <= kappa <= 10) and the collapsed-halo lens. All runs share the noise realization, so
ln B = ln Z_model - ln Z_collapsed (dynesty log evidences, bilby's log_evidence and log_evidence_err).

Inputs (committed, results/posteriors/fiona/, the 'info' of each npz):
  {NONE,PBH}_glworia_repro_mlz100_y0.3_..._injSIDMxi<XI>_0.npz, NFW_glworia_repro_mlz100_kappa8_y0.3_..._injSIDMxi<XI>_0.npz,
  SIDM_glworia_repro_mlz100_xi<XI>_y0.3_..._injSIDMxi<XI>_0.npz
Prints the table (with the propagated evidence errors) and writes the LaTeX rows to
outputs/figures/paper/table_sidm_model_comparison.tex.
"""
from pathlib import Path

import numpy as np

from _posteriors import FIG, load

XIS = (0, 1)
MODELS = [('NONE', None, 'No lens'), ('PBH', None, 'Point mass'), ('NFW', 8, r'NFW ($0.1\le\kappa\le10$)'),
          ('SIDM', 'xi', 'Collapsed halo')]
PAPER = {'NONE': (-87.3, -66.3), 'PBH': (-0.4, -0.1), 'NFW': (+0.8, +1.1), 'SIDM': (0.0, 0.0)}

def make(out_dir=None):
    """Compute the table, write its LaTeX rows to <out_dir>/table_sidm_model_comparison.tex (default
    outputs/figures/paper/) and return (rows, report, latex_lines, ok): rows is a list of dicts with ln Z, ln B and
    their errors per fit model and injected xi_core, report the plain-text table, ok whether all entries match the
    paper."""
    out = FIG if out_dir is None else Path(out_dir)
    Z = {}
    for xi in XIS:
        for lens, shape, _ in MODELS:
            info = load(lens, xi if shape == 'xi' else shape, mlz=100, inj=f'injSIDMxi{xi}')[1]
            Z[lens, xi] = (info['log_evidence'], info['log_evidence_err'])

    report = [f'{"fit model":28s}' + ''.join(f'{"inj xi=" + str(xi) + ": ln Z":>22s}{"ln B":>16s}' for xi in XIS)]
    rows, lines, ok = [], [], True
    for lens, _, name in MODELS:
        row, cells = f'{name:28s}', []
        for k, xi in enumerate(XIS):
            (lz, e), (lz0, e0) = Z[lens, xi], Z['SIDM', xi]
            lnb = lz - lz0
            err = 0.0 if lens == 'SIDM' else np.hypot(e, e0)
            row += f'{lz:16.3f} +- {e:.2f}{lnb:+10.2f} +- {err:.2f}'
            cells.append('$0$' if lens == 'SIDM' else f'${lnb:+.1f}$')
            ok &= round(lnb, 1) == PAPER[lens][k]
            rows.append(dict(model=lens, xi_core=xi, lnZ=lz, lnZ_err=e, lnB=lnb, lnB_err=err))
        report.append(row)
        lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'table_sidm_model_comparison.tex').write_text('\n'.join(lines) + '\n')
    return rows, report, lines, ok


if __name__ == '__main__':
    _, report, lines, ok = make()
    print('\n'.join(report))
    print('\n'.join(lines))
    print('all entries match the paper:', ok)
