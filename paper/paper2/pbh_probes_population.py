"""PBH bound figure from the population results (pbh_pop_bound.npz): 95% upper limits on f_PBH if no event of a
population is lensed, f_PBH < 3 / sum_i w_i tau1_i. GWTC (observed BBHs) and the three LISA seed models (Klein+16
catalogs, 4 yr), with the literature bounds of Carr et al. 2026 (each bound its own curve, coloured by class), styled
as notebook 04's pbh_probes figure. (The scratch version also defined an unused PBHbounds list and envelope(); removed.)

Paper II, Fig. pbh_probes_population. Inputs: data/paper/populations/pbh_pop_exact.npz (committed;
scripts/10_pbh_population/pbh_pop_exact.py) and the Carr et al. 2026 tables in data/external_bounds/PBHconstraints/
(not committed: fetch them with bash data/external_bounds/fetch_pbhconstraints.sh; $PBHCONSTRAINTS_DIR overrides).
M_PBH grid: pbh_pop_exact.npz's MP, identical to pbh_pop_bound.npz's (the earlier input of this plot).
Writes outputs/figures/paper/pbh_probes_population.{png,pdf}. See paper/README.md."""
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from infer_with_fiona import paths
D = paths.DATA_DIR / 'paper' / 'populations'
os.makedirs(paths.FIGURES_DIR / 'paper', exist_ok=True)
OUT = str(paths.FIGURES_DIR / 'paper' / 'pbh_probes_population')
OURS = [('LIGO GWTC observed', 'this work, GWTC', 'k', '-'),
        ('LISA popIII (Klein+16 catalog), 4 yr', 'this work, LISA light seeds (popIII)', 'navy', '--'),
        ('LISA Q3_d (Klein+16 catalog), 4 yr', 'this work, LISA heavy seeds, delays (Q3_d)', 'darkgoldenrod', '--'),
        ('LISA Q3_nod (Klein+16 catalog), 4 yr', 'this work, LISA heavy seeds, no delays (Q3_nod)', 'teal', '--')]

C26 = Path(os.environ.get('PBHCONSTRAINTS_DIR', str(paths.DATA_DIR / 'external_bounds' / 'PBHconstraints')))
if not (C26 / 'MACHO.dat').exists():
    raise SystemExit(f'{C26}: Carr et al. 2026 tables missing, run: bash data/external_bounds/fetch_pbhconstraints.sh')
# Literature bounds from the digitized tables of Carr et al. 2026 (arXiv:2601.06024, github.com/vianvask/PBHconstraints),
# files in log10(M/Msol), log10 f_PBH (arXiv numbers of each bound from the notebook PBHconstraints.nb).
# Each bound drawn separately, coloured by class; "hint" files (claimed signals) are not shown.
GROUPS = [('microlensing', 'tab:blue', ['MACHO', 'EROS', 'OGLE', 'SNe']),          # SNe: 1712.02240
          ('accretion', 'tab:red', ['acc', 'xray']),                                # 2002.10771, 1705.00791
          ('dynamical', 'tab:green', ['DynEff', 'WB', 'Eridanus', 'Segue1']),       # 2008.08077, 1406.5169, ...
          ('large-scale structure', 'tab:olive', ['LSS', 'Lya', 'PlIso', 'LyIso']), # 2008.08077, 1903.10509, 2508.*
          ('LIGO mergers', 'tab:purple', ['LIGO']),                                 # 2405.05732
          ('LVK lensing', 'tab:pink', ['LIGOlens'])]                                # 2303.17601
MG = np.geomspace(1e-1, 1e12, 1500)


E = np.load(D / 'pbh_pop_exact.npz')
MP = E['MP']


def make():
    """Draw the figure, write the PNG and PDF, and return the matplotlib figure."""
    with plt.rc_context({'font.size': 9, 'axes.labelsize': 10, 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True}):
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        for lab, col, files in GROUPS:                       # each bound as its own curve, as in Carr et al. 2026
            for q, fn in enumerate(files):
                b = np.loadtxt(C26 / f'{fn}.dat'); b = b[np.argsort(b[:, 0])]
                m, f = 10 ** b[:, 0], 10 ** b[:, 1]
                ax.plot(m, f, '-', color=col, lw=1.6, alpha=0.45, label=lab if q == 0 else None)
                ax.fill_between(m, f, 1e3, color=col, alpha=0.06, lw=0)
        for key, lab, col, ls in OURS:
            f = E['fexact'][list(E['labels']).index(key)]           # exact Poisson bound (pbh_pop_exact.py)
            ok = np.isfinite(f) & (f < 10)
            ax.plot(MP[ok], f[ok], ls, color=col, lw=1.6, label=lab)
        ax.set(xscale='log', yscale='log', xlim=(1, 1e10), ylim=(1e-5, 1), xlabel=r'$M_{\rm PBH}\ [M_\odot]$',
               ylabel=r'$f_{\rm PBH}$')
        ax.set_xticks([1, 1e2, 1e4, 1e6, 1e8, 1e10])
        ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.21), ncol=3, handlelength=2.2,
                  columnspacing=1.5)
        fig.tight_layout()
        fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
    print('wrote', OUT)
    return fig


if __name__ == '__main__':
    make()
