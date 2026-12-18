"""Population version of Fig. sidm_probes: published SIDM constraints (LIT table, style and axes of
sidm_collapse_bounds/plot_probes_collapse.py) with the 95% upper limit on sigma/m if no event of a LISA source population
(4 yr, seed models popIII, Q3_d, Q3_nod; pop_rate.py) is lensed by a collapsed halo, N_lens(sigma/m) > 3.
xi_core = 0 solid (hatched above), xi_core = 1 dashed; each limit spans the tau-weighted 16-84% <v> of the lensing halos.
LISA sources: detected events (SNR > 8, 4 yr) of the Klein+16 catalogs as Caliskan+23 (lisa_catalog.py, populations.lisa_catalog).

Paper II, Fig. sidm_probes_population. Inputs (committed): data/paper/populations/pop_rate_LISA_xi{0,1}.npz
(scripts/8_populations/pop_rate.py, slimmed by slim_pop_rate.py); the literature table in _lit_bounds.py.
Writes outputs/figures/paper/sidm_probes_population.{png,pdf}. See paper/README.md."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from infer_with_fiona import paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _lit_bounds import LIT, CITE                                     # identical LIT table and citations
D = paths.DATA_DIR / 'paper' / 'populations'
os.makedirs(paths.FIGURES_DIR / 'paper', exist_ok=True)
OUT = str(paths.FIGURES_DIR / 'paper' / 'sidm_probes_population')
TOP = 3e4
POPS = [('popIII', 'light seeds (popIII)', 'navy'), ('Q3_nod', 'heavy seeds, no delays (Q3_nod)', 'teal'),
        ('Q3_d', 'heavy seeds, delays (Q3_d)', 'darkgoldenrod')]

R = {xi: np.load(D / f'pop_rate_LISA_xi{xi}.npz') for xi in (0, 1)}
SM = R[0]['SM']


def make():
    """Draw the figure, write the PNG and PDF, and return the matplotlib figure."""
    rows = []
    with plt.rc_context({'font.size': 9, 'axes.labelsize': 10, 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True}):
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        handles, labels = [], []
        for lab, v0, v1, val, kind, col in LIT:
            if kind in ('ul', 'soft'):
                ls = '-' if kind == 'ul' else '--'
                ax.plot([v0, v1], [val, val], color=col, lw=1.8, ls=ls, zorder=6 if kind == 'soft' else 2)
                if kind == 'ul':
                    ax.add_patch(plt.Rectangle((v0, val), v1 - v0, TOP - val, facecolor='none', edgecolor=col,
                                               hatch='///', lw=0, alpha=0.6))
                handles.append(plt.Line2D([], [], color=col, lw=1.8, ls=ls))
            else:
                filled = kind == 'range'
                ax.add_patch(plt.Rectangle((v0, val[0]), v1 - v0, val[1] - val[0], facecolor=col if filled else 'none',
                                           edgecolor='none' if filled else col, alpha=0.4 if filled else 1, ls='--', lw=1.2))
                handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=col if filled else 'none',
                                             edgecolor='none' if filled else col, alpha=0.4 if filled else 1, ls='--', lw=1.2))
            labels.append(f'{lab} ({CITE[lab]})')
        for key, lab, col in POPS:
            drawn = False
            for xi, ls in ((0, '-'), (1, '--')):
                P = R[xi]
                pk = [k[:-3] for k in P.files if k.startswith(key + ' ') and k.endswith('__N')][0]
                N, vlo, vhi = P[f'{pk}__N'], P[f'{pk}__v_lo'], P[f'{pk}__v_hi']
                hit = np.where(N > 3)[0]
                if not len(hit) or N[-1] < 3.3:     # no limit unless N_lens(all collapsed) exceeds 3 by more than the
                                                    # Monte Carlo scatter of the drawn events (checks/a9_bootstrap.py)
                    rows.append((key, xi, float(P[f'{pk}__n_events']), float(N[-1]), np.nan, np.nan, np.nan))
                    continue
                j = hit[0]; drawn = True
                rows.append((key, xi, float(P[f'{pk}__n_events']), float(N[-1]), SM[j], vlo[j], vhi[j]))
                ax.plot([vlo[j], vhi[j]], [SM[j]] * 2, color=col, ls=ls, lw=1.6, solid_capstyle='butt', zorder=7)
                if xi == 0:
                    ax.add_patch(plt.Rectangle((vlo[j], SM[j]), vhi[j] - vlo[j], TOP - SM[j], facecolor='none',
                                               edgecolor=col, hatch='\\\\\\\\', lw=0, alpha=0.35))
            if drawn:
                n_ev = int(round(rows[-1][2]))
                handles.append(plt.Line2D([], [], color=col, lw=1.6))
                labels.append(f'this work: LISA {lab}')
        handles += [plt.Line2D([], [], color='k', lw=1.4, ls='-'), plt.Line2D([], [], color='k', lw=1.4, ls='--')]
        labels += [r'this work: $\xi_{\rm core}=0$', r'this work: $\xi_{\rm core}=1$']
        ax.set(xscale='log', yscale='log', xlim=(6, 6e3), ylim=(1e-2, TOP), xlabel=r'$\langle v\rangle$ [km s$^{-1}$]',
               ylabel=r'$\sigma/m$ [cm$^2$ g$^{-1}$]')
        ax.legend(handles, labels, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False,
                  handlelength=1.5, columnspacing=0.8, borderaxespad=0.4)
        fig.tight_layout()
        fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
    for key, xi, n, nall, s, a, b in rows:
        print(f'{key:7s} xi{xi}: {n:.0f} events, N_lens(all collapsed) {nall:.3g} | '
              + (f'sigma/m > {s:.3g} cm^2/g at <v> {a:.2g}-{b:.2g} km/s' if np.isfinite(s) else 'no limit'))
    print('wrote', OUT + '.png')
    return fig


if __name__ == '__main__':
    make()
