"""Paper II, Fig. mass_scan_grid_noCIS: mass scans of the NFW, collapsed-SIDM, ULA and PBH lenses.

Rows: recovered log10 M_Lz, y and the shape parameter (kappa, xi_core, r_s^ULA) against the injected M_Lz = 3-1000
Msun, at y = 0.3 (LIGO benchmark, one noise realization). One column per lens. Median with the central 1-sigma
(solid) and 2-sigma (dotted) credible intervals.

Inputs (committed, results/posteriors/fiona/):
  NFW_glworia_repro_mlz<M>_kappa8_y0.3_..._0.npz     injected kappa = 8
  SIDM_glworia_repro_mlz<M>_xi0_y0.3_..._0.npz       collapsed halo (G26), injected xi_core = 0
  ULA_glworia_repro_mlz<M>_rs0.5_y0.3_..._0.npz      injected r_s^ULA = 0.5
  PBH_glworia_repro_mlz<M>_y0.3_..._0.npz
Writes outputs/figures/paper/mass_scan_grid_noCIS.{png,pdf}.

Port of panel (B) of the scratch grid_mass_scans.py run with DROP=CIS TAG=_noCIS GRID_WSPACE=0.5 (XI=0), with the
setup of notebooks/03_mass_scans.ipynb inlined.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _posteriors import FIG, PUB, MASSES, Y_TRUE, load, sigma_bars

COLL = 'collapsed'
LENSES = {  # lens: (injected shape parameter, its label, colour)
    'NFW': (8.0, r'$\kappa$', 'tab:pink'),
    COLL: (0.0, r'$\xi_{\rm core}$', 'tab:blue'),
    'ULA': (0.5, r'$r_s^{\rm ULA}$', 'tab:purple'),
    'PBH': (None, None, 'tab:brown'),
}
NAME = {'ULA': 'ULA', 'PBH': 'PBH', 'NFW': 'NFW', COLL: 'collapsed SIDM'}
ORDER = list(LENSES)


def make(out_dir=None):
    """Draw the figure, write mass_scan_grid_noCIS.{png,pdf} to out_dir (default outputs/figures/paper/) and return
    the path of the PNG."""
    out = FIG if out_dir is None else Path(out_dir)
    samples = {(lens, M): load('SIDM' if lens == COLL else lens, shape, mlz=M)[0]
               for lens, (shape, _, _) in LENSES.items() for M in MASSES}
    with plt.rc_context(PUB):
        fig, A = plt.subplots(3, len(ORDER), figsize=(1.55 * len(ORDER), 4.6), sharex=True)
        for j, lens in enumerate(ORDER):
            shape, label, color = LENSES[lens]; x = np.log10(MASSES)
            a = A[0, j]; a.plot([0, 3.3], [0, 3.3], 'k:', lw=0.8)
            sigma_bars(a, x, [np.log10(samples[lens, M]['MLz']) for M in MASSES], color)
            a.set(ylim=(-1.1, 3.5)); a.set_title(NAME[lens], fontsize=8)
            a = A[1, j]; a.axhline(Y_TRUE, color='k', lw=0.8, ls=':')
            sigma_bars(a, x, [samples[lens, M]['y'] for M in MASSES], color)
            a.set(yscale='log', ylim=(0.1, 5)); a.set_yticks([0.1, 0.3, 1, 3]); a.set_yticklabels(['0.1', '0.3', '1', '3']); a.yaxis.set_minor_formatter(plt.NullFormatter())
            a = A[2, j]
            if label is None:
                a.axis('off'); A[1, j].set_xlabel(r'true $\log_{10}(M_{Lz}/M_\odot)$'); A[1, j].tick_params(labelbottom=True)
            else:
                sigma_bars(a, x, [samples[lens, M]['lp'] for M in MASSES], color); a.axhline(shape, color='k', lw=0.8, ls=':')
                a.set(ylim=(0, 10) if lens == 'NFW' else (0, 1)); a.set_ylabel(label, labelpad=0)
            if LENSES[lens][1] is not None: A[2, j].set(xlabel=r'true $\log_{10}(M_{Lz}/M_\odot)$', xlim=(0.2, 3.3))
        A[0, 0].set_ylabel(r'$\log_{10}(M_{Lz}/M_\odot)$'); A[1, 0].set_ylabel('$y$')
        for j in range(1, len(ORDER)):
            A[0, j].tick_params(labelleft=False); A[1, j].tick_params(labelleft=False)
        fig.subplots_adjust(left=0.08, right=0.995, top=0.95, bottom=0.09, wspace=0.5, hspace=0.12)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'mass_scan_grid_noCIS.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    return out / 'mass_scan_grid_noCIS.png'


if __name__ == '__main__':
    print('wrote', make())
