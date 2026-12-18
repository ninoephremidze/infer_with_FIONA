"""Paper I, Fig. mass_scan_cis_wide: CIS mass scan, recovered log10 M_Lz, y and x_c against the injected M_Lz.

Injection x_c = 0.02, y = 0.3, M_Lz = 3-1000 Msun (LIGO benchmark, one noise realization). Median with the central
1-sigma (solid) and 2-sigma (dotted) credible intervals.

Inputs (committed): results/posteriors/fiona/CIS_glworia_repro_mlz{3,10,30,100,300,1000}_xc0.02_y0.3_..._0.npz
(scripts/4_inference/run_inference_cis.py via slurm/run_inference_cis.sh, extracted with
scripts/4_inference/extract_posteriors.py).
Writes outputs/figures/paper/mass_scan_cis_wide.{png,pdf}.

Port of the CIS row (CIS_ROW=1 CIS_WIDE=1) of the scratch grid_mass_scans.py, with the setup of
notebooks/03_mass_scans.ipynb inlined.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from infer_with_fiona import paths, posteriors as P

FIG = paths.FIGURES_DIR / 'paper'
PUB = {'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5, 'xtick.direction': 'in',
       'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True}     # style of the paper's figures
MASSES = [3, 10, 30, 100, 300, 1000]
Y_TRUE = 0.3
SHAPE, LABEL, COLOR = 0.02, r'$x_c$', 'tab:red'


def sigma_bars(ax, x, samples_list, color, label=None):
    # median with the central 1-sigma (solid) and 2-sigma (dotted) credible intervals, both capped
    q = np.array([np.percentile(s, [2.275, 15.865, 50, 84.135, 97.725]) for s in samples_list])
    two = ax.errorbar(x, q[:, 2], yerr=[q[:, 2] - q[:, 0], q[:, 4] - q[:, 2]], fmt='none', ecolor=color,
                      elinewidth=1.0, capsize=2, capthick=1.0)
    two[2][0].set_linestyle(':')
    ax.errorbar(x, q[:, 2], yerr=[q[:, 2] - q[:, 1], q[:, 3] - q[:, 2]], fmt='o', ms=3.5, color=color,
                elinewidth=1.2, capsize=2.5, capthick=1.2, label=label)


def make(out_dir=None):
    """Draw the figure, write mass_scan_cis_wide.{png,pdf} to out_dir (default outputs/figures/paper/) and return
    the path of the PNG."""
    out = FIG if out_dir is None else Path(out_dir)
    shape, label, color = SHAPE, LABEL, COLOR
    samples = {M: P.load_fiona(P.fiona_label('CIS', Y_TRUE, shape, mlz=M))[0] for M in MASSES}
    x = np.log10(MASSES)
    with plt.rc_context(PUB):
        fig, A = plt.subplots(1, 3, figsize=(7.0, 2.0), sharex=True)
        a = A[0]; a.plot([0, 3.3], [0, 3.3], 'k:', lw=0.8)
        sigma_bars(a, x, [np.log10(samples[M]['MLz']) for M in MASSES], color)
        a.set(ylim=(-1.1, 3.5), yticks=[-1, 0, 1, 2, 3]); a.set_ylabel(r'$\log_{10}(M_{Lz}/M_\odot)$', labelpad=1)
        a = A[1]; a.axhline(Y_TRUE, color='k', lw=0.8, ls=':')
        sigma_bars(a, x, [samples[M]['y'] for M in MASSES], color)
        a.set(yscale='log', ylim=(0.1, 5)); a.set_yticks([0.1, 0.3, 1, 3]); a.set_yticklabels(['0.1', '0.3', '1', '3'])
        a.yaxis.set_minor_formatter(plt.NullFormatter()); a.set_ylabel('$y$', labelpad=1)
        a = A[2]; a.axhline(shape, color='k', lw=0.8, ls=':')
        sigma_bars(a, x, [samples[M]['lp'] for M in MASSES], color)
        a.set(ylim=(0, 1)); a.set_ylabel(label, labelpad=1)
        for a in A: a.set(xlim=(0.2, 3.3), xticks=[1, 2, 3])
        A[1].set_xlabel(r'true $\log_{10}(M_{Lz}/M_\odot)$')
        fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.2, wspace=0.3)
        for a in A: a.set_xlabel(r'true $\log_{10}(M_{Lz}/M_\odot)$')
        out.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'mass_scan_cis_wide.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    return out / 'mass_scan_cis_wide.png'


if __name__ == '__main__':
    print('wrote', make())
