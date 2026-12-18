"""Paper I, Fig. core_calibration_width: standard deviation of x_c from the CIS mass-scan posteriors against the
Fisher forecast truncated to the prior box, as a function of M_Lz (x_c = 0.02, y = 0.3, LIGO benchmark source).

Inputs (committed):
  results/posteriors/fiona/CIS_glworia_repro_mlz{3,10,30,100,300,1000}_xc0.02_y0.3_..._0.npz
      (scripts/4_inference/run_inference_cis.py via slurm/run_inference_cis.sh, extracted with
       scripts/4_inference/extract_posteriors.py)
  data/core_fisher_LIGO_CIS.npz   (scripts/1_fisher/core_size_fisher.py, bilby's default PSD as in the inference)
Writes outputs/figures/paper/core_calibration_width.png and core_calibration_width_table.csv.

Port of the scratch calib_compare.py (its bilby-PSD figure only).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from infer_with_fiona import paths, posteriors

FIG0 = str(paths.FIGURES_DIR / 'paper')
MASSES = [3, 10, 30, 100, 300, 1000]
XC_TRUE, Y_TRUE = 0.02, 0.3
LNM_BOX, Y_BOX, XC_BOX = (np.log(0.1), np.log(2000.0)), (0.1, 5.0), (0.0, 1.0)   # prior box of the inference
Z = np.random.default_rng(1).standard_normal((400000, 3))


def truncated_std(cov, truth):
    # std of x_c of the Fisher Gaussian (ln M_Lz, y, x_c) after truncation to the prior box
    w, V = np.linalg.eigh(cov)
    s = np.asarray(truth) + Z @ (V * np.sqrt(np.clip(w, 0, None))).T
    inside = ((s[:, 0] >= LNM_BOX[0]) & (s[:, 0] <= LNM_BOX[1]) & (s[:, 1] >= Y_BOX[0]) & (s[:, 1] <= Y_BOX[1])
              & (s[:, 2] >= XC_BOX[0]) & (s[:, 2] <= XC_BOX[1]))
    return s[inside, 2].std()


def fisher_curve(fn):
    g = np.load(fn)
    i, k = list(g['x_c']).index(XC_TRUE), list(g['y']).index(Y_TRUE)
    M = g['M_Lz']
    tr = np.array([truncated_std(g['cov_t'][i, j, k], (np.log(m), Y_TRUE, XC_TRUE)) for j, m in enumerate(M)])
    return [10 ** np.interp(np.log10(m), np.log10(M), np.log10(tr)) for m in MASSES]


def make(out_dir=FIG0):
    """Compute the widths, write the table and the figure into out_dir, and return (table, path of the PNG)."""
    FIG = str(out_dir)
    pe_std = {m: posteriors.load_fiona(posteriors.fiona_label('CIS', Y_TRUE, XC_TRUE, mlz=m))[0]['lp'].std()
              for m in MASSES}
    T = pd.DataFrame({'M_Lz': MASSES, 'posterior': [pe_std[m] for m in MASSES],
                      'Fisher bilby PSD': fisher_curve(paths.CORE_FISHER_GRID)})
    T['post/Fisher bilby'] = T['posterior'] / T['Fisher bilby PSD']
    os.makedirs(FIG, exist_ok=True)
    T.to_csv(f'{FIG}/core_calibration_width_table.csv', index=False)
    print(T.round(4).to_string(index=False))

    STY = {'font.size': 8, 'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.direction': 'in',
           'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True}
    with plt.rc_context(STY):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        ax.axhline(1 / np.sqrt(12), color='0.6', ls=':', lw=1, label='flat prior')
        ax.loglog(T['M_Lz'], T['posterior'], 'o-', color='k', ms=4, lw=1.3, label='posterior')
        ax.loglog(T['M_Lz'], T['Fisher bilby PSD'], 's--', color='tab:blue', ms=4, lw=1.3, label='Fisher, truncated to prior')
        ax.set(xlabel=r'$M_{Lz}\ [M_\odot]$', ylabel=r'standard deviation of $x_c$')
        ax.legend(frameon=False, loc='lower left')
        fig.tight_layout()
        fig.savefig(f'{FIG}/core_calibration_width.png', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print(f'wrote {FIG}/core_calibration_width.png')
    return T, f'{FIG}/core_calibration_width.png'


if __name__ == '__main__':
    make()
