"""Shared helpers of the Paper II scripts that read the shipped inference posteriors.

All samples come from results/posteriors/fiona/<label>.npz (equal-weight samples, written by
scripts/4_inference/extract_posteriors.py --ship from the bilby runs of scripts/4_inference/run_inference_ula_pbh.py).
'lp' is the shape parameter of each lens: r_s^ULA (ULA), kappa (NFW), xi_core (collapsed SIDM), x_c (CIS).
"""
import numpy as np

from infer_with_fiona import paths, posteriors as P

FIG = paths.FIGURES_DIR / 'paper'
PUB = {'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5, 'xtick.direction': 'in',
       'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True}     # style of the paper's figures
MASSES = [3, 10, 30, 100, 300, 1000]
Y_TRUE = 0.3
TAIL = 'high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal'


def label(lens, shape=None, mlz=100, inj=None):
    """Run label. lens in CIS, ULA, PBH, NFW, SIDM, ULANFW, NONE. inj: suffix of a run with a different injection
    (e.g. 'injSIDMxi0', 'injULANFW')."""
    if lens in ('CIS', 'ULA', 'PBH', 'NFW') and inj is None:
        return P.fiona_label(lens, Y_TRUE, shape, mlz=mlz)
    name = {'ULA': 'rs', 'ULANFW': 'rs', 'NFW': 'kappa', 'SIDM': 'xi'}.get(lens)    # PBH, NONE: no shape tag
    tag = f'_{name}{shape:g}' if name else ''
    return f'{lens}_glworia_repro_mlz{mlz:g}{tag}_y{Y_TRUE:g}_{TAIL}' + (f'_{inj}' if inj else '') + '_0'


def load(lens, shape=None, mlz=100, inj=None):
    """(samples dict, info dict) of a shipped run."""
    return P.load_fiona(label(lens, shape, mlz, inj))


def sigma_bars(ax, x, samples_list, color, label=None):
    # median with the central 1-sigma (solid) and 2-sigma (dotted) credible intervals, both capped
    q = np.array([np.percentile(s, [2.275, 15.865, 50, 84.135, 97.725]) for s in samples_list])
    two = ax.errorbar(x, q[:, 2], yerr=[q[:, 2] - q[:, 0], q[:, 4] - q[:, 2]], fmt='none', ecolor=color,
                      elinewidth=1.0, capsize=2, capthick=1.0)
    two[2][0].set_linestyle(':')
    ax.errorbar(x, q[:, 2], yerr=[q[:, 2] - q[:, 1], q[:, 3] - q[:, 2]], fmt='o', ms=3.5, color=color,
                elinewidth=1.2, capsize=2.5, capthick=1.2, label=label)


# corner settings of the lens-posterior panels (as scripts/5_figures/plot_ula_pbh_corners.py)
LEVELS = (1 - np.exp(-0.5), 1 - np.exp(-2))
BINS_2D, BINS_1D = 25, 10
LENS_FIG_IN = 7.2
CORNER_STYLE = dict(levels=LEVELS, show_titles=False, plot_density=False, plot_datapoints=False, max_n_ticks=4,
                    bins=BINS_2D, smooth=0.9, hist_bin_factor=BINS_1D / BINS_2D)
