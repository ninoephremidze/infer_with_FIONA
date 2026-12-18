"""Paper II, Fig. cdm_nfw_fisher: NFW halos on the CDM c-M relation (Diemer & Joyce 2019), FIONA lensing.

Inputs (committed, data/cdm/):
  fiona_cdm_LIGO_BBH_30_{steep_core,cis_x2}.npz   (scripts/6_cdm_halos/fiona_cdm.py)
  fiona_cdm_rate_post_SMBHB_{1e4..1e7}_imr.npz    (scripts/6_cdm_halos/fiona_cdm_rate_post.py, see its README)
  native_snr.npz                                   (scripts/6_cdm_halos/native_snr.py)
Writes outputs/figures/paper/cdm_nfw_fisher.{png,pdf}.

(a) Delta chi^2 vs M200 for a halo halfway to the source (comoving): LISA with the binary's intrinsic parameters
    refit, LIGO with amplitude, phase and time refit; lines b = r_F, bands 0.3-3 r_F; dashed lines: the
    likelihood-ratio thresholds 14.2 (3 sigma) and 31.8 (5 sigma) for three lens parameters.
(b) Largest detectable impact parameter b_max / r_F (LISA, halfway), likelihood-ratio 3 sigma (solid) and Bayes
    factor B >= 100 (dashed).
(c) sigma(ln c200) at fixed M200, intrinsic parameters marginalized, LISA, b = r_F; drawn only where detected (3 sigma);
    dashed line: CDM c-M scatter, sigma(ln c200) = 0.16 ln 10 = 0.37.
Only points converged between the two FIONA quadrature schedules are drawn.

This is the single source of the figure. scripts/6_cdm_halos/plot_cdm_halos.py runs this file.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
from matplotlib.lines import Line2D

from infer_with_fiona import paths
D = str(paths.DATA_DIR / 'cdm')                 # post-processed results
FIG = str(paths.FIGURES_DIR / 'paper')
TAG = '_imr'                                    # full IMRPhenomD band, LISA at its native SNR
PUB = {'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.direction': 'in',
       'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True}
LISA = [('SMBHB_1e4', r'LISA, $10^4+10^4\,M_\odot$', 'tab:blue'),
        ('SMBHB_1e5', r'LISA, $10^5+10^5\,M_\odot$', 'tab:green'),
        ('SMBHB_1e6', r'LISA, $10^6+10^6\,M_\odot$', 'tab:cyan'),
        ('SMBHB_1e7', r'LISA, $10^7+10^7\,M_\odot$', 'navy')]   # colours as in Fig. sidm_probes
M_BC = 3.3e10                                   # panels (b), (c): M200 range quoted in the text
THR3, THR5 = 14.2, 31.8


def make():
    """Compute and draw the figure, write it to outputs/figures/paper/, and return the matplotlib figure."""
    IMR_SNR = {k: round(float(v)) for k, v in np.load(f'{D}/native_snr.npz').items()}  # native SNR, full IMR band
    L1 = np.load(f'{D}/fiona_cdm_LIGO_BBH_30_steep_core.npz')
    L2 = np.load(f'{D}/fiona_cdm_LIGO_BBH_30_cis_x2.npz')
    lconv = np.abs(L1['dchi2'] - L2['dchi2']) <= 0.02 * np.abs(L2['dchi2'])
    LIGO_LAB = r'LIGO, $30+30\,M_\odot$' + r' ($\varrho=32$)'

    with plt.rc_context(PUB):
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.4))
        M = L1['M200']; d = np.where(lconv, L1['dchi2'], np.nan)
        a1.fill_between(M, d[:, 2], d[:, 0], color='0.25', alpha=0.18, lw=0)
        a1.plot(M, d[:, 1], color='0.25', lw=1.5, label=LIGO_LAB)
        for name, lab, col in LISA:
            P = np.load(f'{D}/fiona_cdm_rate_post_{name}{TAG}.npz')
            lab = lab + rf' ($\varrho={IMR_SNR[name]:.0f}$)'
            M, b = P['M200'], list(np.round(P['b_rF'], 3))
            iz = int(np.argmin(np.abs(P['z_L'] - P['z_L'][len(P['z_L']) // 2])))
            k1, k0, k3 = b.index(1.0), b.index(0.3), b.index(3.0)
            dd = np.where(P['conv'][iz], P['d_int'][iz], np.nan)
            a1.fill_between(M, dd[:, k3], dd[:, k0], color=col, alpha=0.18, lw=0)
            a1.plot(M, dd[:, k1], color=col, lw=1.5, label=lab)
            for crit, ls in (('LRT_3sig', '-'), ('Bayes_B100', '--')):
                bm = P[f'{crit}__b_max'][iz].astype(float)
                fl = P[f'{crit}__flag'][iz]
                bm = np.where((fl == 9) | (bm <= 0) | (M > M_BC), np.nan, bm)
                a2.plot(M, bm, color=col, lw=1.5 if ls == '-' else 1.1, ls=ls)
            s = np.where(P['conv_sig'][iz, :, k1], P['sig'][iz, :, k1, 1, 2], np.nan)
            det = dd[:, k1] >= THR3
            if (det & (M <= M_BC)).any():   # converged trend below 3 sigma, from 1e9 Msun (the range of panel b)
                a3.plot(M, np.where((M <= M_BC) & (M >= 1e9), s, np.nan), color=col, lw=1.1, ls=':')
            a3.plot(M, np.where(det & (M <= M_BC), s, np.nan), color=col, lw=1.8, marker='o', ms=2.5, label=lab)
        for t, tl in ((THR3, r'$3\sigma$'), (THR5, r'$5\sigma$')):
            a1.axhline(t, color='k', lw=0.7, ls='--')
            a1.text(2.5e3, t / 1.4 if t == THR3 else t * 1.4, tl, fontsize=6.5, va='top' if t == THR3 else 'bottom')
        a1.set(xscale='log', yscale='log', xlim=(1e3, 1e11), ylim=(1e-8, 1e3), xlabel=r'$M_{200}\ [M_\odot]$',
               ylabel=r'$\Delta\chi^2$')
        a1.set_xticks([1e3, 1e5, 1e7, 1e9, 1e11])
        a1.plot([], [], color='0.25', lw=1.5)
        a2.plot([], [], color='k', ls='-', label=r'$3\sigma$ likelihood ratio')
        a2.plot([], [], color='k', ls='--', lw=1.1, label=r'Bayes factor $\geq100$')
        a2.set(xscale='log', yscale='log', xlim=(5e8, 2e11), ylim=(0.1, 5), xlabel=r'$M_{200}\ [M_\odot]$',
               ylabel=r'$b_{\max}/r_F$')
        a2.legend(frameon=False, loc='lower right', handlelength=1.8, bbox_to_anchor=(1.0, 0.1))
        a3.axhline(0.16 * np.log(10), color='k', lw=0.7, ls='--', label='_thr')   # CDM c-M scatter, 0.16 in log10 (Diemer & Joyce 2019)
        a3.set(xscale='log', yscale='log', xlim=(5e8, 2e11), ylim=(0.1, 1), xlabel=r'$M_{200}\ [M_\odot]$',
               ylabel=r'$\sigma(\ln c_{200})$ at fixed $M_{200}$')
        a3.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0]))   # one decade: label 0.1, 0.2, 0.5, 1
        a3.yaxis.set_major_formatter(FixedFormatter(['0.1', '0.2', '0.5', '1']))
        a3.yaxis.set_minor_formatter(NullFormatter())

        def fit(ax, axis='both'):   # axis ranges from the plotted data (log padding in y, none in x)
            xs, ys = [], []
            for ln in ax.get_lines():
                x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
                ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
                if ok.sum() and ln.get_label() != '_thr':
                    xs += list(x[ok]); ys += list(y[ok])
            pad = lambda lo, hi: (lo / (hi / lo) ** 0.08, hi * (hi / lo) ** 0.08)
            if axis in ('both', 'x'): ax.set_xlim(min(xs), max(xs))   # no x padding: lines span the panel
            if axis in ('both', 'y'): ax.set_ylim(*pad(min(ys), max(ys)))
        fit(a2); fit(a3)
        for ax_, tk in ((a2, [0.2, 0.3, 0.5, 1.0, 1.5]), (a3, [0.2, 0.3, 0.5, 1.0, 2.0])):
            y0, y1 = ax_.get_ylim(); tk = [t for t in tk if y0 <= t <= y1]
            ax_.yaxis.set_major_locator(FixedLocator(tk)); ax_.yaxis.set_major_formatter(FixedFormatter([f'{t:g}' for t in tk]))
            ax_.yaxis.set_minor_formatter(NullFormatter())
        a1.set_ylim(1e-8, 3e2)
        hs = [Line2D([], [], color=c, lw=1.8) for _, _, c in LISA]
        ls_ = [h.get_label() for h in a3.get_lines() if not h.get_label().startswith('_')]
        fig.legend([Line2D([], [], color='0.25', lw=1.5)] + hs, [LIGO_LAB] + ls_, frameon=False,
                   loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.07), handlelength=1.6)
        for ax, t in ((a1, '(a)'), (a2, '(b)'), (a3, '(c)')):
            up = t != '(a)'                 # (b), (c): lines fill the lower right
            left = t == '(b)'
            ax.text(0.03 if left else 0.97, 0.95 if up else 0.05, t, transform=ax.transAxes,
                    ha='left' if left else 'right', va='top' if up else 'bottom', fontsize=8)
        for ax in (a1, a2, a3):
            ax.set_box_aspect(1)            # square panels
        fig.tight_layout(w_pad=1.0)
        os.makedirs(FIG, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(f'{FIG}/cdm_nfw_fisher.{ext}', dpi=300, bbox_inches='tight')
    print(f'wrote {FIG}/cdm_nfw_fisher.png')
    return fig


if __name__ == '__main__':
    make()
