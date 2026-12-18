"""Paper figure: core-collapsed SIDM halos (G26 profile on the Diemer & Joyce c-M relation), the analogue of
scripts/6_cdm_halos/plot_cdm_halos.py (Fig. cdm_nfw). Inputs: data/sidm_collapse/post_collapse_<NAME>_xi<XI>.npz
(post_collapse.py). Writes outputs/figures/sidm_collapse_detect.{png,pdf} (copy to prd_draft/figs/).

Every curve is for a halo halfway to the source (comoving); xi_core = 0 solid, xi_core = 1 dashed.
(a) Delta chi^2 (collapsed vs unlensed, intrinsic parameters refit) vs M200 at b = xi_0 = max(R_E, r_F); band:
    min-max over b = 0.3-3 xi_0 (xi_core = 0; Delta chi^2 is not monotonic in b where R_E ~ 1-10 r_F); dotted: the
    same halo uncollapsed (TNFW, fixed intrinsic parameters); dashed lines: the likelihood-ratio thresholds for four
    lens parameters, 16.3 (3 sigma) and 34.6 (5 sigma).
(b) Largest detectable impact parameter b_max / xi_0, likelihood ratio 3 sigma.
(c) sigma(xi_core) at b = xi_0, all lens and intrinsic parameters marginalized, for halos detected at 3 sigma;
    dashed line: the width of the uniform prior, 1/sqrt(12).
Only points converged between the two FIONA quadrature schedules are drawn.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from infer_with_fiona import paths
D = str(paths.DATA_DIR / 'sidm_collapse')
FIG = str(paths.FIGURES_DIR)
OUT = os.environ.get('OUT_NAME', 'sidm_collapse_detect')
PUB = {'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7, 'xtick.direction': 'in',
       'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True}
SRC = [('BBH_30', r'LIGO, $30+30\,M_\odot$ ($\varrho=32$)', '0.25'),          # as Fig. cdm_nfw
       ('SMBHB_1e4', r'LISA, $10^4+10^4\,M_\odot$ ($\varrho=51$)', 'tab:blue'),
       ('SMBHB_1e5', r'LISA, $10^5+10^5\,M_\odot$ ($\varrho=301$)', 'tab:green'),
       ('SMBHB_1e6', r'LISA, $10^6+10^6\,M_\odot$ ($\varrho=1041$)', 'tab:cyan'),
       ('SMBHB_1e7', r'LISA, $10^7+10^7\,M_\odot$ ($\varrho=158$)', 'navy')]
LS = {0: '-', 1: '--'}
SIG_PRIOR = 1 / np.sqrt(12)


def fit(ax, pad=0.08):
    """Axis ranges from the plotted data (log padding), ignoring lines labelled '_thr'."""
    xs, ys = [], []
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if ok.sum() and ln.get_label() != '_thr':
            xs += list(x[ok]); ys += list(y[ok])
    if xs:
        p = lambda lo, hi: (lo / (hi / lo) ** pad, hi * (hi / lo) ** pad)
        ax.set_xlim(*p(min(xs), max(xs))); ax.set_ylim(*p(min(ys), max(ys)))


with plt.rc_context(PUB):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.4))
    used, thr = [], None
    for name, lab, col in SRC:
        have = False
        for xi in (0, 1):
            fn = f'{D}/post_collapse_{name}_xi{xi}.npz'
            if not os.path.exists(fn):
                print('missing', fn); continue
            P = np.load(fn)
            have = True
            thr = (float(P['det_3sig__thr']), float(P['det_5sig__thr']))
            M, b = P['M200'], list(np.round(P['b_xi0'], 3))
            iz = len(P['z_L']) // 2                                         # halfway (XFRAC = 0.5)
            k1, k0, k3 = b.index(1.0), b.index(0.3), b.index(3.0)
            dd = np.where(P['conv_det'][iz], P['d_det'][iz], np.nan)
            if xi == 0:                                                     # band: min-max over b = 0.3-3 xi_0
                kb = [q for q, bb in enumerate(b) if 0.3 <= bb <= 3.0]
                with np.errstate(all='ignore'):
                    a1.fill_between(M, np.nanmin(dd[:, kb], 1), np.nanmax(dd[:, kb], 1), color=col, alpha=0.18,
                                    lw=0)
                ref = np.where(P['conv_det'][iz, :, k1], P['dchi2_ref_fixed'][iz, :, k1], np.nan)
                a1.plot(M, ref, color=col, lw=0.9, ls=':', alpha=0.8)
            a1.plot(M, dd[:, k1], color=col, lw=1.5, ls=LS[xi])
            bm = P['det_3sig__b_max'][iz].astype(float)
            fl = P['det_3sig__flag'][iz]
            a2.plot(M, np.where((fl == 9) | (bm <= 0), np.nan, bm), color=col, lw=1.5, ls=LS[xi])
            s = np.where(P['conv_sig'][iz, :, k1], P['sig'][iz, :, k1, 0, 3], np.nan)
            det = dd[:, k1] >= thr[0]
            a3.plot(M, np.where(det, s, np.nan), color=col, lw=1.5, ls=LS[xi], marker='o', ms=2.0)   # detected only
        if have:
            used.append((lab, col))
    if thr is not None:
        for t, tl in zip(thr, (r'$3\sigma$', r'$5\sigma$')):
            a1.axhline(t, color='k', lw=0.7, ls='--', label='_thr')
            a1.text(1.5e2, t / 1.4 if tl == r'$3\sigma$' else t * 1.4, tl, fontsize=6.5,
                    va='top' if tl == r'$3\sigma$' else 'bottom')
    a1.set(xscale='log', yscale='log', xlim=(1e2, 1e12), ylim=(1e-8, 1e6), xlabel=r'$M_{200}\ [M_\odot]$',
           ylabel=r'$\Delta\chi^2$')
    a1.set_xticks([1e3, 1e6, 1e9, 1e12])
    a2.set(xscale='log', yscale='log', xlabel=r'$M_{200}\ [M_\odot]$', ylabel=r'$b_{\max}/\xi_0$')
    a3.axhline(SIG_PRIOR, color='k', lw=0.7, ls='--', label='_thr')
    a3.set(xscale='log', yscale='log', xlabel=r'$M_{200}\ [M_\odot]$', ylabel=r'$\sigma(\xi_{\rm core})$')
    fit(a2); fit(a3)
    lo = min(a2.get_xlim()[0], a3.get_xlim()[0]); hi = max(a2.get_xlim()[1], a3.get_xlim()[1])
    a2.set_xlim(lo, hi); a3.set_xlim(lo, hi)
    a3.set_ylim(0.1, 30)
    a3.text(0.03, SIG_PRIOR * 1.15, 'prior width', transform=a3.get_yaxis_transform(), fontsize=6, va='bottom')
    hs = [Line2D([], [], color=c, lw=1.8) for _, c in used]
    hs += [Line2D([], [], color='k', lw=1.5, ls='-'), Line2D([], [], color='k', lw=1.5, ls='--'),
           Line2D([], [], color='k', lw=0.9, ls=':')]
    labs = [l for l, _ in used] + [r'$\xi_{\rm core}=0$', r'$\xi_{\rm core}=1$', 'uncollapsed']
    fig.legend(hs, labs, frameon=False, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.2), handlelength=1.6)
    for ax, t in ((a1, '(a)'), (a2, '(b)'), (a3, '(c)')):
        ax.text(0.97, 0.95 if t == '(c)' else 0.05, t, transform=ax.transAxes, ha='right',
                va='top' if t == '(c)' else 'bottom', fontsize=8)
    fig.tight_layout(w_pad=1.0)
    os.makedirs(FIG, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{FIG}/{OUT}.{ext}', dpi=300, bbox_inches='tight')
print(f'wrote {FIG}/{OUT}.png')
