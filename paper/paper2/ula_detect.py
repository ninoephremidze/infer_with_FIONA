"""Paper II, Fig. ula_detect.
ULA (soliton + NFW envelope, Laroche+22) halo detectability at the middle lens redshift, from
data/paper/ula_detect/final_*.npz (scripts/9_ula/ula_final.py and post_bext.py, see scripts/9_ula/README.md:
FIONA where both quadrature schedules agree, bGO where it is validated, decision-only ranges otherwise).
(a) LIGO BBH 30+30, (b) LISA SMBHB 1e6+1e6: largest intrinsic-refit Delta chi^2 over b = 0.3-3 xi_0 vs M200, one colour per m_a.
    Values from FIONA or bGO (not distinguished in the plot), geometric mean of the two schedules where they differ
    but agree on the detection. LISA m_a >= 1e-17 eV are within 14% of CDM and not drawn. Curves start at the smallest M200 with a Laroche+22 core-halo solution (q >= 0.5; tick marks).
    Grey dashed: CDM (TNFW) halo of the same M200. Dotted: 3 sigma LRT threshold.
(c) one-z_L optical-depth estimate vs m_a (Schive+16 mass-function suppression), CDM as dashed lines; up-carets: lower
    limit (b_max at the 10 xi_0 edge of the grid for the heaviest halos, or detected cells inside b_max from bGO, which
    underestimates b_max near the radial caustic by 5-50% against FIONA).
Writes outputs/figures/paper/ula_detect.{png,pdf}."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from infer_with_fiona import paths
D = str(paths.DATA_DIR / 'paper' / 'ula_detect')     # final_<NAME>_<m_a>[_bext].npz
OUT = str(paths.FIGURES_DIR / 'paper' / 'ula_detect')
PUB = {'font.size': 7, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
       'xtick.top': True, 'ytick.right': True}
MAS = ['1e-20', '1e-19', '1e-18', '1e-17', '1e-16', '1e-15', '1e-14']
PASTEL = ['#6a5a9e', '#8a7fc8', '#6fa3d2', '#67b8b0', '#8ccb8c', '#e4bb6a', '#e58f7c']   # soft indigo -> coral
COL = dict(zip(MAS, PASTEL))
SRC = [('BBH_30', r'LIGO, $30+30\,M_\odot$', '#404040'), ('SMBHB_1e6', r'LISA, $10^6+10^6\,M_\odot$', '#c2185b')]
THR = 16.3
M_TAU_MAX = 3.2e10                                    # tau cut (ula_final.py); cells above it do not enter tau
YLO, YHI = 1e-4, 1e5
def _final(n, ma):                                    # b_max beyond 10 xi_0 where computed (post_bext.py)
    p = f'{D}/final_{n}_{ma}_bext.npz'
    return p if os.path.exists(p) else f'{D}/final_{n}_{ma}.npz'




def make():
    """Compute and draw the figure, write it to outputs/figures/paper/, and return the matplotlib figure."""
    F = {(n, ma): dict(np.load(_final(n, ma))) for n, _, _ in SRC for ma in MAS
         if os.path.exists(f'{D}/final_{n}_{ma}.npz')}
    MISSING = [k for k in ((n, ma) for n, _, _ in SRC for ma in MAS) if k not in F]

    with plt.rc_context(PUB):
        fig, ax4 = plt.subplots(1, 4, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 0.22, 1], wspace=0.14))
        ax4[2].axis('off')                                  # spacer: (a) and (b) touch, (c) stands apart
        axs = [ax4[0], ax4[1], ax4[3]]
        axs[1].sharey(axs[0])
        def bmaxval(R, pre):
            """largest Delta chi^2 over b = 0.3-3 xi_0 (FIONA/bGO value; geometric mean of the schedule range where the
            two schedules differ), and whether that maximum comes from a bGO cell."""
            bx = R['b_xi0']; kb = (bx >= 0.299) & (bx <= 3.001)
            lo, hi, s = R[pre + '__lo'][:, kb], R[pre + '__hi'][:, kb], R[pre + '__src'][:, kb]
            v = np.where(np.isin(s, ['F', 'G']), lo, np.where(np.isin(s, ['D', 'U']), np.sqrt(np.abs(lo * hi)), np.nan))
            ok = np.isfinite(v).all(1)
            with np.errstate(all='ignore'):
                m = np.where(ok, np.nanmax(np.where(np.isfinite(v), v, -np.inf), 1), np.nan)
                g = ok & (s[np.arange(len(v)), np.argmax(np.where(np.isfinite(v), v, -np.inf), 1)] == 'G')
            return m, g
        for ax, (n, lab, _) in zip(axs[:2], SRC):
            for ma in MAS:
                if (n, ma) not in F:
                    continue
                if n.startswith('SMBHB') and float(ma) >= 1e-17:   # within 14% of CDM: drawn as the CDM line
                    continue
                R = F[(n, ma)]
                M = R['M200']
                m, g = bmaxval(R, 'ula')
                cl = lambda v: np.clip(v, YLO * 1.01, None)
                ok = np.isfinite(m)
                ax.plot(M[ok], cl(m[ok]), color=COL[ma], lw=1.3)
                i0 = np.argmax(R['exists'])
                ax.plot([M[i0]] * 2, [YLO * 1.1, YLO * 3], color=COL[ma], lw=1.2)
            R = F[(n, MAS[-1])]
            m, _ = bmaxval(R, 'nfw')
            ok = np.isfinite(m)
            ax.plot(R['M200'][ok], m[ok], color='0.45', lw=1.5, ls='--')
            if n.startswith('SMBHB'):
                ax.text(6e7, 1.5e-3, 'CDM and\n' + r'$m_a\geq10^{-17}$ eV', color='0.35', fontsize=6.5, ha='left')
            ax.axhline(THR, color='k', lw=0.7, ls=':')
            ax.set(xscale='log', yscale='log', ylim=(YLO, YHI), xlabel=r'$M_{200}$ [$M_\odot$]', title=lab)
            ax.set_xlim(R['M200'].min(), R['M200'].max())
        axs[0].set_ylabel(r'max $\Delta\chi^2$, $0.3\,\xi_0\leq b\leq 3\,\xi_0$')
        ax = axs[2]
        x = np.array([float(m) for m in MAS])
        for n, lab, col in SRC:
            t = np.array([F[(n, ma)]['ula__tau'][0] if (n, ma) in F else np.nan for ma in MAS])
            ax.plot(x, np.where(t > 0, t, np.nan), 'o-', color=col, ms=3.5, lw=1.2)
            z = t <= 0                                   # nan (missing) -> not drawn
            ax.plot(x[z], np.full(z.sum(), 2e-14), 'v', color=col, ms=3.5, mfc='white')
            def bgo_det(R):
                bm, src, bx = R['ula__bmax'][0], R['ula__src'], R['b_xi0']
                return any(bm[i] > 0 and R['M200'][i] <= M_TAU_MAX and ((src[i] == 'G') & (bx <= bm[i])).any()
                           for i in range(len(bm)))
            capped = np.array([(n, ma) in F and (((F[(n, ma)]['ula__flag'] == 1) & (F[(n, ma)]['M200'] <= M_TAU_MAX)).any()
                                                 or bgo_det(F[(n, ma)]))
                               for ma in MAS]) & (t > 0)
            if n.startswith('SMBHB'):                          # grid-edge rows carry < 3% of LISA tau (post_bext.py)
                capped[:] = False
            ax.plot(x[capped], t[capped] * 1.9, '^', color=col, ms=2.5)
            tc = F[(n, MAS[-1])]['nfw__tau'][0]
            if tc > 0:
                ax.axhline(tc, color=col, lw=0.8, ls='--')
        ax.set(xscale='log', yscale='log', ylim=(1e-14, 1e-1), xlabel=r'$m_a$ [eV]', ylabel=r'$\tau$ (one-$z_L$ estimate)')
        for a, s in zip(axs, 'abc'):
            a.text(0.04, 0.93, f'({s})', transform=a.transAxes, fontsize=8)
        hs = [Line2D([], [], color=COL[m], lw=1.3) for m in MAS]
        labs = [rf'$m_a=10^{{{int(np.log10(float(m)))}}}$ eV' for m in MAS]
        hs += [Line2D([], [], alpha=0)]; labs += ['']        # blank: legend columns pair CDM/3sigma and LIGO/LISA
        hs += [Line2D([], [], color='0.45', ls='--', lw=1.5), Line2D([], [], color='k', ls=':', lw=0.7)]
        labs += ['CDM (NFW) halo', r'$3\sigma$ (LRT)']
        hs += [Line2D([], [], color=c, marker='o', ms=3.5) for _, _, c in SRC]
        labs += ['LIGO (c)', 'LISA (c); dashed: CDM']
        fig.legend(hs, labs, frameon=False, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.08), handlelength=1.8)
        axs[1].tick_params(labelleft=False)
        for a in axs:
            a.set_box_aspect(1)                              # square panels
        axs[0].set_yticks([1e-4, 1e-2, 1, 1e2, 1e4])
        axs[0].yaxis.set_minor_locator(matplotlib.ticker.LogLocator(numticks=20, subs='all'))
        axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axs[0].set_xticks([1e2, 1e4, 1e6, 1e8, 1e10]); axs[1].set_xticks([1e4, 1e6, 1e8, 1e10, 1e12])
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
    print('wrote', OUT + '.png', '| missing:', MISSING)
    return fig


if __name__ == '__main__':
    make()
