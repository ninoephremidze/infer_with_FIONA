"""Paper II, Fig. ula_soliton_ma_density: posterior of the axion mass from the ULA soliton lens of the LIGO benchmark
(M_Lz = 1000 Msun, r_s^ULA = 0.5, y = 0.3).

The r_s^ULA posterior is smoothed with a reflected Gaussian KDE on the prior range [0.01, 1] and mapped to m_a at the
median M_Lz and median lens redshift (top axis: r_s^ULA). Shaded: m_a below the Bayesian 95% lower limit, from the
per-sample conversion (M_Lz, r_s^ULA, z_L) -> m_a with z_L drawn from P(z_L). Dotted: the flat r_s^ULA prior.

Input (committed): results/posteriors/fiona/ULA_glworia_repro_mlz1000_rs0.5_y0.3_..._0.npz
Writes outputs/figures/paper/ula_soliton_ma_density.{png,pdf}.

Port of the cells of the scratch notebook 0-ula_resolvable_pe.ipynb up to this figure (run by relabel.py "pe" with
the r_s -> r_s^ULA relabel), with the scratch ma_soliton.py inlined below. The random draws (z_L, KDE subsample)
follow the notebook's order, so the figure reproduces exactly.

m_a conversion: ma_soliton.py, not infer_with_fiona.dm_conversions.m_a_soliton. Both implement paper Eqs. (msol),
(msol_lens) with the 2026-12-04 (1+z_L) fix, but they are not numerically identical: they differ by 3e-5 to 2e-3
relative (2.2e8 vs 11.59 x 1.9e-2 x 1e9 in M_sol r_c, G/c^2 rounding, colossus with z_S = 0.10828 vs quad with
z_S = 0.10804), and dm_conversions takes a scalar z_L only, while the figure draws one z_L per sample.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from colossus.cosmology import cosmology

from _posteriors import FIG, load

trapz = getattr(np, 'trapezoid', None) or np.trapz

# ── ma_soliton.py: axion mass of a soliton lens, (M_Lz, r_s, z_L) -> m_a ─────────────────────────────────────────
# Schive+14 soliton rho = rho_c / [1 + 0.091 (r/r_c)^2]^8, rho_c = 1.9e-2 m22^-2 (r_c/kpc)^-4 Msun/pc^3 (physical),
# total mass M_sol = 11.59 rho_c r_c^3 = 2.20e8 m22^-2 (r_c/kpc)^-1 Msun. From the lens: xi_0^2 = 4 G M_Lz d_eff / c^2,
# r_c = sqrt(0.091) r_s xi_0, M_sol = [M_Lz/(1+z_L)] / [1 - (1 + r_s^-2)^-6.5].
# Lens redshift: P(z_L) ~ d_eff (1+z_L)^2 / H(z_L) (cross section times path length, fixed comoving abundance).
cosmo = cosmology.setCosmology('flat70', {'flat': True, 'H0': 70.0, 'Om0': 0.3, 'Ob0': 0.0486, 'sigma8': 0.8159,
                                          'ns': 0.9667})
G_C2_PC = 4.785e-14                      # G / c^2 in pc / Msun
ZS = 0.10828                             # benchmark source, d_L = 500 Mpc
K_MASS = 11.59 * 1.9e-2 * 1e9            # M_sol = K_MASS / (m22^2 r_c[kpc]), physical r_c


def _chi(z):
    return cosmo.comovingDistance(0.0, z) / cosmo.h * 1e6          # pc


_ZG = np.linspace(1e-4, ZS - 1e-4, 2000)
_CHI_S = _chi(ZS)
# d_eff = D_L D_LS / [(1+z_L) D_S] = chi_L (chi_S - chi_L) / [chi_S (1+z_L)^2] (flat)
_DEFF = _chi(_ZG) * (_CHI_S - _chi(_ZG)) / _CHI_S / (1 + _ZG) ** 2
_PZ = _DEFF * (1 + _ZG) ** 2 / cosmo.Hz(_ZG)
_CDF = np.cumsum(_PZ); _CDF /= _CDF[-1]


def draw_zl(n, rng):
    return np.interp(rng.random(n), _CDF, _ZG)


def deff(zl):
    return np.interp(zl, _ZG, _DEFF)


def m_a(mlz, rs, zl):
    """Axion mass [eV] of a soliton lens."""
    xi0 = np.sqrt(4 * G_C2_PC * mlz * deff(zl))
    rc_kpc = np.sqrt(0.091) * rs * xi0 / 1e3
    msol = mlz / (1 + zl) / (1 - (1 + rs ** -2.0) ** -6.5)
    return 1e-22 * np.sqrt(K_MASS / (msol * rc_kpc))


# ── figure ────────────────────────────────────────────────────────────────────────────────────────────────────────
PUB = {'font.size': 8, 'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
       'xtick.top': True, 'ytick.right': True}
COL = '#5b2a86'


def make():
    """Compute and draw the figure, write it to outputs/figures/paper/, and return the matplotlib figure."""
    m, rs = 1000, 0.5
    s, _ = load('ULA', rs, mlz=m)

    # marginal likelihood of r_s (flat prior): reflected KDE on [LO, HI], and the Bayesian 95% lower limit on m_a
    rng = np.random.default_rng(11)
    LO, HI, BW = 0.01, 1.0, 0.04
    r = np.linspace(LO, HI, 400)
    x = s['lp']
    kde = sum(np.exp(-0.5 * ((r[:, None] - xx[None, :]) / BW) ** 2).sum(1) for xx in (x, 2 * LO - x, 2 * HI - x))
    Lr = kde / kde.max()
    idx = rng.integers(0, len(x), 4000); zl = draw_zl(len(idx), rng)      # (draws kept to follow the notebook's order)
    bayes = np.log10(np.percentile(m_a(s['MLz'], x, draw_zl(len(x), rng)), 5))

    dens = Lr / trapz(Lr, r)                                      # posterior density of r_s (normalized on the prior range)
    prior = 1.0 / (HI - LO)
    mlz_med, zl_med = np.median(s['MLz']), np.median(draw_zl(200000, rng))
    rg = np.linspace(LO, HI, 2000); mg = m_a(mlz_med, rg, zl_med)        # decreasing in r_s

    dens_g = np.interp(rg, r, dens)
    jac = np.abs(np.gradient(rg, mg / 1e-17))                  # |dr_s/dm_a|, m_a in 1e-17 eV
    mx = mg / 1e-17
    pm, prm = dens_g * jac, prior * jac
    m_lim = 10 ** bayes / 1e-17; m_tru = m_a(mlz_med, rs, zl_med) / 1e-17
    X0, X1 = mx.min(), 2.5
    print(f'Bayesian 95% lower limit m_a > {10 ** bayes:.3e} eV; injected (median M_Lz, z_L) {m_tru * 1e-17:.3e} eV; '
          f'top axis at M_Lz = {mlz_med:.0f}, z_L = {zl_med:.3f}')
    with plt.rc_context(PUB):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        top_y = 1.15 * pm.max()
        ax.axvspan(X0, m_lim, color='0.85', lw=0, zorder=0, label='excluded (95%)')
        ax.plot(mx, pm, color=COL, lw=1.4, label='posterior')
        ax.plot(mx, prm, color='0.4', ls=':', lw=1.0, label='prior')
        ax.axvline(m_tru, color='k', ls='--', lw=0.9, label='injected')
        ax.set(xlim=(X0, X1), ylim=(0, top_y), xlabel=r'$m_a\,[10^{-17}\,{\rm eV}]$', ylabel=r'$p(m_a)$')
        ax.legend(frameon=False, loc='upper right')
        top = ax.twiny(); top.set_xlim(ax.get_xlim())
        RT = [0.8, 0.5, 0.3, 0.2, 0.1]
        top.set_xticks([m_a(mlz_med, t, zl_med) / 1e-17 for t in RT]); top.set_xticklabels([f'{t:g}' for t in RT])
        top.set_xlabel(r'soliton size $r_s^{\rm ULA}$'); top.tick_params(direction='in')
        ax.tick_params(top=False)
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(FIG / f'ula_soliton_ma_density.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    print('wrote', FIG / 'ula_soliton_ma_density.png')
    return fig


if __name__ == '__main__':
    make()
