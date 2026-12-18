"""Paper II, Fig. ula_probes_lisa: excluded and measurable ranges of the ultralight-axion mass.

Top rows: one bar per LISA binary (z_S = 3) over the axion masses it can measure, where a soliton lens at y = 0.3,
halfway to the source, is resolved, r_s > 2 sigma(r_s), for r_s = 0.05-1.5 and the M_Lz grid of the Fisher run,
labelled with the median Fisher error sigma(m_a)/m_a over these lenses. Hatched: the LIGO 95% lower limit from the
inference with the soliton lens (M_Lz = 1000 Msun, r_s = 0.5, y = 0.3), computed from the shipped posterior as in
ula_soliton_ma_density.py and rounded to the two digits quoted in the paper (8.8e-18 eV). Filled: published bounds.

Inputs (committed):
  data/paper/ula_lisa_fisher/fisher_soliton_LISA_mbbh{1e4,1e5,1e6,1e7}.npz   (scripts/9_ula/fisher_soliton_lisa.py)
  data/external_bounds/AxionLimits/BlackHoleSpins_noSI.txt
  results/posteriors/fiona/ULA_glworia_repro_mlz1000_rs0.5_y0.3_..._0.npz    (LIGO bound)
Writes outputs/figures/paper/ula_probes_lisa.png.
"""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from infer_with_fiona import paths
from infer_with_fiona import dm_conversions as D
from infer_with_fiona.fisher.utils import _comoving_distance_m

HERE = paths.DATA_DIR / 'paper' / 'ula_lisa_fisher'
EXT = paths.DATA_DIR / 'external_bounds'
FIG = paths.FIGURES_DIR / 'paper'
zS = 3.0; chiS = _comoving_distance_m(zS)
zL = brentq(lambda z: _comoving_distance_m(z) - 0.5 * chiS, 1e-3, zS)
ma = lambda rs, M: float(D.m_a_soliton(rs, M, zL, zS))
MB = ['1e4', '1e5', '1e6', '1e7']
LAB = {m: rf'$10^{m[-1]}+10^{m[-1]}\,M_\odot$' for m in MB}
COL = {'1e4': '#7b3294', '1e5': '#2c7fb8', '1e6': '#1b9e77', '1e7': '#d95f02'}


def ligo_ma_limit():
    """Bayesian 95% lower limit on m_a [eV] from the LIGO soliton-lens posterior (M_Lz = 1000, r_s = 0.5), with z_L
    drawn from P(z_L). Same samples, random sequence and conversion as ula_soliton_ma_density.py (paper Eqs. msol,
    msol_lens). Falls back to the paper's value if the posterior is not available."""
    try:
        from colossus.cosmology import cosmology
        from _posteriors import load
        s, _ = load('ULA', 0.5, mlz=1000)
    except (ImportError, FileNotFoundError, OSError) as e:
        print(f'LIGO posterior not available ({e}); using the paper value 8.8e-18 eV')
        return 8.8e-18
    cosmo = cosmology.setCosmology('flat70', {'flat': True, 'H0': 70.0, 'Om0': 0.3, 'Ob0': 0.0486, 'sigma8': 0.8159,
                                              'ns': 0.9667})
    G_C2_PC, ZS, K_MASS = 4.785e-14, 0.10828, 11.59 * 1.9e-2 * 1e9   # G/c^2 [pc/Msun], d_L = 500 Mpc, M_sol r_c m22^2
    chi = lambda z: cosmo.comovingDistance(0.0, z) / cosmo.h * 1e6
    zg = np.linspace(1e-4, ZS - 1e-4, 2000)
    deff = chi(zg) * (chi(ZS) - chi(zg)) / chi(ZS) / (1 + zg) ** 2
    cdf = np.cumsum(deff * (1 + zg) ** 2 / cosmo.Hz(zg)); cdf /= cdf[-1]
    draw_zl = lambda n, rng: np.interp(rng.random(n), cdf, zg)

    def m_a(mlz, rs, zl):
        rc_kpc = np.sqrt(0.091) * rs * np.sqrt(4 * G_C2_PC * mlz * np.interp(zl, zg, deff)) / 1e3
        msol = mlz / (1 + zl) / (1 - (1 + rs ** -2.0) ** -6.5)
        return 1e-22 * np.sqrt(K_MASS / (msol * rc_kpc))
    rng = np.random.default_rng(11)
    x = s['lp']
    rng.integers(0, len(x), 4000); draw_zl(4000, rng)          # draws of the KDE step, kept for the same sequence
    lim = float(np.percentile(m_a(s['MLz'], x, draw_zl(len(x), rng)), 5))
    print(f'LIGO 95% lower limit m_a > {lim:.4g} eV (paper: 8.8e-18)')
    return float(f'{lim:.2g}')




def make():
    """Compute and draw the figure, write it to outputs/figures/paper/, and return the matplotlib figure."""
    M_LIGO = ligo_ma_limit()

    R = {}
    for mb in MB:
        G = np.load(HERE / f'fisher_soliton_LISA_mbbh{mb}.npz')
        MS, RS, YS = G['M_Lz'], G['r_s'], G['y']; k = list(YS).index(0.3)
        rows = []
        for j, rs in enumerate(RS):
            for i, M in enumerate(MS):
                C = G['cov'][i, j, k]
                g = np.array([np.log(ma(rs, M * 1.001) / ma(rs, M / 1.001)) / (2 * np.log(1.001)), 0.0,
                              np.log(ma(rs * 1.001, M) / ma(rs / 1.001, M)) / (rs * (1.001 - 1 / 1.001))])
                s = float(np.sqrt(g @ C @ g)); srs = float(np.sqrt(C[2, 2]))
                if np.isfinite(srs) and rs > 2 * srs:
                    rows.append((M, rs, ma(rs, M), s))
        R[mb] = (np.array(rows), float(G['snr_unlensed']))
        r = R[mb][0]
        print(f'{mb}: rho {R[mb][1]:.0f}, resolved m_a {r[:,2].min():.2g}-{r[:,2].max():.2g} eV, '
              f'sigma(ln m_a) median {np.median(r[:,3]):.3f} range {r[:,3].min():.4f}-{r[:,3].max():.2f}')

    XMIN, XMAX = 1e-27, 1e-10
    sr = np.loadtxt(EXT / 'AxionLimits' / 'BlackHoleSpins_noSI.txt')
    SR = [(sr[i, 0], sr[i + 2, 0]) for i in range(0, len(sr), 4)]
    ROWS = []   # (label, intervals, colour, style, note)
    for mb in MB[::-1]:
        r, rho = R[mb]
        ROWS.append((f'LISA {LAB[mb]} (this work)', [(r[:, 2].min(), r[:, 2].max())], COL[mb], 'meas',
                     rf'$\sigma(m_a)/m_a\approx{100*np.median(r[:,3]):.1f}\%$'))
    ROWS.append(('LIGO, soliton lens (this work)', [(XMIN, M_LIGO)], 'k', 'hatch', r'$M_{Lz}=1000\,M_\odot$'))
    for lab, m, col in [('ultra-faint dwarfs (Dalal & Kravtsov 22)', 3e-19, 'tab:red'),
                        (r'Lyman-$\alpha$ forest (Rogers & Peiris 21)', 2e-20, 'tab:orange'),
                        ('Milky Way satellites (Nadler+21)', 2.9e-21, 'tab:green'),
                        ('CMB + galaxy clustering (Hlozek+15)', 10 ** -25.5, 'tab:purple')]:
        ROWS.append((lab, [(1e-32 if 'CMB' in lab else XMIN, m)], col, 'fill', ''))
    ROWS.append(('black-hole superradiance (Stott 20)', SR, '0.45', 'fill', ''))
    with plt.rc_context({'font.size': 9, 'axes.labelsize': 10, 'xtick.direction': 'in', 'xtick.top': True}):
        fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(ROWS) + 0.9))
        for i, (lab, iv, col, sty, note) in enumerate(ROWS):
            y = len(ROWS) - 1 - i
            for lo, hi in iv:
                lo, hi = max(lo, XMIN), min(hi, XMAX)
                if sty == 'fill':
                    ax.add_patch(plt.Rectangle((lo, y - 0.3), hi - lo, 0.6, color=col, alpha=0.45, lw=0))
                elif sty == 'hatch':
                    ax.add_patch(plt.Rectangle((lo, y - 0.3), hi - lo, 0.6, facecolor='none', edgecolor=col, hatch='////', lw=0))
                else:   # measured range: solid outlined bar
                    ax.add_patch(plt.Rectangle((lo, y - 0.22), hi - lo, 0.44, facecolor=col, edgecolor=col, alpha=0.8, lw=0.8))
                if len(iv) == 1 and sty != 'meas':
                    ax.plot([hi, hi], [y - 0.36, y + 0.36], color=col, lw=2)
            if note:
                ax.text(iv[-1][1] * 3, y, note, va='center', fontsize=6.5, color=col)
        ax.axhline(len(ROWS) - 4.5, color='0.7', lw=0.6)
        ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([r[0] for r in ROWS[::-1]], fontsize=8)
        ax.set(xscale='log', xlim=(XMIN, XMAX), ylim=(-0.6, len(ROWS) - 0.4), xlabel=r'$m_a$ [eV]')
        ax.tick_params(axis='y', length=0); ax.grid(alpha=0.25, axis='x', which='major')
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / 'ula_probes_lisa.png', dpi=300, bbox_inches='tight')
    print('wrote', FIG / 'ula_probes_lisa.png')
    return fig


if __name__ == '__main__':
    make()
