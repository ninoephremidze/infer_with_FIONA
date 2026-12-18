"""Conditional lower bound on sigma/m from the collapsed-SIDM LIGO mass scan (Paper II, Sec. sidm_collapse and
Conclusions: sigma/m >~ 90-180 cm^2/g at <v> ~ 0.4-1 km/s for M_Lz = 30-1000 Msun). If the lens is a G26 collapsed
field halo, it has collapsed within its age, so sigma/m >= sigma_c of its halo.

For every posterior sample (M_Lz, xi_core) of a scan run, (z_L, delta = log10 c/c_DJ19) is drawn from
    P(z_L, delta | M_Lz, xi) ~ d_eff (1+z_L)^2 / H(z_L) * dn/dlnM200 / (d ln M_Lz / d ln M200) * N(delta; 0, 0.2 dex),
the paper's lens-redshift distribution (Eq. pzL: xi_0^2 ~ M_Lz d_eff, (1+z)^2/H, |dM_Lz/dM200|^-1 dn/dM200) with the
G26 collapsed-halo mapping M_Lz(M200, c, z_L, xi) of halo_grid.py (Einstein-radius table
data/paper/populations/halo_map.npz) and the concentration scatter. Each draw gives M200, sigma_c = 200/(k t_age)
(G26 collapse time, t_age = 9 Gyr) and <v> = (4/sqrt(pi)) 0.64 V_max. The 95% lower limit is the 5th percentile of
sigma_c: for smaller sigma/m the lens is collapsed with probability < 5%.

Ported from claude_scratch_tools/sidm_collapse_bounds/lower_bound.py (2026-11-26), with the same random seed and draw
order. It reads the shipped equal-weight posteriors results/posteriors/fiona/SIDM_glworia_repro_mlz{30,100,300,1000}_
xi{0,1}_..._0.npz instead of the bilby result.json files (same samples, same order).

  python scripts/7_sidm_collapse/lower_bound.py              prints the table (about a minute on a login node)
  python scripts/7_sidm_collapse/lower_bound.py --save       also writes $LOWER_BOUND_OUT
                                                             (default outputs/sidm_collapse/lower_bound.npz)
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '8_populations'))
import halo_grid as HG                                                     # noqa: E402
from infer_with_fiona import paths, posteriors as P, sidm_collapse as SC   # noqa: E402

T_AGE = 9.0                         # Gyr, the paper's t_age at z_L ~ 0.05
SEED = 42
MASSES = (30, 100, 300, 1000)
TAIL = 'y0.3_high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal_0'


def label(m, xi):
    return f'SIDM_glworia_repro_mlz{m}_xi{xi}_{TAIL}'


class Drawer:
    """The (z_L, delta) tables of halo_grid.build at the LIGO source redshift, and the per-sample draw."""

    def __init__(self, t_age=T_AGE, seed=SEED):
        zl0, zs = SC.ligo_redshifts()
        self.G = HG.build(zs, t_age)
        self.rng = np.random.default_rng(seed)
        G = self.G
        self.prior_d = np.exp(-0.5 * (G['delta'] / HG.SIG_C) ** 2)
        self.zw = G['deff'] * (1 + G['zl']) ** 2 / G['Hz']

    def draw(self, mlz, xi):
        """M200, sigma_c, <v>, z_L, delta for each posterior sample (M_Lz, xi_core)."""
        G, rng = self.G, self.rng
        nx, nz, nd, nm = G['lnMLz'].shape
        lnM = G['lnM']
        q = np.abs(G['xi'][None, :] - xi[:, None]).argmin(1)                # nearest tabulated xi_core
        res = {k: np.full(len(mlz), np.nan) for k in ('M200', 'sc', 'v', 'zl', 'delta')}
        for qq in np.unique(q):
            sel = np.where(q == qq)[0]
            lm = np.log(mlz[sel])
            W = np.zeros((len(sel), nz, nd)); LM = np.full((len(sel), nz, nd), np.nan)
            for i in range(nz):
                for j in range(nd):
                    g = G['lnMLz'][qq, i, j]
                    ok = np.isfinite(g)
                    if ok.sum() < 3 or np.any(np.diff(g[ok]) <= 0):
                        continue
                    x = np.interp(lm, g[ok], lnM[ok], left=np.nan, right=np.nan)
                    s = np.interp(x, lnM, G['slope'][qq, i, j])
                    n = np.exp(np.interp(x, lnM, np.log(G['dndlnM'][i])))
                    LM[:, i, j] = x
                    W[:, i, j] = np.nan_to_num(self.zw[i] * self.prior_d[j] * n / s)
            W = W.reshape(len(sel), -1); W /= W.sum(1, keepdims=True)
            cell = np.array([rng.choice(W.shape[1], p=w) for w in W])
            i, j = np.unravel_index(cell, (nz, nd))
            x = LM.reshape(len(sel), -1)[np.arange(len(sel)), cell]
            res['M200'][sel] = np.exp(x)
            res['zl'][sel], res['delta'][sel] = G['zl'][i], G['delta'][j]
            for k in ('sc', 'v'):
                res[k][sel] = np.exp([np.interp(xx, lnM, np.log(G[k][ii, jj])) for xx, ii, jj in zip(x, i, j)])
        return res


def run(verbose=True):
    """Draws for all eight runs (xi_inj 0 then 1, M_Lz 30-1000, the original order). Returns (rows, store)."""
    D = Drawer()
    rows, store = [], {}
    for xi_inj in (0, 1):
        for m in MASSES:
            s, _ = P.load_fiona(label(m, xi_inj))
            r = D.draw(np.asarray(s['MLz'], float), np.asarray(s['lp'], float))
            store[f'xi{xi_inj}_m{m}'] = r
            sc, v, M = r['sc'], r['v'], r['M200']
            rows.append(dict(xi=xi_inj, MLz=m, M200=np.percentile(M, [16, 50, 84]), v=np.percentile(v, [16, 50, 84]),
                             lower=np.percentile(sc, 5), median_sc=np.median(sc), n=len(sc)))
    if verbose:
        print(f'{"xi":>3} {"M_Lz":>5} {"M200 [16,50,84]":>30} {"<v> km/s [16,50,84]":>24} {"sig/m 95% LL":>13} '
              f'{"median sig_c":>12}')
        for r in rows:
            print(f'{r["xi"]:>3} {r["MLz"]:>5} ' + ' '.join(f'{x:9.3g}' for x in r['M200']) + ' '
                  + ' '.join(f'{x:7.3g}' for x in r['v']) + f' {r["lower"]:13.3g} {r["median_sc"]:12.3g}')
    return rows, store


if __name__ == '__main__':
    rows, store = run()
    if '--save' in sys.argv:
        out = os.environ.get('LOWER_BOUND_OUT', str(paths.OUTPUTS_DIR / 'sidm_collapse' / 'lower_bound.npz'))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, **{f'{k}__{q}': v for k, r in store.items() for q, v in r.items()})
        print('wrote', out)
