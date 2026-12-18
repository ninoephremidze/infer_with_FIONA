"""Population version of sidm_collapse_bounds/forecast_measure.py: can the LISA seed-model populations (Klein+16
catalogs as Caliskan+23, pop_rate.py / populations.lisa_catalog) measure sigma/m from the number and the lens masses of
events lensed by collapsed SIDM halos?

Per grid source (bgo_pop slices, as pop_rate.source_tau, EPS ages, Tinker08, M200 <= M_TAU_MAX) the optical depth is
split into NB bins of the lens mass M_Lz (M_Lz of the median-concentration collapsed halo, halo_grid.build with
delta = 0; halos without an Einstein radius are left out of the bins, as in forecast_measure.py):
    tau_b(rho, sigma/m) = int dchi int_{M_Lz in b} dlnM dn/dlnM f_coll pi [b_max(rho) xi_0 (1+z_L)]^2.
Each event gets tau_b by the interpolation of pop_rate.event_tau, and the expected lensed counts per bin are
    lambda_b = sum_i w_i [1 - exp(-tau_i)] tau_ib / tau_i      (tau_i = sum_b tau_ib).
Posterior on sigma/m (log-uniform prior 1-1e5 cm^2/g) for the counts at a true sigma/m: 'rate+mass' (Poisson in each
bin) and 'mass only' (plus a free flat background in ln M_Lz), Asimov and the median over 300 Poisson realizations.
Writes $FORECAST_OUT/forecast_measure_pop.npz (default data/paper/populations, the shipped file) and prints a table.
Needs the bgo_pop.py grids ($POP_DIR, as pop_rate.py) and the shipped catalogs and halo_map.npz.
forecast_measure.py holds the likelihoods (post_rate, post_mass, interval) of the earlier fixed-N forecast.

  python scripts/8_populations/forecast_measure_pop.py
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_with_fiona import paths
import pop_rate as PR
import populations as P
import halo_grid as HG
import forecast_measure as FM                      # post_rate, post_mass, interval (same likelihoods)
from colossus.lss import mass_function
from astropy.cosmology import Planck18 as COSMO

FM.SM = SM = np.geomspace(1.0, 1e5, 241); FM.LNP = -np.log(np.log(SM[-1] / SM[0]))
EDGES = np.log(np.geomspace(1e2, 1e10, 9))         # 8 bins of M_Lz [Msol], 1 dex (high-SNR events detect M_Lz < 1e4)
NB = len(EDGES) - 1
TRUE = (50.0, 300.0, 2000.0)
MODELS = ('popIII', 'Q3_d', 'Q3_nod')
rng = np.random.default_rng(1)


def source_tau_b(det, mtz, zs, xi):
    """tau_b[rho, sigma/m, bin] and the share of tau(all collapsed, rho) without an Einstein radius (unbinned)."""
    S = PR.load_source(det, mtz, zs, xi)
    M = S[0]['M200']; lnM = np.log(M); bx = S[0]['b_xi0']; kb = bx <= PR.B_OK; bx = bx[kb]
    chiS = COSMO.comoving_distance(zs).value
    xg = np.concatenate([[0.0], [float(s['xfrac']) for s in S], [1.0]]) * chiS
    wz = np.zeros(len(xg)); dx = np.diff(xg); wz[:-1] += dx / 2; wz[1:] += dx / 2; wz = wz[1:-1]
    mk = M <= PR.M_TAU_MAX
    wm = np.zeros(len(lnM)); dm = np.diff(lnM[mk]); w_ = np.zeros(mk.sum()); w_[:-1] += dm / 2; w_[1:] += dm / 2; wm[mk] = w_
    zl = np.array([float(s['z_L']) for s in S])
    Hg = HG.build(zs, 1.0, zl=zl, lnM=lnM, delta=np.array([0.0]), xis=np.array([float(xi)]))
    bidx = np.digitize(np.nan_to_num(Hg['lnMLz'][0, :, 0, :], nan=-1e9), EDGES) - 1          # (nz, nm); -1/NB: outside
    dn, geo, fct = [], [], []
    for s, z in zip(S, zl):
        dn.append(mass_function.massFunction(M * COSMO.h, z, mdef='200c', model='tinker08', q_out='dndlnM') * COSMO.h ** 3)
        geo.append(np.pi * (s['xi0_pc'] * 1e-6 * (1 + z)) ** 2)
        sct, _, tage = PR.halo_tables(M, z); fct.append(sct / tage[None, :])
    dn, geo, fct = np.array(dn), np.array(geo), np.array(fct)                                # fct (nz, nd, nm)
    fc = np.einsum('d,kzdm->kzm', PR.WD, (fct[None] <= SM[:, None, None, None]).astype(float))   # (nSM, nz, nm)
    D = np.nan_to_num(np.array([s['d_det'] for s in S])[..., kb])
    ok = np.array([s['done'] for s in S]) & mk[None, :]
    TB = np.zeros((len(PR.RHO), len(SM), NB)); unb = np.zeros(len(PR.RHO))
    for r, rho in enumerate(PR.RHO):
        X = D * rho ** 2; bmax = np.zeros(D.shape[:2])
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if not ok[i, j]:
                    continue
                k = np.where(X[i, j] >= PR.THR)[0]
                if not len(k):
                    continue
                k = k.max()
                if k == len(bx) - 1:
                    bmax[i, j] = bx[-1]; continue
                a, b = np.log(X[i, j, k]), np.log(max(X[i, j, k + 1], 1e-300))
                bmax[i, j] = np.exp(np.log(bx[k]) + (np.log(PR.THR) - a) / (b - a) * np.log(bx[k + 1] / bx[k]))
        Wc = np.nan_to_num(dn * geo * bmax ** 2) * wz[:, None] * wm[None, :]                    # (nz, nm)
        for q in range(NB):
            TB[r, :, q] = (fc * (Wc * (bidx == q))[None]).sum((1, 2))
        tot = Wc.sum(); unb[r] = Wc[(bidx < 0) | (bidx >= NB)].sum() / tot if tot > 0 else 0.0
    return TB, unb


def grid_tau_b(xi):
    import glob
    fs = glob.glob(f'{PR.POP_DIR}/LISA_M*_z*_xi{xi:g}_z*.npz')
    keys = sorted({(float(os.path.basename(p).split('_')[1][1:]), float(os.path.basename(p).split('_')[2][1:])) for p in fs})
    MS, ZS = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
    T = np.zeros((len(MS), len(ZS), len(PR.RHO), len(SM), NB)); U = np.zeros((len(MS), len(ZS), len(PR.RHO)))
    for a, m in enumerate(MS):
        for b, z in enumerate(ZS):
            T[a, b], U[a, b] = source_tau_b('LISA', m, z, xi)
            print(f'  LISA M{m:g} z{z:g} xi{xi}: tau_b done, unbinned share (rho {PR.RHO[37]:.3g}) {U[a, b, 37]:.2f}', flush=True)
    return dict(MS=np.array(MS), ZS=np.array(ZS), T=T, U=U)


def event_lambda(G, Q):
    """lambda[sigma/m, bin] = sum_i w_i [1 - e^{-tau_i}] tau_ib / tau_i, and the per-event tau_ib (interpolated)."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    ax = (np.log(G['MS']), PR.zs_axis(G['ZS']), np.log(PR.RHO))
    mtz = Q['m1z'] + Q['m2z']
    x = np.c_[np.clip(np.log(mtz), ax[0][0], ax[0][-1]), np.clip(PR.zs_axis(Q['z']), ax[1][0], ax[1][-1]),
              np.clip(np.log(Q['snr']), ax[2][0], ax[2][-1])]
    tb = np.exp(RGI(ax, np.log(np.maximum(G['T'], 1e-30)))(x)); tb[tb < 1e-29] = 0.0                # (nev, nSM, NB)
    t = tb.sum(-1); fr = np.where(t > 0, -np.expm1(-t) / np.maximum(t, 1e-300), 0.0)
    return (Q['w'][:, None, None] * tb * fr[..., None]).sum(0)


if __name__ == '__main__':
    rows, store = [], dict(SM=SM, edges=EDGES)
    for xi in (0, 1):
        G = grid_tau_b(xi)
        store[f'grid_xi{xi}_U'] = G['U']
        for model in MODELS:
            Q = P.lisa_catalog(model)
            lam_all = event_lambda(G, Q)                                                         # (nSM, NB)
            store[f'{model}_xi{xi}__lam'] = lam_all
            for st in TRUE:
                kt = int(np.argmin(np.abs(np.log(SM / st))))
                lam_t = lam_all[kt]
                for mode, fn in (('rate+mass', FM.post_rate), ('mass only', FM.post_mass)):
                    asimov = FM.interval(fn(lam_t, lam_all))
                    reals = np.array([FM.interval(fn(rng.poisson(lam_t).astype(float), lam_all)) for _ in range(300)])
                    med = np.median(reals, 0)
                    rows.append((model, xi, st, mode, lam_t.sum(), *asimov[[1, 2, 3]], *med[[1, 3]], *asimov[[0, 4]]))
                    store[f'{model}_xi{xi}_s{st:g}_{mode.replace(" ", "").replace("+", "_")}'] = np.concatenate([asimov, med])
    OUT = os.environ.get('FORECAST_OUT', str(paths.DATA_DIR / 'paper' / 'populations'))
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, 'forecast_measure_pop.npz'), **store)
    print(f'{"model":>7} {"xi":>2} {"true":>6} {"mode":>10} {"N_lensed":>8} | {"Asimov 16/50/84":>24} | '
          f'{"real. median 68%":>18} | {"Asimov 95%":>16}')
    for r in rows:
        print(f'{r[0]:>7} {r[1]:>2} {r[2]:6g} {r[3]:>10} {r[4]:8.3g} | {r[5]:7.3g} {r[6]:7.3g} {r[7]:7.3g} | '
              f'{r[8]:8.3g} {r[9]:8.3g} | {r[10]:7.3g} {r[11]:7.3g}')
