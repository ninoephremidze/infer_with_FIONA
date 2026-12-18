"""Population f_PBH bounds from the population PBH grids (pbh_tau/pop/pbh_dchi2_{DET}_M{M_tot,z}_z{z_S}.npz, from
pbh_dchi2_pop.py: Delta chi^2(M_Lz, y) for an equal-mass source normalized to rho = 1).
Per event i of a population: Delta chi^2_i = rho_i^2 * Delta chi^2_grid, interpolated in ln Delta chi^2 over
ln M_tot,z (LIGO: grid at a single z_S, the rho-normalized Delta chi^2 depends on z_S only through the detector-frame
mass) and over (ln M_tot,z, z_S) for LISA. y_max_i(M_Lz) from the threshold THR = 11.83 (3 sigma, 2 lens parameters,
as the paper), tau1_i(M_PBH) = paper Eq. pbh_tau integrated to the event's z_S (tau_pbh.tau1).
Expected lensed events N(f) = f sum_i w_i tau1_i (tau << 1). 95% upper limit with no lensed event: f < 3 / sum_i w_i tau1_i.
Reads $PBH_POP_DIR (default outputs/pbh_population/pop; the paper's grids are shipped in
data/paper/populations/pbh_dchi2_pop) and the populations of scripts/8_populations/populations.py.
Writes $PBH_OUT/pbh_pop_bound.npz (default outputs/pbh_population, 8.6 MB), the input of pbh_pop_exact.py.
  python scripts/10_pbh_population/pbh_pop_bound.py
"""
import glob, os, re, sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '8_populations'))
import tau_pbh as T
import populations as P
from infer_with_fiona import paths

THR = 11.83
POP = os.environ.get('PBH_POP_DIR', str(paths.OUTPUTS_DIR / 'pbh_population' / 'pop'))
OUT = os.environ.get('PBH_OUT', str(paths.OUTPUTS_DIR / 'pbh_population'))
MP = np.geomspace(1.0, 1e10, 81)
NMAX = 3000


def load(det):
    fs = glob.glob(f'{POP}/pbh_dchi2_{det}_M*_z*.npz')
    key = lambda p: tuple(float(x) for x in re.match(r'.*_M([^_]+)_z([^_]+)\.npz', p).groups())
    ks = {key(p): p for p in fs}
    MS = sorted({k[0] for k in ks}); ZS = sorted({k[1] for k in ks})
    full = [m for m in MS if all((m, z) in ks for z in ZS)]
    if len(full) < len(MS):
        print(f'  {det}: dropping incomplete mass nodes {sorted(set(MS) - set(full))}')
    MS = full; ks = {k: p for k, p in ks.items() if k[0] in MS}
    d0 = np.load(fs[0]); DM, DY = d0['M_Lz'], d0['y']
    G = np.full((len(MS), len(ZS), len(DM), len(DY)), np.nan)
    for (m, z), p in ks.items():
        d = np.load(p); assert np.allclose(d['M_Lz'], DM) and np.allclose(d['y'], DY)
        G[MS.index(m), ZS.index(z)] = d['dchi2']
    miss = [(m, z) for m in MS for z in ZS if (m, z) not in ks]
    if miss:
        print(f'  {det}: missing grid sources {miss} (ignored: those (M, z_S) nodes are NaN)')
    return np.array(MS), np.array(ZS), DM, DY, np.log(np.maximum(np.nan_to_num(G, nan=1e-300), 1e-300))


def _w(x, xs):
    """Linear-interpolation nodes and weights of x on the sorted axis xs (clipped)."""
    if len(xs) == 1:
        return [(0, 1.0)]
    x = np.clip(x, xs[0], xs[-1]); k = min(np.searchsorted(xs, x, side='right') - 1, len(xs) - 2)
    f = (x - xs[k]) / (xs[k + 1] - xs[k])
    return [(k, 1 - f), (k + 1, f)]


def dchi2_rho1(grid, mtz, zs):
    """Delta chi^2 at rho = 1, bilinear in (ln M_tot,z, z_S) on ln Delta chi^2."""
    MS, ZS, DM, DY, LG = grid
    out = 0.0
    for a, wa in _w(np.log(mtz), np.log(MS)):
        for b, wb in _w(zs, ZS):
            out = out + wa * wb * LG[a, b]
    return np.exp(out)


def run(grid, Q, label, seed=0):
    idx = np.arange(len(Q['z']))
    if len(idx) > NMAX:
        idx = np.random.default_rng(seed).choice(idx, NMAX, replace=False)
    w = Q['w'][idx] * Q['w'].sum() / Q['w'][idx].sum()
    MS, ZS, DM, DY, _ = grid
    t = np.zeros((len(idx), len(MP))); nedge = 0
    for n, i in enumerate(idx):
        mtz = Q['m1z'][i] + Q['m2z'][i]
        X = dchi2_rho1(grid, mtz, Q['z'][i]) * Q['snr'][i] ** 2
        ym, edge = T.y_max(DY, X, THR)
        nedge += edge.any()
        t[n] = T.tau1(MP, DM, ym, Q['z'][i])
    S = (w[:, None] * t).sum(0)
    with np.errstate(divide='ignore'):
        fmax = np.where(S > 0, 3.0 / S, np.inf)
    j = np.argmin(fmax)
    print(f'{label}: {w.sum():.0f} events ({len(idx)} drawn), sum w tau1 max {S.max():.3g} at M_PBH {MP[np.argmax(S)]:.3g}; '
          f'f_PBH < {fmax[j]:.3g} at best (M_PBH {MP[j]:.3g}); f_PBH<1 for M_PBH in '
          + (f'[{MP[fmax < 1].min():.3g}, {MP[fmax < 1].max():.3g}]' if (fmax < 1).any() else 'none')
          + f' | events with y_max at grid edge: {nedge}', flush=True)
    tm, hi = S / w.sum(), MP >= 1e6                # mean tau1 per event (Paper II, Section sec:pbh)
    print(f'   mean tau1 per event: at M_PBH 1e3 {np.interp(np.log(1e3), np.log(MP), tm):.3g}, 1e6 '
          f'{np.interp(np.log(1e6), np.log(MP), tm):.3g}, max {tm.max():.3g} at M_PBH {MP[np.argmax(tm)]:.3g}, '
          f'M_PBH 1e6-1e10: {tm[hi].min():.3g}-{tm[hi].max():.3g}', flush=True)
    jb =int(np.argmin(fmax)); ymb = []
    for i in idx:                                  # y_max at the best-bound mass, per event (diagnostic)
        X = dchi2_rho1(grid, Q['m1z'][i] + Q['m2z'][i], Q['z'][i]) * Q['snr'][i] ** 2
        ym, _ = T.y_max(DY, X, THR)
        ymb.append(np.interp(np.log(MP[jb] * (1 + Q['z'][i] / 2)), np.log(DM), ym))
    ft = fmax[jb] * t[:, jb]
    print(f'   at best mass: f*tau1 per event median {np.median(ft):.2g}, max {ft.max():.2g}; share of sum from events '
          f'with f*tau1 > 0.3: {(w * t[:, jb])[ft > 0.3].sum() / S[jb]:.2f}; y_max (z_L = z_S/2) median {np.median(ymb):.3g}, '
          f'max {np.max(ymb):.3g}', flush=True)
    return dict(S=S, fmax=fmax, n=float(w.sum()), tau_mean=S / w.sum(), t=t, w=w, z=Q['z'][idx], snr=Q['snr'][idx],
                mtz=Q['m1z'][idx] + Q['m2z'][idx], ymb=np.array(ymb))


if __name__ == '__main__':
    res = {}
    gL = load('LIGO')
    for lab, Q in {'GWTC observed': P.gwtc_events(), 'O4 forecast, 1 yr': P.ligo_forecast('o4'),
                   'A+ forecast, 1 yr': P.ligo_forecast('aplus')}.items():
        res['LIGO ' + lab] = run(gL, Q, 'LIGO ' + lab)
    gS = load('LISA')
    for m in P.LISA_NDET:
        lab = f'LISA {m} (Klein+16 catalog), 4 yr'
        res[lab] = run(gS, P.lisa_catalog(m), lab)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f'{OUT}/pbh_pop_bound.npz', MP=MP, thr=THR, labels=np.array(list(res)),
             S=np.array([r['S'] for r in res.values()]), fmax=np.array([r['fmax'] for r in res.values()]),
             n=np.array([r['n'] for r in res.values()]),
             **{f'ev{k}__{q}': r[q] for k, r in enumerate(res.values()) for q in ('t', 'w', 'z', 'snr', 'mtz', 'ymb')})
