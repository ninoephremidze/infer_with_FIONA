"""Population-averaged lensing rate by collapsed SIDM halos and the sigma/m limit from non-detection.

Per grid source (det, M_tot,z, z_S) and xi_core, from bgo_pop/ (d_det = Delta chi^2 / rho^2 per z_L slice, M200, b):
  tau(rho, sigma/m) = int dchi int dlnM dn/dlnM f_coll(M200, z_L, sigma/m) pi [b_max(rho) xi_0 (1+z_L)]^2,
  b_max(rho): rho^2 d_det >= THR (3 sigma LRT, k = 4, as post_collapse.py), Tinker08 200c, M200 <= 3.2e10 Msol,
  f_coll: fraction (0.2 dex lognormal c200 scatter) with sigma_c = 200 / (k t_age) <= sigma/m (G26 t_c, as
  sidm_collapse_bounds/halo_grid.py), t_age(M200, z_L) from halo_age.py (EPS median half-mass formation time).
Each population event gets tau by interpolation in (ln M_tot,z, z_S, ln rho) and the expected number of lensed events
is N_lens = sum_i w_i [1 - exp(-tau_i)]. sigma/m with N_lens > 3 is excluded at 95% if no event is lensed.

  python scripts/8_populations/pop_rate.py LIGO 0 --pop     (LIGO: GWTC, O4 and A+ populations)
  python scripts/8_populations/pop_rate.py LISA 1 --pop     (LISA: Klein+16 catalogs, populations.lisa_catalog)
  python scripts/8_populations/pop_rate.py LIGO 0 --check 60 0.5 30   (one grid source: M_tot,z, z_S, rho)

Inputs: the bgo_pop.py grids in $POP_DIR (default outputs/populations/bgo_pop), and data/paper/populations/ (via
populations.py). Writes $POP_OUT_DIR/pop_rate_<DET>_xi<XI><OUT_TAG>.npz (default outputs/populations, 12-14 MB);
slim_pop_rate.py copies the arrays the paper figures use to data/paper/populations/.
The paper's files were made with the defaults below (DELTA_N=201, DELTA_K=5, M_TAU_MAX=3.2e10, ZS_AXIS=lnchi, R02=28,
LISA_POP=catalog).
"""
import glob, os, sys
import numpy as np
from scipy.stats import norm
from colossus.cosmology import cosmology
from colossus.halo import concentration
from colossus.lss import mass_function
from astropy.cosmology import Planck18 as COSMO

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_with_fiona import paths
POP_DIR = os.environ.get('POP_DIR', str(paths.OUTPUTS_DIR / 'populations' / 'bgo_pop'))   # bgo_pop.py output
POP_OUT_DIR = os.environ.get('POP_OUT_DIR', str(paths.OUTPUTS_DIR / 'populations'))
import halo_age as HA
OUT_TAG = os.environ.get('OUT_TAG', '')
cosmology.setCosmology('planck18')
THR = 16.2513408139562
M_TAU_MAX = float(os.environ.get('M_TAU_MAX', 3.2e10))   # halo-mass cut [Msol]
SIG_C = 0.2   # c200 scatter [dex]; DELTA_N nodes over +-DELTA_K sigma (the earlier 21 over 2.5 sigma missed the collapsed
DELTA = np.linspace(-1, 1, int(os.environ.get('DELTA_N', 201))) * float(os.environ.get('DELTA_K', 5.0)) * SIG_C   # tail at low sigma/m, check A1)
WD = norm.pdf(DELTA / SIG_C); WD /= WD.sum()
SM = np.geomspace(1e-1, 1e6, 281)
RHO = np.geomspace(4.0, 3.0e4, 52)        # extended 2026-12-04 for the Klein+16 catalog events (SNR up to ~1e4)
B_OK = 20.0          # FIONA d_det unconverged at b > 20 xi_0 (as post_collapse.py / post_ext.py); b_max capped there
G_CGS, MSUN_G, PC_CM, GYR_S, G_KMS = 6.674e-8, 1.98847e33, 3.0856775814913673e18, 3.15576e16, 4.30091e-3


def halo_tables(M, zl):
    """sigma_c * t_age [cm^2/g Gyr] and <v> [km/s] on (delta, M) for lens redshift zl; t_age(M, zl) [Gyr]."""
    rhoc = COSMO.critical_density(zl).to('Msun/pc^3').value
    c0 = concentration.concentration(M * COSMO.h, '200c', zl, model='diemer19')
    r200 = (3 * M / (4 * np.pi * 200 * rhoc)) ** (1 / 3)
    sct, v = np.zeros((len(DELTA), len(M))), np.zeros((len(DELTA), len(M)))
    for j, d in enumerate(DELTA):
        c = c0 * 10 ** d; rs = r200 / c
        rhos = M / (4 * np.pi * rs ** 3 * (np.log1p(c) - c / (1 + c)))
        rc, rsc = rhos * MSUN_G / PC_CM ** 3, rs * PC_CM
        sct[j] = 200.0 / (rc * np.sqrt(4 * np.pi * G_CGS * rc * rsc ** 2) * GYR_S)
        v[j] = 4 / np.sqrt(np.pi) * 0.64 * 1.648 * rs * np.sqrt(G_KMS * rhos)
    tage = np.array([HA.t_age(m, zl) for m in M])
    return sct, v, tage


def load_source(det, mtz, zs, xi):
    fs = sorted(glob.glob(f'{POP_DIR}/{det}_M{mtz:g}_z{zs:g}_xi{xi:g}_z*.npz'))
    S = [dict(np.load(p, allow_pickle=True)) for p in fs]
    S.sort(key=lambda s: float(s['xfrac']))
    return S


def source_tau(det, mtz, zs, xi):
    """tau[rho, sigma/m], tau_all[rho] (all collapsed), <v> median[rho, sigma/m], and the slices used."""
    S = load_source(det, mtz, zs, xi)
    if not S:
        return None
    M = S[0]['M200']; lnM = np.log(M); bx = S[0]['b_xi0']
    kb = bx <= B_OK; bx = bx[kb]
    chiS = COSMO.comoving_distance(zs).value
    xg = np.concatenate([[0.0], [float(s['xfrac']) for s in S], [1.0]])
    dn, geo, fcoll_t, vv = [], [], [], []
    for s in S:
        zl = float(s['z_L'])
        dn.append(mass_function.massFunction(M * COSMO.h, zl, mdef='200c', model='tinker08', q_out='dndlnM') * COSMO.h ** 3)
        geo.append(np.pi * (s['xi0_pc'] * 1e-6 * (1 + zl)) ** 2)          # comoving Mpc^2 per (b/xi0)^2
        sct, v, tage = halo_tables(M, zl)
        fcoll_t.append(sct / tage[None, :]); vv.append(v[len(DELTA) // 2])
    dn, geo = np.array(dn), np.array(geo)
    sc, vv = np.array(fcoll_t), np.array(vv)                               # (nz, nd, nm), (nz, nm)
    D = np.array([s['d_det'] for s in S])[..., kb]                         # (nz, nm, nb), b <= B_OK
    ok = np.array([s['done'] for s in S]) & (M[None, :] <= M_TAU_MAX)
    # f_coll on (sigma/m, nz, nm)
    fc = np.einsum('d,kzdm->kzm', WD, (sc[None] <= SM[:, None, None, None]).astype(float))
    tau, tau_all, vmed = np.zeros((len(RHO), len(SM))), np.zeros(len(RHO)), np.full((len(RHO), len(SM)), np.nan)
    vlo, vhi = np.full_like(vmed, np.nan), np.full_like(vmed, np.nan)    # 16, 84% of <v> over the tau-weighted halos
    for r, rho in enumerate(RHO):
        bmax = np.zeros(D.shape[:2])
        X = np.nan_to_num(D * rho ** 2)
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if not ok[i, j]:
                    continue
                k = np.where(X[i, j] >= THR)[0]
                if not len(k):
                    continue
                k = k.max()
                if k == len(bx) - 1:
                    bmax[i, j] = bx[-1]; continue
                a, b = np.log(X[i, j, k]), np.log(max(X[i, j, k + 1], 1e-300))
                bmax[i, j] = np.exp(np.log(bx[k]) + (np.log(THR) - a) / (b - a) * np.log(bx[k + 1] / bx[k]))
        base = np.nan_to_num(dn * geo * bmax ** 2)                        # (nz, nm), per dlnM per dchi (NaN xi_0: not run)
        integ = base[None] * fc                                           # (nSM, nz, nm)
        mk = M <= M_TAU_MAX                                               # end the lnM integral at the cut (a node above it,
        per_z = np.trapezoid(integ[..., mk], lnM[mk], axis=2)             # set to 0, added a spurious ramp: review 2026-12-05)
        pz = np.concatenate([np.zeros((len(SM), 1)), per_z, np.zeros((len(SM), 1))], axis=1)
        tau[r] = np.trapezoid(pz, xg * chiS, axis=1)
        tau_all[r] = np.trapezoid(np.concatenate([[0.0], np.trapezoid(base[:, mk], lnM[mk], axis=1), [0.0]]), xg * chiS)
        for q in range(len(SM)):
            ww = integ[q].ravel()
            if ww.sum() > 0:
                o = np.argsort(vv.ravel()); cw = np.cumsum(ww[o]) / ww.sum()
                vmed[r, q] = vv.ravel()[o][np.searchsorted(cw, 0.5)]
                vlo[r, q] = vv.ravel()[o][min(np.searchsorted(cw, 0.16), len(cw) - 1)]
                vhi[r, q] = vv.ravel()[o][min(np.searchsorted(cw, 0.84), len(cw) - 1)]
    return dict(tau=tau, tau_all=tau_all, vmed=vmed, vlo=vlo, vhi=vhi, nz=len(S), edge=bool((bmax >= bx[-1]).any()))


def grid_sources(det):
    fs = glob.glob(f'{POP_DIR}/{det}_M*_z*_xi*_z*.npz')
    keys = set()
    for p in fs:
        b = os.path.basename(p)[len(det) + 2:-4].split('_')
        keys.add((float(b[0]), float(b[1][1:])))
    return sorted(keys)


def grid_table(det, xi):
    """tau, tau_all, vmed on the rectangular source grid: arrays (nM, nZ, nRho, nSM) and native SNRs (nM, nZ)."""
    keys = grid_sources(det)
    MS, ZS = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
    T = np.full((len(MS), len(ZS), len(RHO), len(SM)), np.nan); TA = np.full((len(MS), len(ZS), len(RHO)), np.nan)
    V = np.full_like(T, np.nan); VL = np.full_like(T, np.nan); VH = np.full_like(T, np.nan); SN = np.full((len(MS), len(ZS)), np.nan); NZ = np.zeros((len(MS), len(ZS)), int)
    for a, m in enumerate(MS):
        for b, z in enumerate(ZS):
            r = source_tau(det, m, z, xi)
            if r is None:
                continue
            T[a, b], TA[a, b], V[a, b], NZ[a, b] = r['tau'], r['tau_all'], r['vmed'], r['nz']
            VL[a, b], VH[a, b] = r['vlo'], r['vhi']
            print(f'  grid source {det} M{m:g} z{z:g} xi{xi:g}: {r["nz"]}/9 slices', flush=True)
            SN[a, b] = float(load_source(det, m, z, xi)[0]['snr_native'])
    return dict(MS=np.array(MS), ZS=np.array(ZS), T=T, TA=TA, V=V, VL=VL, VH=VH, SN=SN, NZ=NZ)


def zs_axis(z):
    """interpolation coordinate for z_S (ZS_AXIS: z, lnz or lnchi; check A4)."""
    mode = os.environ.get('ZS_AXIS', 'lnchi')   # lnchi: leave-one-out error <5% (z: up to 50%)
    if mode == 'lnz':
        return np.log(z)
    if mode == 'lnchi':
        return np.log(COSMO.comoving_distance(z).value)
    return z


def event_tau(G, mtz, zs, snr, key='V'):
    """tau[event, sigma/m] and <v>[event, sigma/m] by interpolation in (ln M_tot,z, ln chi(z_S), ln rho); clipped to the grid."""
    from scipy.interpolate import RegularGridInterpolator as RGI
    zax = lambda z: zs_axis(np.asarray(z, float))
    ax = (np.log(G['MS']), zax(G['ZS']), np.log(RHO))
    lt = RGI(ax, np.log(np.maximum(G['T'], 1e-30)))
    lv = RGI(ax, np.log(np.nan_to_num(G[key], nan=1.0)))
    x = np.c_[np.clip(np.log(mtz), ax[0][0], ax[0][-1]), np.clip(zax(zs), ax[1][0], ax[1][-1]),
              np.clip(np.log(snr), ax[2][0], ax[2][-1])]
    t = np.exp(lt(x)); t[t < 1e-29] = 0.0
    return t, np.exp(lv(x))


def limit(N, vmed=None):
    """smallest sigma/m with N(sigma/m) > 3 (excluded above at 95% if nothing is lensed)."""
    k = np.where(N > 3)[0]
    if not len(k):
        return np.nan, np.nan
    return SM[k[0]], (vmed[k[0]] if vmed is not None else np.nan)


def run_population(det, xi, pops):
    G = grid_table(det, xi)
    res = {}
    for label, P in pops.items():
        mtz = P['m1z'] + P['m2z']
        snr = P['snr'] if np.all(np.isfinite(P['snr'])) else None
        if snr is None:                                   # LISA grid: native SNR at each grid source
            ia = [int(np.argmin(abs(np.log(G['MS'] / m)))) for m in mtz]
            ib = [int(np.argmin(abs(G['ZS'] - z))) for z in P['z']]
            snr = G['SN'][ia, ib]
        t, v = event_tau(G, mtz, P['z'], snr)
        N = (P['w'][:, None] * (1 - np.exp(-t))).sum(0)
        wv = P['w'][:, None] * t
        vm = np.where(wv.sum(0) > 0, (wv * v).sum(0) / np.maximum(wv.sum(0), 1e-300), np.nan)
        s, vv = limit(N, vm)
        vb = []                                           # tau-weighted 16 / 84% <v> at each sigma/m
        for key in ('VL', 'VH'):
            _, vk = event_tau(G, mtz, P['z'], snr, key)
            vb.append(np.where(wv.sum(0) > 0, (wv * vk).sum(0) / np.maximum(wv.sum(0), 1e-300), np.nan))
        res[label] = dict(N=N, sig_lim=s, v_lim=vv, v_lo=vb[0], v_hi=vb[1], v_med=vm, tau_mean_all=float((P['w'] * t[:, -1]).sum() / P['w'].sum()),
                          n_events=float(P['w'].sum()))
        print(f'{det} xi{xi:g} {label}: {P["w"].sum():.0f} events, mean tau(all collapsed) '
              f'{res[label]["tau_mean_all"]:.3g}, N_lens(all collapsed) {N[-1]:.3g} | '
              + (f'excludes sigma/m > {s:.3g} cm^2/g at <v> ~ {vv:.2g} km/s' if np.isfinite(s) else 'no limit'), flush=True)
    return G, res


if __name__ == '__main__':
    det, xi = sys.argv[1], float(sys.argv[2])
    if '--pop' in sys.argv:
        import populations as P
        if det == 'LIGO':
            pops = {'GWTC observed': P.gwtc_events(), 'O4 forecast, 1 yr': P.ligo_forecast('o4'),
                    'A+ forecast, 1 yr': P.ligo_forecast('aplus')}
        else:
            if os.environ.get('LISA_POP', 'catalog') == 'grid':
                pops = {f'{m} (grid placeholder), 4 yr': P.lisa_grid(m) for m in P.LISA_NDET}
            else:                                     # Klein+16 catalogs as Caliskan+23 (lisa_catalog.py)
                pops = {f'{m} (Klein+16 catalog), 4 yr': P.lisa_catalog(m) for m in P.LISA_NDET}
        G, res = run_population(det, xi, pops)
        os.makedirs(POP_OUT_DIR, exist_ok=True)
        np.savez(f'{POP_OUT_DIR}/pop_rate_{det}_xi{xi:g}{OUT_TAG}.npz', SM=SM, RHO=RHO, **{f'grid_{k}': v for k, v in G.items()},
                 **{f'{k}__{q}': np.asarray(v) for k, r in res.items() for q, v in r.items()})
    if '--check' in sys.argv:          # benchmark: compare with the published tau(all collapsed)
        mtz, zs = float(sys.argv[3]), float(sys.argv[4])
        r = source_tau(det, mtz, zs, xi)
        k = int(np.argmin(abs(RHO - float(sys.argv[5]))))
        print(f'{det} M{mtz:g} z{zs:g} xi{xi:g}: {r["nz"]} slices, rho {RHO[k]:.3g}: tau_all {r["tau_all"][k]:.3g}, '
              f'edge {r["edge"]}')
        for s in (30, 100, 300, 1000):
            q = int(np.argmin(abs(SM - s)))
            print(f'  sigma/m {SM[q]:.3g}: tau {r["tau"][k, q]:.3g}, <v> {r["vmed"][k, q]:.3g}')
