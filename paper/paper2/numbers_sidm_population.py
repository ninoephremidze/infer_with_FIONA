"""Paper II, Section sec:sidm_collapse (population paragraphs) and Discussion: the LIGO population sizes, the mean
optical depth per LISA event, and the robustness checks of the population limits on sigma/m.

 1. 273 GWTC binary black holes with p_astro > 0.5 (populations.gwtc_events on the shipped GWOSC snapshot).
 2. 46 and 750 detected binary black holes per year for O4 and A+ (populations.ligo_forecast, single-detector SNR > 8).
 3. Mean tau per LISA event at sigma/m = 1e2 cm^2/g: 0.001-0.02 (xi_core = 0) and 0.01-0.26 (xi_core = 1). tau per
    event from pop_rate.event_tau on the grid of pop_rate.py, weighted by the events' w.
 4. Interpolation accurate to 5% between grid points: leave-one-out test of pop_rate.event_tau (check A4 of
    2026-12-05): each interior grid node of ln M_tot,z or z_S is removed and tau there is interpolated from its
    neighbours (twice the grid spacing, so an upper bound on the error between grid points), at SNR 8-3000 (LIGO 8-300),
    for sigma/m = 30, 100, 300 cm^2/g and all collapsed, where tau > 1e-3 of the all-collapsed value.
 5. Resampling the drawn LISA events changes the limits by less than 6%: 300 bootstrap resamplings (seed 3, check A9),
    16-84% range of the limit relative to the limit of the full catalog.
 6. Lowering the halo-mass cut to 1e10 Msun weakens the LISA limits by 1.2-1.4 and gives <v> ~ 25-35 km/s
    (pop_rate.py with M_TAU_MAX=1e10, limits against those of the default 3.2e10).
 7. Capping b_max at 20 xi_0 underestimates tau by up to about 20% for the loudest LISA sources: share of tau (all
    collapsed) from cells whose b_max reaches the cap (pop_cap_share.py), at each event's nearest grid source and SNR,
    weighted by w tau per population.
 8. A mass ratio of 0.3 changes tau by less than 6%: the q = 0.3 and q = 1 runs of bgo_pop_q.py for one LISA source
    (M_tot,z = 1e6, z_S = 3) and one LIGO source (60, 0.5) at the lens-redshift slice z4, sum of b_max^2 at rho = 300 and
    20 (check A5).
 9. 20% of the popIII events have M_tot,z < 1e4 Msun, below the grid, and contribute less than 5% of N_lens.

Inputs (committed): data/paper/populations/ (gwtc_cumulative.json, rho_max_{o4,aplus}.npz, lisa_catalog_*.npz,
pop_rate_LISA_xi{0,1}.npz, bgo_pop.tar.gz), data/paper/sidm/ (pop_rate_grid_*.npz, pop_rate_mcut1e10_LISA.npz,
pop_cap_share_LISA.npz, q*.npz).
  python paper/paper2/numbers_sidm_population.py          (about a minute)
"""
import io
import sys
import tarfile
import numpy as np

from infer_with_fiona import paths

sys.path.insert(0, str(paths.REPO_ROOT / 'scripts' / '8_populations'))
import pop_rate as PR                                                        # noqa: E402
import populations as POP                                                    # noqa: E402

DS = paths.DATA_DIR / 'paper' / 'sidm'
DP = paths.DATA_DIR / 'paper' / 'populations'
MODELS = ('popIII', 'Q3_d', 'Q3_nod')
LAB = '{} (Klein+16 catalog), 4 yr'
# values in paper2_dm_constraints.tex (Section sec:sidm_collapse and Discussion), for the check below
PAPER = dict(n_gwtc=273, o4=46, aplus=750, tau_xi0=(0.001, 0.02), tau_xi1=(0.01, 0.26), interp=0.05, boot=0.06,
             mcut=(1.2, 1.4), v_mcut=(25, 35), cap=0.20, q=0.06, low_frac=0.20, low_share=0.05)


def grid(det, xi):
    R = np.load(DS / f'pop_rate_grid_{det}_xi{xi}.npz')
    assert np.allclose(R['RHO'], PR.RHO) and np.allclose(R['SM'], PR.SM)
    return dict(MS=R['grid_MS'], ZS=R['grid_ZS'], T=R['grid_T'], V=np.ones_like(R['grid_T']))


def event_tau(G, Q):
    return PR.event_tau(G, Q['m1z'] + Q['m2z'], Q['z'], Q['snr'])[0]


def ligo_sizes():
    g = POP.gwtc_events()
    return dict(n_gwtc=len(g['z']), o4=POP.ligo_forecast('o4')['w'].sum(), aplus=POP.ligo_forecast('aplus')['w'].sum())


def mean_tau(cat, s=1e2):
    q = int(np.argmin(abs(PR.SM - s)))
    out = {}
    for xi in (0, 1):
        G = grid('LISA', xi)
        for m in MODELS:
            t = event_tau(G, cat[m])
            out[(xi, m)] = float((cat[m]['w'] * t[:, q]).sum() / cat[m]['w'].sum())
    return out, PR.SM[q]


def loo():
    """Leave-one-out |relative error| of tau per (det, xi, axis, node): median, 90%, max (check A4, ln chi axis)."""
    SMQ = [int(np.argmin(abs(PR.SM - s))) for s in (30, 100, 300)]
    rows = []
    for det in ('LIGO', 'LISA'):
        for xi in (0, 1):
            G = grid(det, xi)
            for ax, name in ((0, 'M'), (1, 'z_S')):
                key = 'MS' if ax == 0 else 'ZS'
                n = len(G[key])
                for i in range(1, n - 1):
                    keep = np.arange(n) != i
                    H = dict(G); H[key] = G[key][keep]
                    for k in ('T', 'V'):
                        H[k] = np.take(G[k], np.where(keep)[0], axis=ax)
                    other = G['ZS'] if ax == 0 else G['MS']
                    errs = []
                    for j, o in enumerate(other):
                        m, z = (G['MS'][i], o) if ax == 0 else (o, G['ZS'][i])
                        for r in (8, 30, 100, 300, 1000, 3000):
                            if det == 'LIGO' and r > 300:
                                continue
                            ir = int(np.argmin(abs(PR.RHO - r)))
                            t_true = G['T'][(i, j) if ax == 0 else (j, i)][ir]
                            t_int, _ = PR.event_tau(H, np.array([m]), np.array([z]), np.array([PR.RHO[ir]]))
                            for q in [-1] + SMQ:
                                if t_true[q] > 1e-3 * t_true[-1] and t_true[q] > 0:
                                    errs.append(t_int[0, q] / t_true[q] - 1)
                    e = np.abs(errs)
                    rows.append(dict(det=det, xi=xi, axis=name, node=G[key][i], med=np.median(e),
                                     p90=np.percentile(e, 90), max=e.max()))
    return rows


def bootstrap(cat, n_boot=300, seed=3):
    """16-84% of the limit over bootstrap resamplings of the drawn LISA events (check A9, LISA first: same draws)."""
    rng = np.random.default_rng(seed)
    out = {}
    for xi in (0, 1):
        G = grid('LISA', xi)
        for m in MODELS:
            Q = cat[m]
            p = 1 - np.exp(-event_tau(G, Q)); w = Q['w']
            N = (w[:, None] * p).sum(0); j = np.where(N > 3)[0]
            lim0 = PR.SM[j[0]] if len(j) else np.inf
            lim = []
            for _ in range(n_boot):
                k = rng.integers(0, len(w), len(w))
                Nb = (w[k, None] * p[k]).sum(0); j = np.where(Nb > 3)[0]
                lim.append(PR.SM[j[0]] if len(j) else np.inf)
            lim = np.array(lim); fin = np.isfinite(lim)
            out[(xi, m)] = dict(lim=lim0, found=fin.mean(),
                                lo=np.percentile(lim[fin], 16) if fin.any() else np.nan,
                                hi=np.percentile(lim[fin], 84) if fin.any() else np.nan)
    return out


def mass_cut():
    out = {}
    C = np.load(DS / 'pop_rate_mcut1e10_LISA.npz')
    for xi in (0, 1):
        R = np.load(DP / f'pop_rate_LISA_xi{xi}.npz')
        for m in MODELS:
            l0 = float(R[f'{LAB.format(m)}__sig_lim'])
            l1, v1 = float(C[f'xi{xi}__{LAB.format(m)}__sig_lim']), float(C[f'xi{xi}__{LAB.format(m)}__v_lim'])
            out[(xi, m)] = dict(lim=l0, lim_cut=l1, ratio=l1 / l0, v_cut=v1, v=float(R[f'{LAB.format(m)}__v_lim']))
    return out


def cap_share(cat):
    S = np.load(DS / 'pop_cap_share_LISA.npz')
    MS, ZS = list(S['MS']), list(S['ZS'])
    out = {}
    for xi in (0, 1):
        G = grid('LISA', xi)
        for m in MODELS:
            Q = cat[m]; mtz = Q['m1z'] + Q['m2z']
            t = event_tau(G, Q)[:, -1]
            im = [int(np.argmin(abs(np.log(np.array(MS) / x)))) for x in mtz]
            iz = [int(np.argmin(abs(np.array(ZS) - z))) for z in Q['z']]
            ir = [int(np.argmin(abs(np.log(PR.RHO / s)))) for s in Q['snr']]
            f = S[f'share_xi{xi}'][im, iz, ir]
            out[(xi, m)] = float((Q['w'] * t * f).sum() / (Q['w'] * t).sum())
    return out


def mass_ratio():
    """check A5: d_det and sum b_max^2 at q = 0.3 against q = 1, and the q = 1 rerun against the grid slice."""
    THR = 16.2513408139562
    B = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 30, 50])[:13]

    def bmax(d, rho):
        out = np.zeros(d.shape[0])
        for i in range(d.shape[0]):
            k = np.where(np.nan_to_num(d[i, :13]) * rho ** 2 >= THR)[0]
            if len(k):
                out[i] = B[k.max()]
        return out
    out = {}
    with tarfile.open(DP / 'bgo_pop.tar.gz') as tf:
        for det, m, z, rho in (('LISA', '1e+06', 3, 300.0), ('LIGO', '60', 0.5, 20.0)):
            g = np.load(io.BytesIO(tf.extractfile(f'bgo_pop/{det}_M{m}_z{z:g}_xi0_z4.npz').read()), allow_pickle=True)
            a = np.load(DS / f'q1_{det}_M{m}_z{z:g}_xi0_z4.npz'); c = np.load(DS / f'q0.3_{det}_M{m}_z{z:g}_xi0_z4.npz')
            ok = a['done'] & c['done'] & g['done'] & (np.nan_to_num(g['d_det'][:, 5]) > 0)
            r1 = np.nan_to_num(a['d_det'][ok]) / np.nan_to_num(g['d_det'][ok]).clip(1e-300)
            rq = np.nan_to_num(c['d_det'][ok]) / np.nan_to_num(a['d_det'][ok]).clip(1e-300)
            sel = np.nan_to_num(a['d_det'][ok]) * rho ** 2 > THR / 10
            b1, b3 = bmax(a['d_det'][ok], rho), bmax(c['d_det'][ok], rho)
            s = b1 > 0
            out[det] = dict(rerun=np.median(r1[sel]), dd=np.median(rq[sel]), dd16=np.percentile(rq[sel], 16),
                            dd84=np.percentile(rq[sel], 84), bmax2=np.sum(b3[s] ** 2) / np.sum(b1[s] ** 2), rho=rho)
    return out


def low_mass(cat):
    Q = cat['popIII']; mtz = Q['m1z'] + Q['m2z']; w = Q['w']; lo = mtz < 1e4
    out = dict(frac=w[lo].sum() / w.sum())
    for xi in (0, 1):
        G = grid('LISA', xi)
        p = 1 - np.exp(-event_tau(G, Q))
        N = (w[:, None] * p).sum(0)
        sh = (w[lo, None] * p[lo]).sum(0) / np.where(N > 0, N, np.inf)
        k = PR.SM <= 1e3
        out[xi] = dict(all=sh[-1], max_le_1e3=np.nanmax(sh[k & (N > 0)]))
    return out


def make(verbose=True):
    cat = {m: POP.lisa_catalog(m) for m in MODELS}
    L = ligo_sizes()
    mt, s_used = mean_tau(cat)
    lo = loo()
    bs = bootstrap(cat)
    mc = mass_cut()
    cs = cap_share(cat)
    mr = mass_ratio()
    lm = low_mass(cat)

    t0 = [mt[(0, m)] for m in MODELS]; t1 = [mt[(1, m)] for m in MODELS]
    zrows = [r for r in lo if r['axis'] == 'z_S']; mrows = [r for r in lo if r['axis'] == 'M']
    bdev = [max(abs(v['lo'] / v['lim'] - 1), abs(v['hi'] / v['lim'] - 1)) for v in bs.values() if np.isfinite(v['lim'])]
    rat = [v['ratio'] for v in mc.values() if np.isfinite(v['lim'])]
    vcut = [v['v_cut'] for v in mc.values() if np.isfinite(v['lim'])]
    cap = max(cs.values())
    qdev = max(abs(v['bmax2'] - 1) for v in mr.values())
    lowsh = max(lm[0]['max_le_1e3'], lm[1]['max_le_1e3'], lm[0]['all'], lm[1]['all'])
    r2 = lambda x: float(f'{x:.2g}')
    checks = {
        '273 GWTC BBHs': L['n_gwtc'] == PAPER['n_gwtc'],
        '46 and 750 detected per year': (round(L['o4']), round(L['aplus'])) == (PAPER['o4'], PAPER['aplus']),
        'mean tau 0.001-0.02 (xi_core = 0)': (float(f'{min(t0):.1g}'), float(f'{max(t0):.1g}')) == PAPER['tau_xi0'],
        'mean tau 0.01-0.26 (xi_core = 1)': (float(f'{min(t1):.1g}'), r2(max(t1))) == PAPER['tau_xi1'],
        'interpolation within 5% (leave-one-out max, all nodes)': max(r['max'] for r in lo) <= PAPER['interp'],
        'resampling < 6%': max(bdev) < PAPER['boot'],
        'mass cut 1e10: limits weaker by 1.2-1.4': (round(min(rat), 1), round(max(rat), 1)) == PAPER['mcut'],
        'mass cut 1e10: <v> ~ 25-35 km/s (to 5 km/s)': (5 * round(min(vcut) / 5), 5 * round(max(vcut) / 5))
                                                       == PAPER['v_mcut'],
        'b_max cap: up to ~20%': round(cap, 1) == PAPER['cap'],
        'mass ratio 0.3: < 6%': qdev < PAPER['q'],
        '20% of popIII below 1e4 Msun': round(lm['frac'], 1) == PAPER['low_frac'],
        '... contributing < 5% of N_lens': lowsh < PAPER['low_share'],
    }
    if verbose:
        print(f'LIGO populations: GWTC {L["n_gwtc"]} BBHs (p_astro > 0.5), O4 {L["o4"]:.1f}/yr, A+ {L["aplus"]:.1f}/yr '
              f'detected (paper: 273, 46, 750)')
        print(f'mean tau per LISA event at sigma/m = {s_used:.3g} cm^2/g:')
        for xi in (0, 1):
            print(f'  xi_core {xi}: ' + ', '.join(f'{m} {mt[(xi, m)]:.3g}' for m in MODELS))
        print('  (paper: 0.001-0.02 for xi_core = 0, 0.01-0.26 for xi_core = 1)')
        print('leave-one-out interpolation error |tau_int/tau - 1| (node removed: twice the grid spacing):')
        for r in lo:
            print(f'  {r["det"]} xi{r["xi"]} drop {r["axis"]} node {r["node"]:g}: median {r["med"]:.2f}, 90% {r["p90"]:.2f}, '
                  f'max {r["max"]:.2f}')
        print(f'  z_S axis: max {max(r["max"] for r in zrows):.2f} (median of medians {np.median([r["med"] for r in zrows]):.2f})'
              f', ln M axis: max {max(r["max"] for r in mrows):.2f} (median of medians {np.median([r["med"] for r in mrows]):.2f})'
              f' (paper: accurate to 5%)')
        print('bootstrap of the LISA events (300 resamplings): limit [16-84%]')
        for (xi, m), v in bs.items():
            print(f'  xi{xi} {m}: {v["lim"]:.3g} [{v["lo"]:.3g}-{v["hi"]:.3g}], limit in {v["found"]:.0%} of resamplings')
        print(f'  largest change of the limits {max(bdev):.1%} (paper: < 6%)')
        print('M200 cut 1e10 Msun against 3.2e10:')
        for (xi, m), v in mc.items():
            print(f'  xi{xi} {m}: limit {v["lim"]:.3g} -> {v["lim_cut"]:.3g} (x{v["ratio"]:.2f}), <v> {v["v"]:.0f} -> '
                  f'{v["v_cut"]:.0f} km/s')
        print(f'  weaker by {min(rat):.2f}-{max(rat):.2f}, <v> {min(vcut):.1f}-{max(vcut):.1f} km/s (paper: 1.2-1.4, 25-35)')
        print('share of tau (all collapsed) from cells at the b = 20 xi_0 cap:')
        for (xi, m), v in cs.items():
            print(f'  xi{xi} {m}: {v:.3f}')
        print(f'  largest {cap:.1%} (paper: up to about 20%)')
        for det, v in mr.items():
            print(f'mass ratio, {det} (rho {v["rho"]:g}): q = 1 rerun / grid d_det {v["rerun"]:.3f}; q = 0.3 / q = 1 d_det '
                  f'median {v["dd"]:.2f} [16-84%: {v["dd16"]:.2f}-{v["dd84"]:.2f}]; sum b_max^2 ratio {v["bmax2"]:.2f}')
        print(f'  largest change of sum b_max^2 {qdev:.1%} (paper: < 6%)')
        print(f'popIII: {lm["frac"]:.1%} of the detected events have M_tot,z < 1e4 Msun (paper: 20%); their share of N_lens: '
              + ', '.join(f'xi{xi} {lm[xi]["all"]:.1%} (all collapsed), up to {lm[xi]["max_le_1e3"]:.1%} for sigma/m <= 1e3'
                          for xi in (0, 1)) + ' (paper: < 5%)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return dict(ligo=L, mean_tau=mt, loo=lo, boot=bs, mcut=mc, cap=cs, q=mr, low=lm), checks


if __name__ == '__main__':
    _, checks = make()
    print('all match paper:', all(checks.values()))
