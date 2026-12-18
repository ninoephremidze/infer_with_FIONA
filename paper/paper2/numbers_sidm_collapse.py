"""Paper II, collapsed SIDM halos (Sections lens_profiles, mass_scans, sidm_collapse and Conclusions): the lens
checks of the inference, the detectability of collapsed halos (Fig. sidm_collapse_detect_psdfix), and the conditional
lower bound on sigma/m from one lens identified as collapsed.

 1. R_E/r_s ~ 0.002-0.006 for the injected halos, and kappa by 0.1-3 or c200 between 10 and 60 changes the deflection
    within 3 R_E by less than 1% (scripts/7_sidm_collapse/collapse_lens_checks.py, output shipped in
    data/paper/sidm/collapse_lens_checks.npz).
 2. The cusp holds about 4-11% of the halo mass: f_central = M_central(<s)/M_TNFW(<r200) (sidm_collapse.collapsed_profile)
    of the injected halos (item 1), with the range over all halos of the detectability scan for comparison.
 3. bGO agrees with FIONA to within 4% in b_max where both are converged: the overlap cells of post_ext.py
    (val__det_3sig, FIONA converged and uncapped, w'max >= 100), at all five lens redshifts and at the halfway slice.
 4. Detectability at b = xi_0, halo halfway to the source (the slice of Fig. sidm_collapse_detect_psdfix):
    the uncollapsed halos give Delta chi^2 <~ 1e-6 for LIGO; the collapsed ones pass 16.3 from M200 ~ 1e4 (xi_core = 0)
    and 7e2 (xi_core = 1) for LIGO; Delta chi^2 levels off at ~180, a fifth of rho^2 = 32^2; LISA detects from
    M200 ~ 2e5-6e7 (xi_core = 1) and 6e5-3e8 (xi_core = 0), out to b_max ~ 4-20 xi_0; sigma(xi_core) falls to
    0.07-0.2 for the 1e5 and 1e6 binaries at M200 ~ 6e7-1e9 (xi_core = 0). The onset is printed both as the first
    detected grid node and as the log-interpolated crossing between grid nodes.
 5. If collapsed: sigma/m >~ 90-180 cm^2/g at <v> ~ 0.4-1 km/s for M_Lz = 30-1000 (scripts/7_sidm_collapse/lower_bound.py
    on the shipped SIDM scan posteriors, 5th percentile of sigma_c and median <v>).

Inputs (committed): data/sidm_collapse/post_collapse_*.npz, data/paper/sidm_collapse_ext/post_collapse_*.npz,
data/paper/sidm/collapse_lens_checks.npz, data/paper/populations/halo_map.npz,
results/posteriors/fiona/SIDM_glworia_repro_mlz{30,100,300,1000}_xi{0,1}_..._0.npz
  python paper/paper2/numbers_sidm_collapse.py          (about 30 s)
"""
import importlib.util
import numpy as np

from infer_with_fiona import paths

D0 = paths.DATA_DIR / 'sidm_collapse'
D = paths.DATA_DIR / 'paper' / 'sidm_collapse_ext'
LISA = ('SMBHB_1e4', 'SMBHB_1e5', 'SMBHB_1e6', 'SMBHB_1e7')
RHO_LIGO = 32.0                    # native SNR of the LIGO benchmark (Fig. sidm_collapse_detect_psdfix legend)
SIG_PRIOR = 1 / np.sqrt(12)
# values in paper2_dm_constraints.tex, for the check below
PAPER = dict(uE=(0.002, 0.006), kc=0.01, cusp=(4, 11), bgo=0.04, ref=1e-6, on_ligo=(1e4, 7e2), plateau=180,
             frac=0.2, on_xi1=(2e5, 6e7), on_xi0=(6e5, 3e8), bmax=(4, 20), sig_xi=(0.07, 0.2), sig_m=(6e7, 1e9),
             lower=(90, 180), v=(0.4, 1))


def _load(rel):
    spec = importlib.util.spec_from_file_location(rel.split('/')[-1][:-3], str(paths.REPO_ROOT / rel))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _r1(x):
    return float(f'{x:.0e}')


def detectability():
    rows = {}
    for name in ('BBH_30',) + LISA:
        for xi in (0, 1):
            P = dict(np.load(D / f'post_collapse_{name}_xi{xi}.npz'))
            P0 = np.load(D0 / f'post_collapse_{name}_xi{xi}.npz')
            jm = [int(np.argmin(abs(np.log(P0['M200'] / m)))) for m in P['M200']]
            okm = np.array([abs(np.log(P0['M200'][j] / m)) < 1e-6 for j, m in zip(jm, P['M200'])])
            M, b = P['M200'], list(np.round(P['b_xi0'], 3))
            iz, k1 = len(P['z_L']) // 2, b.index(1.0)
            thr = float(P['det_3sig__thr'])
            dd = np.where(P['conv_det'][iz], P['d_det'][iz], np.nan)[:, k1]
            ref = np.where(P0['conv_det'][iz, :, k1], P0['dchi2_ref_fixed'][iz, :, k1], np.nan)
            sig = np.where(P0['conv_sig'][iz, :, k1], P0['sig'][iz, :, k1, 0, 3], np.nan)[jm]
            sig[~okm] = np.nan
            det = np.where(dd >= thr)[0]
            first = M[det[0]] if len(det) else np.nan
            interp = np.nan
            if len(det) and det[0] > 0 and np.isfinite(dd[det[0] - 1]) and dd[det[0] - 1] > 0:
                j = det[0]
                interp = np.exp(np.interp(np.log(thr), np.log(dd[j - 1:j + 1]), np.log(M[j - 1:j + 1])))
            bm, fl = P['det_3sig__b_max'][iz], P['det_3sig__flag'][iz]
            bm = np.where((fl == 9) | (fl == 7) | (bm <= 0), np.nan, bm)
            sd = np.where(dd >= thr, sig, np.nan)
            low = np.isfinite(sd) & (sd < SIG_PRIOR)
            val, bmall = P['val__det_3sig'], P['det_3sig__b_max']
            ov = np.isfinite(val) & (bmall > 0)
            rel = np.abs(val[ov] / bmall[ov] - 1)
            relh = np.abs(val[iz][ov[iz]] / bmall[iz][ov[iz]] - 1)
            rows[(name, xi)] = dict(first=first, interp=interp, dmax=np.nanmax(dd), ref=np.nanmax(ref),
                                    bmax=np.nanmax(bm), sig_low=(M[low], sd[low]), f_central=P0['f_central'],
                                    bgo_n=int(ov.sum()), bgo_max=rel.max() if ov.any() else np.nan,
                                    bgo_med=np.median(rel) if ov.any() else np.nan,
                                    bgo_half_max=relh.max() if len(relh) else np.nan)
    return rows


def make(verbose=True):
    C = np.load(paths.DATA_DIR / 'paper' / 'sidm' / 'collapse_lens_checks.npz')
    j100 = list(C['MASSES']).index(100)
    uE100 = C['u_E'][:, j100]
    kc = max(np.max(C[f'dk_xi{xi}'][list(C['K_FACTORS']).index(f), 0]) for xi in (0, 1) for f in (0.1, 0.3, 3.0))
    kc = max(kc, max(np.max(C[f'dc_xi{xi}'][:, 0]) for xi in (0, 1)))
    cusp = 100 * C['f_central']
    R = detectability()
    lb = _load('scripts/7_sidm_collapse/lower_bound.py')
    lrows, _ = lb.run(verbose=False)
    low = [r['lower'] for r in lrows]; vmed = [r['v'][1] for r in lrows]

    lig = {xi: R[('BBH_30', xi)] for xi in (0, 1)}
    on1 = [R[(n, 1)]['first'] for n in LISA]; on0 = [R[(n, 0)]['first'] for n in LISA]
    on1i = [R[(n, 1)]['interp'] for n in LISA]; on0i = [R[(n, 0)]['interp'] for n in LISA]
    bmx = [R[(n, xi)]['bmax'] for n in LISA for xi in (0, 1)]
    sl = [R[(n, 0)]['sig_low'] for n in ('SMBHB_1e5', 'SMBHB_1e6')]
    sl_m = np.concatenate([s[0] for s in sl]); sl_s = np.concatenate([s[1] for s in sl])
    sl_other = [len(R[(n, xi)]['sig_low'][0]) for n in ('SMBHB_1e4', 'SMBHB_1e7', 'BBH_30') for xi in (0, 1)] + \
               [len(R[(n, 1)]['sig_low'][0]) for n in ('SMBHB_1e5', 'SMBHB_1e6')]
    bgo_all = max(r['bgo_max'] for r in R.values() if r['bgo_n'])
    bgo_half = max(r['bgo_half_max'] for r in R.values() if np.isfinite(r['bgo_half_max']))
    plateau = [lig[0]['dmax'], lig[1]['dmax']]
    fdet = np.concatenate([R[k]['f_central'].ravel() for k in R])
    checks = {
        'R_E/r_s ~ 0.002-0.006 (M_Lz = 100 halos)': (round(uE100[0], 3), round(uE100[1], 3)) == PAPER['uE'],
        'kappa 0.1-3, c200 10-60: < 1% within 3 R_E': kc < PAPER['kc'],
        'cusp 4-11% of the halo mass (injected halos)': (int(cusp.min()), round(cusp.max())) == PAPER['cusp'],
        'bGO vs FIONA b_max within 4% (all lens redshifts)': bgo_all <= PAPER['bgo'],
        'LIGO uncollapsed Delta chi^2 <~ 1e-6': _r1(max(lig[0]['ref'], lig[1]['ref'])) <= PAPER['ref'],
        'LIGO onset 1e4 / 7e2 (interpolated crossing)': (_r1(lig[0]['interp']), _r1(lig[1]['interp'])) == PAPER['on_ligo'],
        'Delta chi^2 levels off at ~180': round(np.mean(plateau), -1) == PAPER['plateau'],
        '... about a fifth of rho^2': round(np.mean(plateau) / RHO_LIGO ** 2, 1) == PAPER['frac'],
        'LISA onset 2e5-6e7 (xi_core = 1, first detected node)': (_r1(min(on1)), _r1(max(on1))) == PAPER['on_xi1'],
        'LISA onset 6e5-3e8 (xi_core = 0, first detected node)': (_r1(min(on0)), _r1(max(on0))) == PAPER['on_xi0'],
        'b_max ~ 4-20 xi_0': (round(min(bmx)), round(max(bmx))) == PAPER['bmax'],
        'sigma(xi_core) 0.07-0.2 at M200 6e7-1e9 (1e5, 1e6, xi_core = 0), above the prior width elsewhere':
            (round(sl_s.min(), 2), round(sl_s.max(), 1)) == PAPER['sig_xi']
            and (_r1(sl_m.min()), _r1(sl_m.max())) == PAPER['sig_m'] and sum(sl_other) == 0,
        'lower bound 90-180 cm^2/g (M_Lz 30-1000)': (round(min(low), -1), round(max(low), -1)) == PAPER['lower'],
        '<v> ~ 0.4-1 km/s': (round(min(vmed), 1), round(max(vmed))) == PAPER['v'],
    }
    if verbose:
        print('injected collapsed halos (M_Lz = 3-1000 Msun):')
        for a, xi in enumerate((0, 1)):
            print(f'  xi_core {xi}: R_E/r_s ' + ', '.join(f'{x:.4f}' for x in C['u_E'][a])
                  + ' | f_central ' + ', '.join(f'{x:.3f}' for x in C['f_central'][a]))
        print(f'R_E/r_s at M_Lz = 100: {uE100[0]:.4f} (xi_core 0), {uE100[1]:.4f} (xi_core 1); over the scan '
              f'{C["u_E"].min():.4f}-{C["u_E"].max():.4f} (paper: 0.002-0.006)')
        for xi in (0, 1):
            print(f'  M_Lz = 100, xi_core {xi}: max |dalpha/alpha| for x <= 3: kappa x(0.1, 0.3, 3, 10, 100) '
                  + ', '.join(f'{d:.1e}' for d in C[f'dk_xi{xi}'][:, 0]) + '; c200 (10, 15, 20, 45, 60) '
                  + ', '.join(f'{d:.1e}' for d in C[f'dc_xi{xi}'][:, 0]))
        print(f'  largest change for kappa x0.1-3 and c200 10-60 within 3 R_E: {kc:.1e} (paper: < 1%)')
        print(f'cusp mass fraction: injected halos {cusp.min():.1f}-{cusp.max():.1f}% (paper: about 4-11%); all halos of '
              f'the detectability scan {100 * np.nanmin(fdet):.1f}-{100 * np.nanmax(fdet):.1f}%')
        print('bGO vs FIONA b_max (det 3 sigma) on the overlap cells:')
        for (n, xi), r in R.items():
            if r['bgo_n']:
                print(f'  {n} xi{xi}: {r["bgo_n"]} cells, median {r["bgo_med"]:.3f}, max {r["bgo_max"]:.3f} '
                      f'(halfway slice max {r["bgo_half_max"]:.3f})')
        print(f'  max over all lens redshifts {bgo_all:.3f}, over the halfway slice {bgo_half:.3f} (paper: within 4%)')
        print('detectability at b = xi_0, halfway slice:')
        for (n, xi), r in R.items():
            print(f'  {n} xi{xi}: onset first node {r["first"]:.3g}, interpolated {r["interp"]:.3g}; max Delta chi^2 '
                  f'{r["dmax"]:.4g}; uncollapsed max {r["ref"]:.2g}; max b_max {r["bmax"]:.3g}')
        print(f'LIGO: uncollapsed <= {max(lig[0]["ref"], lig[1]["ref"]):.2g}; onset (interpolated) '
              f'{lig[0]["interp"]:.3g} / {lig[1]["interp"]:.3g}, (first node) {lig[0]["first"]:.3g} / {lig[1]["first"]:.3g} '
              f'(paper: 1e4 / 7e2); plateau {plateau[0]:.0f} / {plateau[1]:.0f} = {np.mean(plateau) / RHO_LIGO ** 2:.2f} rho^2')
        print(f'LISA onset, first detected node: xi_core 1 {min(on1):.2g}-{max(on1):.2g}, xi_core 0 {min(on0):.2g}-'
              f'{max(on0):.2g}; interpolated: {min(on1i):.2g}-{max(on1i):.2g}, {min(on0i):.2g}-{max(on0i):.2g} '
              f'(paper: 2e5-6e7, 6e5-3e8); b_max {min(bmx):.1f}-{max(bmx):.1f} xi_0 (paper: 4-20)')
        print(f'sigma(xi_core) below the prior width (detected halos): 1e5/1e6 xi_core 0 at M200 {sl_m.min():.2g}-'
              f'{sl_m.max():.2g}, sigma {sl_s.min():.3f}-{sl_s.max():.3f}; other sources/xi_core: {sum(sl_other)} halos '
              f'(paper: 0.07-0.2 at 6e7-1e9)')
        print('conditional lower bound (5th percentile of sigma_c, median <v>):')
        for r in lrows:
            print(f'  xi_core {r["xi"]} M_Lz {r["MLz"]:5d}: sigma/m > {r["lower"]:.3g} cm^2/g at <v> {r["v"][1]:.2f} km/s')
        print(f'  sigma/m > {min(low):.0f}-{max(low):.0f} at <v> {min(vmed):.2f}-{max(vmed):.2f} km/s (paper: 90-180, 0.4-1)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return dict(lens=C, detect=R, lower=lrows), checks


if __name__ == '__main__':
    _, checks = make()
    print('all match paper:', all(checks.values()))
