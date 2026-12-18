"""Paper II, Section sec:cdm (Cold-dark-matter halos): the numbers of the text that Fig. cdm_nfw_fisher does not print,
from the shipped detectability results of NFW halos on the Diemer & Joyce (2019) c-M relation. Port of the scratch
printer claude_scratch_tools/cdm_imr_text/cdm_numbers.py, plus the checks of the text that it did not cover, and of
claude_scratch_tools/rate_audit/audit5.py (one-redshift optical-depth estimate, quoted in Section sec:ula).

As in the figure, everything is for the lens halfway to the source in comoving distance (z_L index 2 of the five
lens redshifts), only halos converged between the two FIONA quadrature schedules are used, and LISA Delta chi^2 is the
one with the intrinsic parameters refit (d_int). Detection: likelihood-ratio test at 3 sigma, Delta chi^2 >= 14.2.

  D6   convergence: every LIGO halo; LISA up to M200 ~ 1e10-1e12 Msun depending on the binary. Computed: the largest
       M200 below which every halo is converged for 0.3 <= b/r_F <= 3 (from 1e6 Msun up, as cdm_numbers.py).
  D12  "at M200 ~ 1e8 Msun out to b_max ~ 0.3-0.6 r_F" (1e5 and 1e6 binaries, 3 sigma).
  D13  "varying the chirp mass, the mass ratio, and the spin in the unlensed fit lowers Delta chi^2 by 3% and 16-21%"
       (1 - d_int / dchi2_fixed at b = r_F, for every converged detected halo, as cdm_numbers.py: up to 1e10 Msun for
       the 1e5 binary and 5.6e10 Msun for the 1e6 binary. With M200 <= 3.3e10 only, the 1e6 range is 17-21%).
  D14  "b_max growing to about 2-2.5 r_F at 1e10 Msun" with both criteria (3 sigma and B >= 100).
  D16  "r_F is only 3-60 pc, depending on the source and the lens redshift" (all four binaries, all five z_L).
  D18  "About two-thirds of it [tau] comes from halos of 1e8-1e9 Msun" (share of the tau integral, M200 <= 3.3e10).
  D21  "sigma(ln c200), marginalized over the halo mass, exceeds 3 for every detected halo" (intrinsic parameters
       marginalized, b = r_F, M200 <= 3.3e10 as in Fig. cdm_nfw_fisher (c). Also printed at b = 0.3 r_F and for the
       converged detected halos above 3.3e10).
  D24  sigma(ln c200) at fixed M200 "below the scatter of the c-M relation, 0.37, for nearly all detected halos".
  F15  Section sec:ula: the one-redshift estimate of tau (integrand at the middle z_L times chi_S/2) "agrees with the
       full integral to within 30% for CDM halos" (1e5 and 1e6 binaries, all three criteria, M200 <= 3.2e10).

Inputs (committed, data/cdm/): fiona_cdm_rate_post_SMBHB_{1e4,1e5,1e6,1e7}_imr.npz, fiona_cdm_LIGO_BBH_30_{steep_core,
cis_x2}.npz (see scripts/6_cdm_halos/README.md).
  python paper/paper2/numbers_cdm_halos.py
"""
import numpy as np

from infer_with_fiona import paths

D = paths.DATA_DIR / 'cdm'
NAMES = ['SMBHB_1e4', 'SMBHB_1e5', 'SMBHB_1e6', 'SMBHB_1e7']
DET = ['SMBHB_1e5', 'SMBHB_1e6']                # the two binaries that detect CDM halos at b = r_F
IZ = 2                                          # z_L halfway to the source in comoving distance
THR3 = 14.2
M_BC = 3.3e10                                   # M200 range of the text and of Fig. cdm_nfw_fisher (b), (c)
SIG_CM = 0.16 * np.log(10)                      # scatter of the c-M relation in ln c200
# values in paper2_dm_constraints.tex, for the checks below
PAPER = dict(conv=(1e10, 1e12), bmax_1e8=(0.3, 0.6), refit=(3, 16, 21), bmax_1e10=(2.0, 2.5), rF=(3, 60),
             frac_8_9='two-thirds', sig_marg=3.0, tau_onept=0.30)
trapz = getattr(np, 'trapezoid', None) or np.trapz


def _load(name):
    return np.load(D / f'fiona_cdm_rate_post_{name}_imr.npz')


def _conv_limit(ok, M):
    """Largest M200 below which every halo (from 1e6 Msun up) is converged."""
    bad = np.where(~ok & (M > 1e6))[0]
    return M[bad[0] - 1] if len(bad) else M[-1]


def tau_one_point(P, crit, z_s=3.0, m_cut=3.2e10):
    """Full five-z_L tau of Eq. cdm_tau and the one-z_L estimate (integrand at the middle z_L times chi_S/2), as
    claude_scratch_tools/rate_audit/audit5.py: Tinker et al. (2008) M200c mass function (colossus, planck18)."""
    from astropy.cosmology import Planck18 as C
    from colossus.cosmology import cosmology
    from colossus.lss import mass_function
    cosmology.setCosmology('planck18')
    M, zl, h = P['M200'], P['z_L'], C.h
    chi_s = C.comoving_distance(z_s).value
    bm, fl, sc = P[crit + '__b_max'], P[crit + '__flag'], P['rF_pc']
    per = []
    for iz, z in enumerate(zl):
        n = mass_function.massFunction(M * h, z, mdef='200c', model='tinker08', q_out='dndlnM') * h ** 3
        y = np.nan_to_num(np.where((fl[iz] == 9) | (M > m_cut), 0, n * np.pi * (bm[iz] * sc[iz] * 1e-6 * (1 + z)) ** 2))
        per.append(trapz(y, np.log(M)))
    x = np.concatenate([[0], C.comoving_distance(zl).value / chi_s, [1]])
    full = trapz(np.concatenate([[0], per, [0]]), x * chi_s)
    return full, 0.5 * chi_s * per[IZ]


def make(verbose=True):
    """Compute and print the numbers. Returns (values, ok)."""
    out = lambda *a: print(*a) if verbose else None
    v = {}
    # D6: convergence
    L1, L2 = (np.load(D / f'fiona_cdm_LIGO_BBH_30_{s}.npz') for s in ('steep_core', 'cis_x2'))
    v['ligo_conv_all'] = bool((np.abs(L1['dchi2'] - L2['dchi2']) <= 0.02 * np.abs(L2['dchi2'])).all())
    v['conv'] = {}
    for n in NAMES:
        P = _load(n); b = np.round(P['b_rF'], 3); kb = (b >= 0.3) & (b <= 3.0)
        v['conv'][n] = _conv_limit(P['conv'][IZ][:, kb].all(1), P['M200'])
    out(f'convergence: every LIGO halo converged: {v["ligo_conv_all"]}; LISA up to M200 = '
        + ', '.join(f'{v["conv"][n]:.2g} ({n})' for n in NAMES) + ' (paper: 1e10-1e12)')

    # D12, D13, D14, D21, D24 (detecting binaries)
    v['bmax_1e8'], v['refit'], v['bmax_1e10'], v['sig_marg'], v['sig_marg_03'], v['sig_fixM'] = {}, {}, {}, {}, {}, {}
    v['sig_marg_all'] = {}
    for n in DET:
        P = _load(n); M = P['M200']; b = list(np.round(P['b_rF'], 3)); k1, k0 = b.index(1.0), b.index(0.3)
        i8, i10 = int(np.argmin(abs(M - 1e8))), int(np.argmin(abs(M - 1e10)))
        v['bmax_1e8'][n] = float(P['LRT_3sig__b_max'][IZ, i8])
        v['bmax_1e10'][n] = (float(P['LRT_3sig__b_max'][IZ, i10]), float(P['Bayes_B100__b_max'][IZ, i10]))
        cv = P['conv'][IZ]
        d1 = np.where(cv[:, k1], P['d_int'][IZ, :, k1], np.nan)
        det_all = d1 >= THR3                                                     # every converged detected halo
        v['refit'][n] = 1 - d1[det_all] / P['dchi2_fixed'][IZ, det_all, k1]
        v['sig_marg_all'][n] = (M[det_all], P['sig'][IZ, det_all, k1, 1, 0])
        det = det_all & (M <= M_BC)
        v['sig_marg'][n] = P['sig'][IZ, det, k1, 1, 0]                           # sigma(ln c200), M200 marginalized
        d0 = np.where(cv[:, k0], P['d_int'][IZ, :, k0], np.nan)
        det0 = (d0 >= THR3) & (M <= M_BC)
        v['sig_marg_03'][n] = P['sig'][IZ, det0, k0, 1, 0]
        cs = P['conv_sig'][IZ, :, k1]
        v['sig_fixM'][n] = np.where(cs[det], P['sig'][IZ, det, k1, 1, 2], np.nan)  # sigma(ln c200 | M200)
        out(f'{n}: b_max(1e8) = {v["bmax_1e8"][n]:.2f} r_F (3 sigma); b_max(1e10) = {v["bmax_1e10"][n][0]:.2f} '
            f'(3 sigma), {v["bmax_1e10"][n][1]:.2f} (B >= 100) r_F; refit lowers Delta chi^2 by '
            f'{100 * v["refit"][n].min():.1f}-{100 * v["refit"][n].max():.1f}% ({det_all.sum()} converged detected halos '
            f'at b = r_F, up to {M[det_all].max():.2g})')
        out(f'   sigma(ln c200), M200 marginalized: min {v["sig_marg"][n].min():.2f} at b = r_F, '
            f'min {v["sig_marg_03"][n].min():.2f} at b = 0.3 r_F (M200 <= 3.3e10); above 3.3e10: '
            + (', '.join(f'{x:.2g} at {m:.2g}' for m, x in zip(*v['sig_marg_all'][n]) if m > M_BC) or 'none')
            + f'; sigma(ln c200 | M200) < {SIG_CM:.2f} for '
            f'{int(np.sum(v["sig_fixM"][n] < SIG_CM))} of {det.sum()} detected halos '
            f'({", ".join(f"{x:.2f}" for x in v["sig_fixM"][n])})')

    # D16: Fresnel radius
    rf = np.concatenate([_load(n)['rF_pc'].ravel() for n in NAMES])
    v['rF'] = (rf.min(), rf.max())
    out(f'r_F = {v["rF"][0]:.2f}-{v["rF"][1]:.1f} pc over all binaries and lens redshifts (paper: 3-60 pc)')

    # D18: share of tau from 1e8-1e9 Msun
    v['frac_8_9'] = {}
    for n in DET:
        P = _load(n); M, lnM, dt = P['M200'], np.log(P['M200']), P['LRT_3sig__dtau_dlnM']
        k = M <= M_BC; k89 = k & (M >= 1e8 * 0.999) & (M <= 1e9 * 1.001)
        v['frac_8_9'][n] = trapz(dt[k89], lnM[k89]) / trapz(dt[k], lnM[k])
    out('share of tau (3 sigma, M200 <= 3.3e10) from 1e8-1e9 Msun: '
        + ', '.join(f'{v["frac_8_9"][n]:.2f} ({n})' for n in DET) + ' (paper: about two-thirds)')

    # F15: one-redshift tau estimate
    v['tau_onept'] = {}
    for n in DET:
        P = _load(n)
        for c in ('LRT_3sig', 'Bayes_B100', 'LRT_5sig'):
            full, one = tau_one_point(P, c)
            v['tau_onept'][(n, c)] = one / full
            out(f'{n} {c}: tau five z_L {full:.3g}, one z_L {one:.3g}, ratio {one / full:.3f}')

    refit5 = np.concatenate([v['refit']['SMBHB_1e5']]); refit6 = v['refit']['SMBHB_1e6']
    lo, hi = np.log10(min(v['conv'].values())), np.log10(max(v['conv'].values()))
    checks = {
        'every LIGO halo converged': v['ligo_conv_all'],
        # the 1e7 binary converges up to 3.2e12, half a decade above the quoted 1e12
        'LISA converged up to 1e10-1e12': round(lo) == 10 and round(hi) == 12,
        'b_max ~ 0.3-0.6 r_F at 1e8': tuple(round(v['bmax_1e8'][n], 1) for n in DET) == PAPER['bmax_1e8'],
        'refit lowers Delta chi^2 by 3% and 16-21%': (round(100 * refit5.min()) == round(100 * refit5.max()) == 3
                                                      and (round(100 * refit6.min()), round(100 * refit6.max()))
                                                      == PAPER['refit'][1:]),
        'b_max ~ 2-2.5 r_F at 1e10 (both criteria)': all(1.75 <= x <= 2.55 for n in DET for x in v['bmax_1e10'][n])
                                                     and round(min(v['bmax_1e10'][n][0] for n in DET), 1) == 2.0
                                                     and round(max(v['bmax_1e10'][n][0] for n in DET), 1) == 2.5,
        'r_F 3-60 pc': (round(v['rF'][0]), round(v['rF'][1], -1)) == PAPER['rF'],
        # "two-thirds" would need about 0.67, the data give 0.56-0.61 ("more than half")
        'about two-thirds of tau from 1e8-1e9': all(abs(f - 2 / 3) < 0.05 for f in v['frac_8_9'].values()),
        'sigma(ln c200) marginalized over M200 > 3 (b = r_F)': all(x.min() > PAPER['sig_marg']
                                                                    for x in v['sig_marg'].values()),
        'sigma(ln c200 | M200) < 0.37 for nearly all detected': sum(np.sum(x < SIG_CM) for x in v['sig_fixM'].values())
                                                                >= sum(len(x) for x in v['sig_fixM'].values()) - 1,
        'one-z_L tau within 30% of the full integral': all(abs(r - 1) < PAPER['tau_onept']
                                                           for r in v['tau_onept'].values()),
    }
    for name, ok in checks.items():
        out(f'  {name}: matches paper: {ok}')
    return v, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
