"""Paper II, Section sec:mass_scans (What a single lensed event measures) and Section sec:pbh: credible intervals and
offsets of the LIGO inference posteriors that the text quotes but no figure or table prints.

  NFW (kappa = 8, y = 0.3):  "bounding it from below as kappa > 2.2 at 3 Msun and kappa > 6.3 at 300 Msun"
                             (2 sigma, the 2.275th percentile of kappa), and at 1000 Msun "the 1 sigma interval
                             6.4 <= kappa <= 8.9" (15.865th-84.135th percentiles).
  collapsed SIDM (xi_core = 0, M_Lz = 100, Fig. bayesian_lenses b):
                             "y is recovered within 0.3 sigma, and M_Lz lies 1.4 sigma below its injected value"
                             ((median - truth)/std as in Table tab:dm_constraints, M_Lz in log10). The paper now
                             quotes these in the SIDM row of tab:dm_constraints (table_dm_constraints.py), as -1.38 and
                             +0.33, and the mass offset as 1.4 sigma in the text.
  PBH (y = 0.3):             "the injected M_Lz = 100 Msun is recovered with a 2 sigma credible interval of
                             [41-128] Msun" and "at 1000 Msun the 2 sigma interval narrows to [723-1154] Msun"
                             (2.275th-97.725th percentiles of M_Lz).

Inputs (committed, results/posteriors/fiona/): NFW_..._mlz{3,300,1000}_kappa8_..._0.npz,
SIDM_..._mlz100_xi0_..._0.npz, PBH_..._mlz{100,1000}_..._0.npz.
  python paper/paper2/numbers_single_event.py
"""
import numpy as np

from _posteriors import Y_TRUE, load

TWO_SIG = (2.275, 97.725)
ONE_SIG = (15.865, 84.135)
# values in paper2_dm_constraints.tex, for the checks below
PAPER = dict(kappa_lo_3=2.2, kappa_lo_300=6.3, kappa_1sig_1000=(6.4, 8.9), sidm_y=0.3, sidm_mlz=-1.4,
             pbh_100=(41, 128), pbh_1000=(723, 1154))


def offset(x, truth):
    return (np.median(x) - truth) / np.std(x)


def make(verbose=True):
    """Compute and print the numbers. Returns (values, ok): a dict of the computed values and whether all match."""
    v = {}
    v['kappa_lo_3'] = np.percentile(load('NFW', 8, mlz=3)[0]['lp'], TWO_SIG[0])
    v['kappa_lo_300'] = np.percentile(load('NFW', 8, mlz=300)[0]['lp'], TWO_SIG[0])
    v['kappa_1sig_1000'] = tuple(np.percentile(load('NFW', 8, mlz=1000)[0]['lp'], ONE_SIG))
    s = load('SIDM', 0, mlz=100)[0]
    v['sidm_y'] = offset(s['y'], Y_TRUE)
    v['sidm_mlz'] = offset(np.log10(s['MLz']), np.log10(100))
    v['pbh_100'] = tuple(np.percentile(load('PBH', mlz=100)[0]['MLz'], TWO_SIG))
    v['pbh_1000'] = tuple(np.percentile(load('PBH', mlz=1000)[0]['MLz'], TWO_SIG))

    checks = {
        'NFW kappa > 2.2 at 3 Msun (2 sigma)': round(v['kappa_lo_3'], 1) == PAPER['kappa_lo_3'],
        'NFW kappa > 6.3 at 300 Msun (2 sigma)': round(v['kappa_lo_300'], 1) == PAPER['kappa_lo_300'],
        'NFW 6.4 <= kappa <= 8.9 at 1000 Msun (1 sigma)':
            tuple(round(x, 1) for x in v['kappa_1sig_1000']) == PAPER['kappa_1sig_1000'],
        # "within 0.3 sigma": the offset rounds to 0.3 (it is +0.33, so the claim holds at the quoted precision only)
        'SIDM y within 0.3 sigma': round(abs(v['sidm_y']), 1) <= PAPER['sidm_y'],
        'SIDM M_Lz 1.4 sigma low': round(v['sidm_mlz'], 1) == PAPER['sidm_mlz'],
        'PBH 2 sigma [41-128] at 100 Msun': tuple(round(x) for x in v['pbh_100']) == PAPER['pbh_100'],
        'PBH 2 sigma [723-1154] at 1000 Msun': tuple(round(x) for x in v['pbh_1000']) == PAPER['pbh_1000'],
    }
    if verbose:
        print(f'NFW kappa = 8: 2 sigma lower bound kappa > {v["kappa_lo_3"]:.3f} at 3 Msun (paper 2.2), '
              f'> {v["kappa_lo_300"]:.3f} at 300 Msun (paper 6.3)')
        print(f'NFW kappa = 8, 1000 Msun: 1 sigma interval {v["kappa_1sig_1000"][0]:.3f} <= kappa <= '
              f'{v["kappa_1sig_1000"][1]:.3f} (paper 6.4-8.9)')
        print(f'SIDM xi_core = 0, 100 Msun: y offset {v["sidm_y"]:+.3f} sigma (paper: within 0.3), log10 M_Lz offset '
              f'{v["sidm_mlz"]:+.3f} sigma (paper: 1.4 below)')
        print(f'PBH 2 sigma M_Lz interval: [{v["pbh_100"][0]:.1f}-{v["pbh_100"][1]:.1f}] at 100 Msun (paper [41-128]), '
              f'[{v["pbh_1000"][0]:.1f}-{v["pbh_1000"][1]:.1f}] at 1000 Msun (paper [723-1154])')
        for name, ok in checks.items():
            print(f'  {name}: matches paper: {ok}')
    return v, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
