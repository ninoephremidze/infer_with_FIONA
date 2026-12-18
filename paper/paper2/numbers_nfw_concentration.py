"""Paper II, Section sec:cdm, first paragraph: the halo mass M200 and concentration c200 of the kappa = 8 NFW lenses of
the LIGO mass scan, the 95% lower bound on c200 from the kappa posteriors, and the CDM concentration at these masses.

Each (kappa, M_Lz) of the NFW lens is a halo (M200, c200) at a lens redshift z_L. With xi_0 = r_s the Einstein radius of
M_L = M_Lz/(1+z_L), kappa = 4 rho_s r_s / Sigma_cr gives rho_s, and c200 solves
rho_s/rho_crit = (200/3) c^3 / [ln(1+c) - c/(1+c)], M200 = 4 pi rho_s r_s^3 [ln(1+c) - c/(1+c)]. Cosmology Planck18
(astropy), source at d_L = 500 Mpc, lens at z_L = 0.05 (halfway to the source in comoving distance, z_L = 0.0517,
rounded as in the paper). The CDM concentration is colossus' diemer19 c-M relation (200c) at the injected M200.

The paper's lower bounds were computed (2026-11-09) on a random subsample of 2000 posterior samples per run
(numpy default_rng(0)), which is reproduced here and checked. With all samples the bounds are 1-2% lower
(c200 > 6.1e3-8.5e3), which is printed too.

Inputs (committed): results/posteriors/fiona/NFW_glworia_repro_mlz{3,10,30,100,300,1000}_kappa8_y0.3_..._0.npz
  python paper/paper2/numbers_nfw_concentration.py
"""
import numpy as np
import astropy.units as u
from astropy.constants import G, c as C
from astropy.cosmology import Planck18 as COSMO, z_at_value
from scipy.optimize import brentq

from _posteriors import MASSES, load

KAPPA = 8.0
Z_L = 0.05                       # paper: "at z_L = 0.05"
MLZ_DATA = 300                   # bounds quoted up to this M_Lz (above it the M_Lz prior edge shapes the posterior)
N_SUB, SEED = 2000, 0            # subsample of the paper's numbers
# values in paper2_dm_constraints.tex (Section sec:cdm), for the check below
PAPER = dict(M200=(2e2, 6e4), c200_inj=(1.6e4, 6e3), c200_lower=(6.2e3, 8.6e3), c200_cdm=30)


def _mu(c):
    return np.log1p(c) - c / (1 + c)


def halo(kappa, mlz, z_l=Z_L, d_l_mpc=500.0):
    """(c200, M200 [Msun]) of NFW lenses with shape kappa and redshifted lens mass M_Lz [Msun] at z_l."""
    zs = float(z_at_value(COSMO.luminosity_distance, d_l_mpc * u.Mpc))
    g = (G / C ** 2).to(u.pc / u.Msun).value
    dl = COSMO.angular_diameter_distance(z_l).to(u.pc).value
    ds = COSMO.angular_diameter_distance(zs).to(u.pc).value
    dls = COSMO.angular_diameter_distance_z1z2(z_l, zs).to(u.pc).value
    kappa, mlz = np.atleast_1d(kappa).astype(float), np.atleast_1d(mlz).astype(float)
    rs = np.sqrt(4 * g * mlz * dl * dls / (ds * (1 + z_l)))                  # pc, xi_0 = r_s
    rhos = kappa * ds / (4 * np.pi * g * dl * dls) / (4 * rs)                 # Msun/pc^3
    ratio = rhos / COSMO.critical_density(z_l).to(u.Msun / u.pc ** 3).value
    c = np.array([brentq(lambda x: 200 / 3 * x ** 3 / _mu(x) - r, 1e-2, 1e9) for r in ratio])
    return c, 4 * np.pi * rhos * rs ** 3 * _mu(c)


def c200_cdm(m200, z_l=Z_L):
    from colossus.cosmology import cosmology
    from colossus.halo import concentration
    cosmology.setCosmology('planck18')
    return concentration.concentration(np.asarray(m200) * COSMO.h, '200c', z_l, model='diemer19')


def _same(x, ref):
    """x rounds to ref at ref's precision (2 significant digits for 6.2e3, 1 for 2e2)."""
    s = f'{ref:.1e}'.split('e')[0].rstrip('0').rstrip('.')
    nd = len(s.replace('.', '')) if '.' in s else 1
    return float(f'{x:.{nd - 1}e}') == float(f'{ref:.{nd - 1}e}')


def make(verbose=True):
    """Compute and print the numbers. Returns (rows, summary, ok): rows per M_Lz, summary of the quoted ranges, and
    whether all quoted numbers match the paper."""
    rows = []
    for m in MASSES:
        s, _ = load('NFW', KAPPA, mlz=m)
        k, mlz = np.asarray(s['lp']), np.asarray(s['MLz'])
        i = np.random.default_rng(SEED).choice(len(k), N_SUB, replace=False)
        ci, mi = halo(KAPPA, m)
        rows.append(dict(MLz=m, M200=mi[0], c200=ci[0], c200_cdm=float(c200_cdm(mi[0])),
                         lower_sub=np.percentile(halo(k[i], mlz[i])[0], 5),
                         lower_all=np.percentile(halo(k, mlz)[0], 5), n=len(k)))
    low = [r['lower_sub'] for r in rows if r['MLz'] <= MLZ_DATA]
    low_all = [r['lower_all'] for r in rows if r['MLz'] <= MLZ_DATA]
    summ = dict(M200=(rows[0]['M200'], rows[-1]['M200']), c200_inj=(rows[0]['c200'], rows[-1]['c200']),
                c200_lower=(min(low), max(low)), c200_lower_all=(min(low_all), max(low_all)),
                c200_cdm=(min(r['c200_cdm'] for r in rows), max(r['c200_cdm'] for r in rows)))
    checks = {
        'M200 range': all(_same(a, b) for a, b in zip(summ['M200'], PAPER['M200'])),
        'c200 of the injected lenses': all(_same(a, b) for a, b in zip(summ['c200_inj'], PAPER['c200_inj'])),
        'c200 95% lower bound, M_Lz <= 300': all(_same(a, b) for a, b in zip(summ['c200_lower'], PAPER['c200_lower'])),
        'CDM c200 ~ 30': round(float(np.median([r['c200_cdm'] for r in rows])), -1) == PAPER['c200_cdm'],
    }
    if verbose:
        print(f'NFW kappa = {KAPPA:g} lenses at z_L = {Z_L} (source at d_L = 500 Mpc)')
        print(' M_Lz    M200 [Msun]   c200 (inj)   c200 95% lower (2000 samples / all)   CDM c200 (diemer19)')
        for r in rows:
            print(f'{r["MLz"]:5d}   {r["M200"]:10.3g}   {r["c200"]:10.3g}   {r["lower_sub"]:12.3g} / {r["lower_all"]:8.3g}'
                  f'          {r["c200_cdm"]:6.1f}')
        print(f'M200 = {summ["M200"][0]:.2g}-{summ["M200"][1]:.2g} Msun, c200 = {summ["c200_inj"][0]:.2g}-'
              f'{summ["c200_inj"][1]:.2g} (paper: 2e2-6e4, 1.6e4-6e3)')
        print(f'c200 > {summ["c200_lower"][0]:.2g}-{summ["c200_lower"][1]:.2g} at 95% for M_Lz <= {MLZ_DATA} '
              f'(paper: 6.2e3-8.6e3), all samples: {summ["c200_lower_all"][0]:.2g}-{summ["c200_lower_all"][1]:.2g}')
        print(f'CDM c200 = {summ["c200_cdm"][0]:.0f}-{summ["c200_cdm"][1]:.0f} (paper: ~30)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return rows, summ, all(checks.values())


if __name__ == '__main__':
    _, _, ok = make()
    print('all match paper:', ok)
