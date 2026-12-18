"""Physical quantities of G26 collapsed halos on a (xi_core, z_L, delta, M200) grid, for the cross-section bounds.

delta = log10(c200 / c_DJ19(M200, z_L)) is the concentration offset (lognormal scatter SIG_C = 0.2 dex).
For each grid point: M_Lz(R_E) of the collapsed halo (Einstein-radius table from halo_map.py), d ln M_Lz / d ln M200,
the collapse threshold sigma_c = 200 / (k t_age) with k = rho_s sqrt(4 pi G rho_s r_s^2) (G26 t_c), and the mean
relative velocity <v> = (4/sqrt(pi)) 0.64 V_max of the initial NFW (Yang et al. 2024 nu_eff convention).
Cosmology Planck18 throughout, as sidm_collapse.nfw_halo and the injected halos.
Reads the Einstein-radius table data/paper/populations/halo_map.npz (halo_map.py; $HALO_MAP overrides)."""
import os, sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import astropy.units as un
from astropy.constants import G as G_, c as C_
from astropy.cosmology import Planck18 as COSMO
from colossus.cosmology import cosmology
from colossus.halo import concentration
from colossus.lss import mass_function

from infer_with_fiona import paths
HALO_MAP = os.environ.get('HALO_MAP', str(paths.DATA_DIR / 'paper' / 'populations' / 'halo_map.npz'))
cosmology.setCosmology('planck18')
SIG_C = 0.2
G_CGS, MSUN_G, PC_CM, GYR_S = 6.674e-8, 1.98847e33, 3.0856775814913673e18, 3.15576e16
G_PC = (G_ / C_ ** 2).to(un.pc / un.Msun).value                      # G/c^2 [pc/Msun]
G_KMS = 4.30091e-3                                                   # G [pc (km/s)^2 / Msun]

_T = np.load(HALO_MAP)
_UE = RegularGridInterpolator((_T['lnc'], _T['xi'], _T['lnkappa']), _T['lnuE'], bounds_error=False, fill_value=np.nan)
XI_GRID = _T['xi']


def build(z_s, t_age_gyr, zl=None, lnM=None, delta=None, xis=None):
    zl = np.linspace(0.02, 0.98, 40) * z_s if zl is None else zl
    lnM = np.log(np.geomspace(3.0, 3e10, 220)) if lnM is None else lnM
    delta = np.linspace(-2.5, 2.5, 21) * SIG_C if delta is None else delta
    xis = XI_GRID if xis is None else xis
    M = np.exp(lnM)
    DS = COSMO.angular_diameter_distance(z_s).to(un.pc).value
    nz, nd, nm, nx = len(zl), len(delta), len(lnM), len(xis)
    out = dict(zl=zl, lnM=lnM, delta=delta, xi=xis, z_s=z_s, t_age=t_age_gyr,
               lnMLz=np.full((nx, nz, nd, nm), np.nan), slope=np.full((nx, nz, nd, nm), np.nan),
               sc=np.full((nz, nd, nm), np.nan), v=np.full((nz, nd, nm), np.nan),
               dndlnM=np.full((nz, nm), np.nan), deff=np.full(nz, np.nan), Hz=np.full(nz, np.nan))
    for i, z in enumerate(zl):
        DL = COSMO.angular_diameter_distance(z).to(un.pc).value
        DLS = COSMO.angular_diameter_distance_z1z2(z, z_s).to(un.pc).value
        Scr = DS / (4 * np.pi * G_PC * DL * DLS)
        rhoc = COSMO.critical_density(z).to(un.Msun / un.pc ** 3).value
        c0 = concentration.concentration(M * COSMO.h, '200c', z, model='diemer19')
        out['dndlnM'][i] = mass_function.massFunction(M * COSMO.h, z, mdef='200c', model='tinker08',
                                                      q_out='dndlnM') * COSMO.h ** 3
        out['deff'][i] = DL * DLS / ((1 + z) * DS)
        out['Hz'][i] = COSMO.H(z).value
        r200 = (3 * M / (4 * np.pi * 200 * rhoc)) ** (1 / 3)
        for j, d in enumerate(delta):
            c = c0 * 10 ** d
            rs = r200 / c
            rhos = M / (4 * np.pi * rs ** 3 * (np.log1p(c) - c / (1 + c)))       # Msun/pc^3
            kappa = 4 * rhos * rs / Scr
            mlz_rs = rs ** 2 * DS * (1 + z) / (4 * G_PC * DL * DLS)
            rhos_cgs, rs_cgs = rhos * MSUN_G / PC_CM ** 3, rs * PC_CM
            k = rhos_cgs * np.sqrt(4 * np.pi * G_CGS * rhos_cgs * rs_cgs ** 2)
            out['sc'][i, j] = 200.0 / (k * t_age_gyr * GYR_S)                   # cm^2/g
            vmax = 1.648 * rs * np.sqrt(G_KMS * rhos)                           # km/s
            out['v'][i, j] = 4 / np.sqrt(np.pi) * 0.64 * vmax
            for q, x in enumerate(xis):
                lnuE = _UE(np.column_stack([np.log(c), np.full(nm, x), np.log(kappa)]))
                lm = np.log(mlz_rs) + 2 * lnuE
                out['lnMLz'][q, i, j] = lm
                out['slope'][q, i, j] = np.gradient(lm, lnM)
    return out


if __name__ == '__main__':
    from infer_with_fiona import sidm_collapse as SC
    zl, zs = SC.ligo_redshifts()
    for xi, ref in ((0.0, 1.819e4), (1.0, 1249.0)):
        g = build(zs, 9.0, zl=np.array([zl]), delta=np.array([0.0]), xis=np.array([xi]))
        lnM = np.interp(np.log(100.0), g['lnMLz'][0, 0, 0], g['lnM'])
        print(f'xi {xi}: M200(M_Lz=100) = {np.exp(lnM):.4g} (halo_for_einstein_mass {ref:.4g}); '
              f'sigma_c = {np.exp(np.interp(lnM, g["lnM"], np.log(g["sc"][0, 0]))):.3g} cm2/g, '
              f'<v> = {np.exp(np.interp(lnM, g["lnM"], np.log(g["v"][0, 0]))):.3g} km/s')
