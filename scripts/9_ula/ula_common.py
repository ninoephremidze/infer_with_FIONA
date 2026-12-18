"""Shared pieces of the ULA detectability scan (ula_detect.py, bgo_ula.py, ula_final.py, post_bext.py).

- repo_script(rel, argv): import a repo script (scripts/<rel>) as a module, with sys.argv set to argv during the
  import (scan_detect.py reads the source from sys.argv, fiona_cdm_rate_post.py loops over sys.argv[1:]).
- ULA_DIR: working directory of the scan, with raw/ (FIONA), bgo/ (bGO) and final/ (combined, small) subfolders.
  Default outputs/ula_detect, override with $ULA_DIR. The paper's final/ files are shipped in data/paper/ula_detect/.
- ULAPhys, ula_params: the soliton + cored-NFW lens (Laroche et al. 2022, infer_with_fiona.uldm_halo) in units of xi_0.
- grid(det, name, zidx): the source (frequencies, weights W = |h|^2 / S_n, f_*), the halo-mass grid, the impact
  parameters b / xi_0 and the lens redshift.
"""
import finufft  # noqa: F401 -- must precede any fiona import
import importlib.util
import os
import sys
import numpy as np

from infer_with_fiona import paths
from infer_with_fiona.fiona.lenses import AxisymmetricLens, ULASoliton
from infer_with_fiona import sidm_collapse as SC, uldm_halo as UH

ULA_DIR = os.environ.get('ULA_DIR', str(paths.OUTPUTS_DIR / 'ula_detect'))
MSUN_S = 4.925490947e-6
XFRAC = np.array([0.1, 0.3, 0.5, 0.7, 0.9])       # lens at XFRAC x comoving distance to the source (zidx = 2: halfway)


def repo_script(rel, argv=None):
    """Import scripts/<rel> as a module (cached in sys.modules under its file stem)."""
    path = paths.REPO_ROOT / 'scripts' / rel
    name = path.stem
    if name in sys.modules:
        return sys.modules[name]
    old = sys.argv
    sys.argv = [str(path)] + list(argv or [])
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.argv = old
    return mod


def match_utils():
    return repo_script('7_sidm_collapse/match_utils.py')


def cdm_post():
    """scripts/6_cdm_halos/fiona_cdm_rate_post.py (g_theta, gram_project, crossing), imported without running it."""
    return repo_script('6_cdm_halos/fiona_cdm_rate_post.py', [])


def b_grid():
    B = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    if os.environ.get('B_LIST'):                             # extra impact parameters (e.g. b_max beyond 10 xi_0)
        B = np.array([float(x) for x in os.environ['B_LIST'].split(',')])
    return B


def m_grid(det):
    M_GRID_HI = float(os.environ.get('M_GRID_HI', 1e10))   # LIGO grid top (0.25 dex steps from 1e2); 10**10.5 for the CDM range
    return {'LIGO': np.geomspace(1e2, M_GRID_HI, int(round(4 * np.log10(M_GRID_HI / 1e2))) + 1),
            'LISA': np.geomspace(1e3, 1e12, 37)}[det]


def grid(det, name, zidx=2):
    """Source and lens grids. Returns a dict with SD (the scan_detect module), f, WGT, F_STAR, z_s, z_L, M200, B_XI0."""
    from astropy.cosmology import Planck18 as COSMO, z_at_value
    SD = repo_script('6_cdm_halos/scan_detect.py', [det, name])
    zl = float(z_at_value(COSMO.comoving_distance, XFRAC[zidx] * COSMO.comoving_distance(SD.z_s)))
    return dict(SD=SD, f=SD.f, WGT=SD.WGT, F_STAR=SD.F_STAR, z_s=SD.z_s, z_L=zl, M200=m_grid(det), B_XI0=b_grid())


class ULAPhys(AxisymmetricLens):
    """Soliton + cored-NFW halo in units of a length xi_0 (see ula_detect.py)."""
    def __init__(self, psi0, r_sol, kappa_n, xs_n, ct):
        self.psi0, self.r_sol = float(psi0), float(r_sol)        # psi0: central convergence q Sigma_0 / Sigma_cr
        a1 = self.psi0 * self.r_sol ** 2 * (1 - (1 + self.r_sol ** -2) ** -6.5) / 6.5   # alpha_sol(1)
        self.sol = ULASoliton(psi0=a1, r_s=self.r_sol)            # ULASoliton is normalised to alpha(1) = psi0
        self._a, _, self._p, _ = UH.envelope(float(kappa_n), float(xs_n), float(ct))

    def psi_r(self, r):
        r = np.asarray(r, float)
        return self.sol.psi_r(r) + self._p(r)

    def alpha_r(self, r):
        """Soliton: Sigma = Sigma_0 (1 + x^2/r_s^2)^-7.5 -> alpha = psi0 r_s^2 [1 - (1 + x^2/r_s^2)^-6.5] / (6.5 x)."""
        x = np.maximum(np.asarray(r, float), 1e-300)
        a_sol = self.psi0 * self.r_sol ** 2 * (1 - (1 + (x / self.r_sol) ** 2) ** -6.5) / (6.5 * x)
        return a_sol + self._a(x)


def ula_params(m_a, M200, z_L, z_S):
    """uldm_halo.uldm_halo, but returning the halo also when it is subcritical (xiE_pc = 0, M_Lz = f_sol_E = nan)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    c = SC.concentration_dj19(M200, z_L)
    h = SC.nfw_halo(M200, c, z_L, z_S)
    rs, rhos, Scr = h['rs_pc'], h['rhos'], h['Sigma_cr']
    r200 = c * rs
    rc, rho_c = UH.soliton_params(m_a, M200, z_L)
    Msol_200 = UH.soliton_m3d(r200, rc, rho_c)
    q_of = lambda ct: 1.0 - rhos / (ct * rho_c)

    def deficit(ct):
        g = lambda u: u / ((u + ct) * (1 + u) ** 2)
        edges = [0.0] + [e for e in (10 * ct, 1e3 * ct, 1e-2, 1.0) if e < c] + [c]
        return 4 * np.pi * rhos * rs ** 3 * ct * sum(quad(g, a0, b0, epsrel=1e-13, limit=200)[0]
                                                      for a0, b0 in zip(edges[:-1], edges[1:]) if b0 > a0)
    F = lambda lct: q_of(np.exp(lct)) * Msol_200 / deficit(np.exp(lct)) - 1.0
    lo, hi = np.log(2.0 * rhos / rho_c), np.log(1e3)
    if F(lo) <= 0:
        raise ValueError(f'no (rt, q >= 0.5) solution for m_a={m_a:.3g}, M200={M200:.3g}')
    ct = float(np.exp(brentq(F, lo, hi, xtol=1e-14)))
    q = q_of(ct)
    m2d_tot = lambda R: q * UH.soliton_m2d(R, rc, rho_c) + rhos * rs ** 3 * UH.cnfw_m2d_hat(R / rs, ct)
    g = lambda lR: np.log(m2d_tot(np.exp(lR)) / (np.pi * np.exp(2 * lR) * Scr))
    lo, hi = np.log(1e-6 * rc), np.log(10 * r200)
    xiE, M_Lz, fsol = 0.0, np.nan, np.nan
    if g(lo) >= 0:
        xiE = float(np.exp(brentq(g, lo, hi, xtol=1e-13)))
        M_Lz = (1 + z_L) * m2d_tot(xiE)
        fsol = q * UH.soliton_m2d(xiE, rc, rho_c) / m2d_tot(xiE)
    return dict(rc_pc=rc, rho_c=rho_c, ct=ct, q=q, xiE_pc=xiE, M_Lz=M_Lz, f_sol_E=fsol, Sigma_cr=Scr,
                kappa_n=rhos * rs / Scr)
