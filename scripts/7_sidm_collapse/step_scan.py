"""Finite-difference step convergence for the collapsed-halo Fisher matrix at one (z_L, M200) point.

At high w' (strong lensing), the interference phase between images changes by O(1) rad over a step of 1e-2, so
central differences underestimate dF/d theta. This scans common steps eps (ln M200, ln c200, ln b; 2 eps for xi_core)
and prints sqrt(diag F) and sigma(xi_core | ln c200 fixed, intrinsic fixed) per b.

  python step_scan.py LISA SMBHB_1e5 --zidx 2 --midx 16 [--xi 0]
"""
import finufft  # noqa: F401
import argparse, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('det'); ap.add_argument('name')
ap.add_argument('--xi', type=float, default=0.0)
ap.add_argument('--zidx', type=int, default=2)
ap.add_argument('--midx', type=int, required=True)
ap.add_argument('--sched', default='steep_core')
A = ap.parse_args()
sys.argv = [sys.argv[0], A.det, A.name]

from infer_with_fiona import paths, quadrature
quadrature.get_schedule(A.sched).apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona import sidm_collapse as SC
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '6_cdm_halos'))
import scan_detect as SD
from astropy.cosmology import Planck18 as COSMO, z_at_value

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
STEPS = np.array([float(x) for x in os.environ.get('STEPS', '1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5').split(',')])
B_XI0 = np.array([0.3, 1.0, 3.0, 10.0])
M200 = {'LIGO': np.geomspace(1e2, 1e7, 21), 'LISA': np.geomspace(1e5, 1e11, 25)}[A.det]
XFRAC = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
f, WGT, F_STAR, z_s = SD.f, SD.WGT, SD.F_STAR, SD.z_s
zl = float(z_at_value(COSMO.comoving_distance, XFRAC[A.zidx] * COSMO.comoving_distance(z_s)))
M = M200[A.midx]
c = SC.concentration_dj19(M, zl)
h = SC.nfw_halo(M, c, zl, z_s)
rF = h['rs_pc'] / np.sqrt(8 * np.pi * 4.925490947e-6 * h['M_Lz'] * F_STAR)
uE = SC.einstein_radius(SC.CollapsedPotential(c, A.xi), h['kappa'])
xi0 = max(uE * h['rs_pc'] if np.isfinite(uE) else 0.0, rF)
WP = (xi0 / rF) ** 2 * f / F_STAR


def L(MM, cc, xx):
    hh = SC.nfw_halo(MM, cc, zl, z_s)
    return SIDMCollapsed(kappa=hh['kappa'], c=cc, xi_core=xx, xs=hh['rs_pc'] / xi0)


lenses = [L(M, c, A.xi)]
for e in STEPS:
    lenses += [L(M * np.exp(e), c, A.xi), L(M * np.exp(-e), c, A.xi), L(M, c * np.exp(e), A.xi),
               L(M, c * np.exp(-e), A.xi), L(M, c, A.xi + 2 * e), L(M, c, A.xi - 2 * e)]
ys = np.sort(np.array([b * s for b in B_XI0 for s in [1.0] + [np.exp(sg * e) for e in STEPS for sg in (1, -1)]]))
print(f'{A.det} {A.name} z_L {zl:.3f} M200 {M:.2e} c {c:.1f} R_E/r_F {xi0 / rF:.3g} w\'max {WP.max():.3g}; '
      f'{len(lenses)} lenses x {len(ys)} y', flush=True)
raw = FresnelNUFHTLensBatched(lenses, gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)(WP, ys)
psi_y = np.array([Lz.psi_r(ys) for Lz in lenses])
Fall = raw * np.exp(1j * WP[:, None, None] * psi_y[None])
yi = lambda y: int(np.argmin(np.abs(ys - y)))
for b in B_XI0:
    j0 = yi(b)
    F0 = Fall[:, 0, j0]
    print(f'b/xi0 = {b}:  eps   sqrt diag F (lnM, lnc, lnb, xi)   sigma(xi | lnc fixed)')
    for q, e in enumerate(STEPS):
        l0 = 1 + 6 * q
        dF = [(Fall[:, l0, j0] - Fall[:, l0 + 1, j0]) / (2 * e), (Fall[:, l0 + 2, j0] - Fall[:, l0 + 3, j0]) / (2 * e),
              (Fall[:, 0, yi(b * np.exp(e))] - Fall[:, 0, yi(b * np.exp(-e))]) / (2 * e),
              (Fall[:, l0 + 4, j0] - Fall[:, l0 + 5, j0]) / (4 * e)]
        der = dF + [F0, 1j * F0, 2j * np.pi * f * F0]
        Fi = np.array([[np.sum(np.real(np.conj(a) * bb) * WGT) for bb in der] for a in der])
        keep = [0, 2, 3, 4, 5, 6]
        try:
            s = np.sqrt(abs(np.linalg.inv(Fi[np.ix_(keep, keep)])[2, 2]))
        except np.linalg.LinAlgError:
            s = np.nan
        print(f'   {e:7.0e}  ' + ' '.join(f'{v:10.4g}' for v in np.sqrt(np.diag(Fi)[:4])) + f'   {s:.4g}', flush=True)
