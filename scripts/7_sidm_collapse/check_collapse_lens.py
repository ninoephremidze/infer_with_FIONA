"""Checks of the core-collapsed SIDM lens (SIDMCollapsed) before the Fisher runs.

1. Profile (G26 Eqs. 14-16): slope at s, mass conditions, M_central(s)/M200 against G26's 0.03-0.08.
2. Potential: uncollapsed limit (xi_core = None, tau -> inf) against the NFW potential; small-x power law
   psi ~ x^(3-p); m2d against the analytic truncated-NFW projected mass (Baltz, Marshall & Oguri 2009).
3. F(w, y) from FIONA in Einstein-radius units (R_E = 1) for xi_core = 0 and 1 at y = 0.3, 1, 3: against the
   beyond-geometric-optics image sum at w >= 30, and (with --sched) between quadrature schedules.

  python check_collapse_lens.py [--sched steep_core] [--out check_<sched>.npz]
"""
import finufft  # noqa: F401
import argparse, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--sched', default='steep_core')
ap.add_argument('--out', default=None)
A = ap.parse_args()

from infer_with_fiona import paths, quadrature
quadrature.get_schedule(A.sched).apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona import sidm_collapse as SC
from infer_with_fiona.fisher import generic_go as GO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '6_cdm_halos'))
from nfw_stable import NFWStable

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))

# 1. profile
print('1. profile (c, xi_core): p, s, A_m, residuals of Eqs. 15/16, M_central(s)/M200, M_central(s)/M_tnfw(r200)')
for c in (5.0, 10.0, 15.0, 30.0):
    for xi in (0.0, 1.0):
        P = SC.collapsed_profile(c, xi)
        s, tau = P['s'], P['tau']
        Mt = lambda x: SC.m3d_tnfw(x, tau)
        Mc = lambda x: P['rho_0'] * s ** 3 * SC.m3d_central_hat(x / s, P['p'])
        r15 = (Mc(s) + P['A_m'] * Mt(s)) / (P['B_m'] * Mt(s)) - 1
        r16 = (Mc(c) + P['A_m'] * Mt(c)) / Mt(c) - 1
        m200 = 4 * np.pi * (np.log1p(c) - c / (1 + c))
        print(f'  c {c:4.0f} xi {xi:.0f}: p {P["p"]:.2f} s {s:.4f} (slope {SC.slope_tnfw(s, tau):+.6f}) '
              f'A_m {P["A_m"]:.3f}  res {r15:.1e} {r16:.1e}  f_cen/M200 {P["M_central_s"] / m200:.4f} '
              f'f_cen {P["f_central"]:.4f}')

# 2. potential
u = np.geomspace(1e-8, 10.0, 10)
ref = SC.CollapsedPotential(1e5, None)
print('2. max |Psi/Psi_NFW - 1| (tau = 1e5, u = 1e-8 - 10):', np.abs(ref.Psi(u) / NFWStable(1.0, 1.0).psi_r(u) - 1).max())
for xi in (0.0, 1.0):
    pc = SC.CollapsedPotential(15.0, xi)
    uu = np.geomspace(1e-12, 1e-7, 6)
    sl = np.gradient(np.log(pc.Psi(uu)), np.log(uu))
    print(f'   xi {xi:.0f}: d ln Psi / d ln u at u = 1e-12 - 1e-7: {np.round(sl, 6)}  (3 - p = {3 - pc.p:.3f})')


def g_baltz(x, tau):
    F = np.where(x < 1, np.arccosh(1 / np.minimum(x, 1)) / np.sqrt(np.abs(1 - x ** 2) + 1e-300),
                 np.arccos(1 / np.maximum(x, 1)) / np.sqrt(np.abs(x ** 2 - 1) + 1e-300))
    L = np.log(x / (np.sqrt(tau ** 2 + x ** 2) + tau))
    return tau ** 2 / (tau ** 2 + 1) ** 2 * ((tau ** 2 + 1 + 2 * (x ** 2 - 1)) * F + tau * np.pi
                                            + (tau ** 2 - 1) * np.log(tau)
                                            + np.sqrt(tau ** 2 + x ** 2) * (-np.pi + L * (tau ** 2 - 1) / tau))


uu = np.array([0.01, 0.1, 0.5, 2.0, 10.0, 50.0])
print('   max |m2d_TNFW / Baltz - 1| (tau = 15):', np.abs(SC.CollapsedPotential(15.0, None).m2d(uu) / g_baltz(uu, 15.0) - 1).max())

# 3. F(w, y) in Einstein-radius units
W = np.geomspace(0.1, 300.0, 120)
Y = np.array([0.3, 1.0, 3.0])
res = {}
for xi in (0.0, 1.0):
    kappa, c = 0.02, 15.0                              # a ~1e8 Msun halo at LISA redshifts
    uE = SC.einstein_radius(SC.CollapsedPotential(c, xi), kappa)
    lens = SIDMCollapsed(kappa=kappa, c=c, xi_core=xi, xs=1.0 / uE)
    print(f'3. xi {xi:.0f}: u_E = {uE:.3e} r_s, alpha(1) = {lens.alpha_r(np.array([1.0]))[0]:.6f}')
    F = FresnelNUFHTLensBatched([lens], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)(W, Y)[:, 0, :]
    res[f'F_xi{xi:.0f}'] = F
    for j, y in enumerate(Y):
        Fb = GO.F_bGO(lens, y, W)
        hi = W >= 30
        print(f'   y {y}: |F - F_bGO| max over w >= 30: {np.abs(F[hi, j] - Fb[hi]).max():.2e}; '
              f'|F| at w = 0.1, 1, 10, 100: ' + ' '.join(f'{abs(F[np.argmin(abs(W - w)), j]):.4f}' for w in (0.1, 1, 10, 100)))
out = A.out or str(paths.OUTPUTS_DIR / 'sidm_collapse' / f'check_{A.sched}.npz')
np.savez(out, W=W, Y=Y, **res)
print('wrote', out)
