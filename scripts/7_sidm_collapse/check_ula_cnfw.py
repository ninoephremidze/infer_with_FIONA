"""Checks of the ULA soliton + cored NFW lens (uldm_halo, SolitonCNFW) for the injection M_Lz = 1000, r_s = 0.5:
halo conditions, alpha(1) = 1, envelope vs NFW, radial caustic vs ULA, F vs the all-image GO sum, and the envelope's
effect |F_ULANFW - F_ULA| at the injection."""
import finufft  # noqa: F401
import os, sys
import numpy as np
from infer_with_fiona import paths, quadrature
quadrature.get_schedule('steep_core').apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SolitonCNFW, ULASoliton
from infer_with_fiona import uldm_halo as UH
from infer_with_fiona import table as FWT
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '6_cdm_halos'))
from nfw_stable import NFWStable
NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))

zl, zs = UH.ligo_redshifts()
h = UH.halo_for_soliton(1000.0, 0.5, zl, zs)
lm = UH.model_name(h); env = UH.parse_model(lm)
print('1. halo:', {k: float('%.5g' % h[k]) for k in ('m_a', 'M200', 'c200', 'rc_pc', 'q', 'ct', 'f_sol_E', 'res_density', 'res_mass')})
a_env = UH.envelope(*env)[3]
print(f'   a_env = alpha_env(1) = {a_env:.5f};  lens model {lm}')
print('2. alpha(1) and dpsi/dx at 1 for r_s = 0.1, 0.5, 1:')
for rs in (0.1, 0.5, 1.0):
    L = FWT.make_lens(lm, rs)
    d = (L.psi_r(np.array([1 + 1e-6])) - L.psi_r(np.array([1 - 1e-6])))[0] / 2e-6
    a, da = FWT._alpha_fns(lm, rs)
    x = np.geomspace(1e-4, 30, 3000); e = 1e-5
    fd = (a(x * (1 + e)) - a(x * (1 - e))) / (2 * e * x)
    print(f'   r_s {rs}: alpha(1) {float(a(np.array([1.0]))[0]):.8f}  dpsi/dx(1) {d:.8f}  alpha\' rel err {np.max(np.abs(da(x) - fd) / np.abs(fd)):.1e}')
u = np.geomspace(1e-8, 10, 9)
P = UH.CNFWPotential(1e-9).P(u) / (4 * np.pi)
print('   envelope at core -> 0 vs NFW: max |P/4pi / psi_NFW - 1| =', np.max(np.abs(P / NFWStable(1.0, 1.0).psi_r(u) - 1)))
print('3. radial caustic y_crit(r_s): ULA alone vs soliton+envelope')
for rs in (0.3, 0.5, 0.7, 1.0):
    print(f'   r_s {rs}: ULA {FWT.ula_y_crit(rs):.4f}  ULANFW {UH.y_crit(*env, rs):.4f}')
print('4. F: FIONA vs all-image GO (w >= 30), and envelope effect at the injection (y = 0.3)')
W = np.geomspace(0.1, 254.0, 100); Y = np.array([0.3, 1.0, 3.0])
Lc, Ls = FWT.make_lens(lm, 0.5), ULASoliton(psi0=1.0, r_s=0.5)
F = FresnelNUFHTLensBatched([Lc, Ls], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)(W, Y)
for j, y in enumerate(Y):
    Fgo = FWT.F_go(W, *FWT.image_set(lm, 0.5, y))
    hi = W >= 30
    phc = np.exp(-1j * W * FWT.image_set(lm, 0.5, y)[0].min()); phs = np.exp(-1j * W * FWT.image_set('ULA', 0.5, y)[0].min())
    print(f'   y {y}: |F - F_GO| w>=30 {np.abs(F[hi, 0, j] - Fgo[hi]).max():.2e};  max |F_ULANFW - F_ULA| (min-image ref) '
          f'{np.abs(F[:, 0, j] * phc - F[:, 1, j] * phs).max():.3e}')
