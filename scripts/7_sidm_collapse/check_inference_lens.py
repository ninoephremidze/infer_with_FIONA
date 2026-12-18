"""Checks of the collapsed-halo lens family used by the inference pipeline ('SIDMcc[kappa,c]', Einstein units,
shape = xi_core; run_inference_ula_pbh.py --lens SIDM):

1. p-interpolated cusp tables (sidm_collapse._central_interp) against exact tables at off-grid p.
2. The injected G26 halos for M_Lz = 3 - 1000 Msun, xi_core = 0 and 1 (M200, c200, kappa, R_E / r_s).
3. alpha(1) = 1, alpha' against a finite difference of alpha, and no radial caustic (1 - alpha' > 0).
4. table.image_set against generic_go.find_images; F from FIONA against the all-image GO sum at w >= 30.
"""
import finufft  # noqa: F401
import os
import numpy as np

from infer_with_fiona import paths, quadrature
quadrature.get_schedule('steep_core').apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona import sidm_collapse as SC
from infer_with_fiona import table as FWT

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
SC.central_ptable(n_workers=NW)

print('1. p-interpolated central tables vs exact (max relative error of M2D_hat and Q over t = 1e-4 - 1e5)')
for p in (2.6, 2.6123, 2.7777, 2.8888, 2.95, 2.9499):
    lt, m2e, Qe, _, _ = SC._central_table(p)
    _, m2i, Qi, _, _ = SC._central_interp(p)
    print(f'   p {p:.4f}: M2D {np.abs(m2i / m2e - 1).max():.2e}   Q {np.abs(Qi / Qe - 1).max():.2e}')

zl, zs = SC.ligo_redshifts()
print(f'2. injected halos (z_L {zl:.4f}, z_S {zs:.4f})')
halos = {}
for xi in (0.0, 1.0):
    for m in (3, 10, 30, 100, 300, 1000):
        h = SC.halo_for_einstein_mass(m, xi, zl, zs)
        halos[(xi, m)] = h
        print(f'   xi {xi:.0f} M_Lz {m:5d}: M200 {h["M200"]:.3e}  c200 {h["c200"]:.2f}  kappa {h["kappa"]:.3e}  '
              f'R_E/r_s {h["u_E"]:.3e}  check M_Lz {h["M_Lz_E"]:.6g}')

print('3. Einstein-unit lenses: alpha(1), max |alpha\'_analytic - alpha\'_FD| / |alpha\'|, min (1 - alpha\') on x in [1e-6, 40]')
x = np.geomspace(1e-6, 40.0, 4000)
for (xi, m) in [(0.0, 3), (0.0, 1000), (1.0, 3), (1.0, 1000)]:
    h = halos[(xi, m)]
    lm = SC.model_name(h['kappa'], h['c200'])
    for xs in (0.0, 0.37, 0.81, 1.0):
        a, da = FWT._alpha_fns(lm, xs)
        e = 1e-5
        fd = (a(x * (1 + e)) - a(x * (1 - e))) / (2 * e * x)
        L = FWT.make_lens(lm, xs)
        psi_fd = (L.psi_r(1 + 1e-6) - L.psi_r(1 - 1e-6)) / 2e-6
        print(f'   halo (xi {xi:.0f}, M_Lz {m}) sampled xi {xs:.2f}: alpha(1) {float(a(1.0)):.8f} '
              f'(dpsi/dx {float(psi_fd):.8f})  alpha\' rel err {np.max(np.abs(da(x) - fd) / np.abs(fd)):.1e}  '
              f'min(1-alpha\') {np.min(1 - da(x)):.3f}')

print('4. images and F (halo xi 0, M_Lz 100; and xi 1, M_Lz 100)')
from infer_with_fiona.fisher import generic_go as GO
W = np.geomspace(0.1, 254.0, 100)
Y = np.array([0.3, 1.0, 3.0])
for xi_h in (0.0, 1.0):
    h = halos[(xi_h, 100)]
    lm = SC.model_name(h['kappa'], h['c200'])
    for xs in (xi_h, 0.5):
        L = FWT.make_lens(lm, xs)
        F = FresnelNUFHTLensBatched([L], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)(W, Y)[:, 0, :]
        for j, y in enumerate(Y):
            phi, mu, nm = FWT.image_set(lm, xs, y)
            g = GO.find_images(L, y, x_max=20, n_grid=20000)
            Fgo = FWT.F_go(W, phi, mu, nm)
            hi = W >= 30
            print(f'   halo xi {xi_h:.0f}, sampled xi {xs:.1f}, y {y}: images {len(phi)} (|mu| {np.round(np.abs(mu), 4)}; '
                  f'generic_go finds {len(g)})  max|F - F_GO(all)| w>=30: {np.abs(F[hi, j] - Fgo[hi]).max():.2e}')
