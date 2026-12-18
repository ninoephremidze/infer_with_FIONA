"""Where in w does the table differ from direct FIONA at a table node with xi_core = 1? Compares the raw table row
(F, before the GO reference is added back), the GO reference, and direct FIONA on the table's own w nodes.

  python check_table_xi1.py --grid-res tiny
"""
import finufft  # noqa: F401
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--grid-res', default='tiny')
ap.add_argument('--m-lz', type=float, default=100.0)
ap.add_argument('--xi-halo', type=float, default=0.0)
A = ap.parse_args()

from infer_with_fiona import paths, amplification
from infer_with_fiona import table as FWT
from infer_with_fiona import sidm_collapse as SC
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
N = {'tiny': 21, 'low': 61, 'medium': 101, 'high': 201}[A.grid_res]
SC.central_ptable(n_workers=NW)
zl, zs = SC.ligo_redshifts()
h = SC.halo_for_einstein_mass(A.m_lz, A.xi_halo, zl, zs)
lm = SC.model_name(h['kappa'], h['c200'])
F = amplification.HybridF(0.0, 1.0, 0.1, 5.0, N, 0.1, 2000.0, 1024.0, str(paths.GL_RULES_DIR), NW,
                          root=str(paths.REPO_ROOT), gl_schedule='steep_core',
                          switch_path=str(paths.OUTPUTS_DIR / 'sidm_collapse' / 'bgo_switch_never.npz'),
                          switch_eps=1e-3, time_reference='min_image', fourier_convention='lal',
                          cache_dir=str(paths.TABLE_CACHE_DIR), lens_model=lm)
I = F.interp
wg = I.w_grid
sel = np.nonzero((wg > 1e-3) & (wg < 30))[0][::40]
for ix in (0, len(I.xc_grid) // 2, len(I.xc_grid) - 1):
    xi = I.xc_grid[ix]
    j = 1
    y = I.y_grid[j]
    lens = FWT.make_lens(lm, xi)
    Fd = FresnelNUFHTLensBatched([lens], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)(
        wg[sel], np.array([y]))[:, 0, 0]
    Ft = I(wg[sel], xi, y)                           # table + GO reference (no time ref / convention)
    e = np.abs(Ft - Fd)
    print(f'xi {xi:.4f} y {y:.3f}: max |F_table - F_direct| {e.max():.2e} at w = {wg[sel][np.argmax(e)]:.3g}; '
          f'by w: ' + ' '.join(f'{w:.2g}:{v:.1e}' for w, v in zip(wg[sel][::4], e[::4])), flush=True)
    # same lens object rebuilt? compare psi of the lens used now with a freshly built one
    L2 = FWT.make_lens(lm, float(xi) + 0.0)
    xs = np.geomspace(1e-6, 30, 7)
    print(f'   psi(x) {np.round(lens.psi_r(xs), 6)}  alpha(1) {lens.alpha_r(np.array([1.0]))[0]:.6f}  '
          f'xs {lens.xs:.6g} p {lens.pot.p:.4f}', flush=True)
