"""Table vs direct FIONA for the collapsed-halo inference lens, at table nodes and between them.

Loads (or builds) the same HybridF as run_inference_ula_pbh.py --lens SIDM and compares it with direct FIONA (same
time reference and Fourier convention, via amplification.self_check) at (xi, y) on and off the table nodes.
Separates interpolation error (off-node) from a table/lens inconsistency (on-node).

  python check_table_nodes.py --m-lz 100 --xi 0 --grid-res tiny
"""
import finufft  # noqa: F401
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--m-lz', type=float, default=100.0)
ap.add_argument('--xi', type=float, default=0.0)
ap.add_argument('--grid-res', default='tiny')
A = ap.parse_args()

from infer_with_fiona import paths, amplification
from infer_with_fiona import sidm_collapse as SC
from scipy.constants import c as C_SI, G as G_SI
MTOW = 8.0 * np.pi * G_SI / C_SI ** 3 * 1.9884099e+30
NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
N = {'tiny': 21, 'low': 61, 'medium': 101, 'high': 201}[A.grid_res]

SC.central_ptable(n_workers=NW)
zl, zs = SC.ligo_redshifts()
h = SC.halo_for_einstein_mass(A.m_lz, A.xi, zl, zs)
lm = SC.model_name(h['kappa'], h['c200'])
switch = str(paths.OUTPUTS_DIR / 'sidm_collapse' / 'bgo_switch_never.npz')
F = amplification.HybridF(0.0, 1.0, 0.1, 5.0, N, 0.1, 2000.0, 1024.0, str(paths.GL_RULES_DIR), NW,
                          root=str(paths.REPO_ROOT), gl_schedule='steep_core', switch_path=switch, switch_eps=1e-3,
                          time_reference='min_image', fourier_convention='lal',
                          cache_dir=str(paths.TABLE_CACHE_DIR), lens_model=lm)
freqs = np.arange(20.0, 1024.0 + 1e-9, 0.25)
xg, yg = F.xc_grid, F.y_grid
print(f'grid: xi {xg[:3]}..., y {yg[:4]}...')
pts = [('node', xg[0], yg[1]), ('node', xg[0], yg[4]), ('node', xg[10], yg[1]), ('node', xg[20], yg[1]),
       ('off y', xg[0], 0.3), ('off y', xg[0], 0.5 * (yg[4] + yg[5])), ('off xi', 0.5 * (xg[0] + xg[1]), yg[1])]
for kind, xi, y in pts:
    for m in (A.m_lz, 10.0):
        e = amplification.self_check(F, m, xi, y, freqs, MTOW, str(paths.GL_RULES_DIR), NW, warn_above=1.0)
        print(f'  {kind:6s} xi {xi:.4f} y {y:.4f} M_Lz {m:6g}: max|dF|/median|F| = {e:.3e}', flush=True)
