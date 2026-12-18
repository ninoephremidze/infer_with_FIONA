"""FIONA with a constant subtracted from psi must give exactly e^{+i w C} F: checks that the psi(1) = 0 normalisation
of the Einstein-unit collapsed lens only shifts the arrival time (FIONA windows psi at large radius).
"""
import finufft  # noqa: F401
import os
import numpy as np
from infer_with_fiona import paths, quadrature
quadrature.get_schedule('steep_core').apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona import sidm_collapse as SC

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
SC.central_ptable(n_workers=NW)
zl, zs = SC.ligo_redshifts()
h = SC.halo_for_einstein_mass(100.0, 0.0, zl, zs)
W = np.geomspace(1e-3, 254.0, 120)
Y = np.array([0.3, 1.0, 3.0])
for xi in (0.0, 1.0):
    L1 = SIDMCollapsed.einstein(h['kappa'], h['c200'], xi)
    L0 = SIDMCollapsed(L1.kappa, L1.c, xi, L1.xs, pot=L1.pot, psi_offset=0.0)
    s = FresnelNUFHTLensBatched([L0, L1], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)
    F = s(W, Y)
    C = L1.psi_offset
    d = np.abs(F[:, 1, :] - np.exp(1j * W[:, None] * C) * F[:, 0, :])
    print(f'xi {xi:.0f}: psi offset {C:.4f};  max |F(psi - C) - e^(iwC) F(psi)| per y: {d.max(0)}  '
          f'(w < 30: {d[W < 30].max():.2e})', flush=True)
