"""LIGO, m_a = 1e-18 and 1e-19 eV: replace the bGO rows M200 >= 3e9 Msun by a rerun with the full time search
(SPAN_NARROW=0). With the default narrow window (4 / f_* after removing the bulk delay) the unlensed-template time fit
missed the bright image in some of these cells, giving Delta chi^2 ~ 1.4e3 (close to the full rho^2) between neighbours
at ~170, a fitting artifact. The full search removes it. This is how the paper's bGO files were made (2026-12-08).

  M_GRID_HI=31622776601.683792 W_MAX=2400 SPAN_NARROW=0 OUT_TAG=_wide M_MIN=3e9 \
      python scripts/9_ula/bgo_ula.py LIGO BBH_30 1e-19            -> $ULA_DIR/bgo/bgo_BBH_30_1e-19_wide.npz
  python scripts/9_ula/merge_bgo_wide.py 1e-18 1e-19               -> rows merged into $ULA_DIR/bgo/bgo_BBH_30_<ma>.npz
The original narrow-window file is kept as bgo_BBH_30_<ma>_narrow.npz. Then rerun ula_final.py BBH_30 <ma>.
"""
import os
import shutil
import sys
import numpy as np

import ula_common as UC

M_WIDE = float(os.environ.get('M_WIDE', 3e9))
for ma in sys.argv[1:]:
    f = os.path.join(UC.ULA_DIR, 'bgo', f'bgo_BBH_30_{ma}.npz')
    fw = os.path.join(UC.ULA_DIR, 'bgo', f'bgo_BBH_30_{ma}_wide.npz')
    keep = f.replace('.npz', '_narrow.npz')
    if not os.path.exists(keep):
        shutil.copy(f, keep)
    A = dict(np.load(keep, allow_pickle=True))
    W = dict(np.load(fw, allow_pickle=True))
    n = len(A['M200'])
    assert np.allclose(A['M200'], W['M200'])
    rows = W['M200'] >= M_WIDE
    for k, v in W.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n and k != 'M200':
            A[k] = A[k].copy(); A[k][rows] = v[rows]
    np.savez(f, **A)
    k1 = list(np.round(A['b_xi0'], 3)).index(1.0)
    print(ma, 'merged rows', np.where(rows)[0], [f'{m:.1e}:{d:.4g}' for m, d in zip(A['M200'][rows], A['d_bgo'][rows, k1])])
