"""Recompute the time-maximized Delta chi^2 of existing fiona_collapse .npz files with the widened time window of
match_utils.py (no FIONA calls: uses the saved F0, F_ref). Overwrites dchi2, tbest, dchi2_ref, tbest_ref,
dchi2_vs_ref in place and keeps the +-2/f_* values as *_win2.

  python recompute_dchi2.py outputs/sidm_collapse/fiona_collapse_BBH_30_xi1_steep_core_z2.npz [...]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_utils as MU

for path in sys.argv[1:]:
    path = os.path.realpath(path)
    d = dict(np.load(path, allow_pickle=True))
    if 'dchi2_win2' in d:
        print(f'{path}: already recomputed, skipped'); continue
    f, W, fs = d['f'], d['wgt'], float(d['f_star'])
    for k in ('dchi2', 'tbest', 'dchi2_ref', 'tbest_ref', 'dchi2_vs_ref'):
        d[k + '_win2'] = d[k].copy()
    for iz, i in zip(*np.where(d['done'])):
        span = MU.t_span(fs, d['xi0_pc'][iz, i] / d['rF_pc'][iz, i])
        for k in range(len(d['b_xi0'])):
            F0, Fr = d['F0'][iz, i, k], d['F_ref'][iz, i, k]
            d['dchi2'][iz, i, k], d['tbest'][iz, i, k] = MU.best_match_dchi2(np.ones_like(F0), F0, f, W, fs, span)
            d['dchi2_ref'][iz, i, k], d['tbest_ref'][iz, i, k] = MU.best_match_dchi2(np.ones_like(Fr), Fr, f, W, fs, span)
            d['dchi2_vs_ref'][iz, i, k] = MU.best_match_dchi2(Fr, F0, f, W, fs, span)[0]
        ch = np.abs(d['dchi2'][iz, i] / d['dchi2_win2'][iz, i] - 1)
        print(f'{os.path.basename(path)} z_L {d["z_L"][iz]:.3f} M200 {d["M200"][i]:.2e} xi0/rF '
              f'{d["xi0_pc"][iz, i] / d["rF_pc"][iz, i]:.2f}: max |dchi2 change| {ch.max():.2%}', flush=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, **d)
    os.replace(tmp, path)
    print('wrote', path, flush=True)
