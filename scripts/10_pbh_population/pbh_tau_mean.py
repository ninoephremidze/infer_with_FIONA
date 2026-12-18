"""Small summary of pbh_pop_bound.npz for the numbers quoted in Paper II, Section sec:pbh (the 8.6 MB per-event file
is not shipped). Per population: number of events n = sum w, mean tau1 per event (sum_i w_i tau1_i / sum_i w_i) on
the M_PBH grid, and, at the mass of the strongest linear bound f < 3 / sum w tau1, the largest f tau1 of a single
event and the median and largest y_max of the drawn events (lens at z_L = z_S/2), as printed by pbh_pop_bound.py.
Reads $PBH_OUT/pbh_pop_bound.npz (default outputs/pbh_population), writes $PBH_SUMMARY_OUT/pbh_pop_tau_mean.npz
(default data/paper/pbh, the shipped input of paper/paper2/numbers_pbh.py).
  python scripts/10_pbh_population/pbh_tau_mean.py
"""
import os
from pathlib import Path
import numpy as np
from infer_with_fiona import paths

R = np.load(Path(os.environ.get('PBH_OUT', str(paths.OUTPUTS_DIR / 'pbh_population'))) / 'pbh_pop_bound.npz')
MP, LAB = R['MP'], list(R['labels'])
ft_max, ymb_med, ymb_max = [], [], []
for k in range(len(LAB)):
    S, t, w, ymb = R['S'][k], R[f'ev{k}__t'], R[f'ev{k}__w'], R[f'ev{k}__ymb']
    with np.errstate(divide='ignore'):
        fmax = np.where(S > 0, 3.0 / S, np.inf)
    jb = int(np.argmin(fmax))
    ft_max.append(float((fmax[jb] * t[:, jb]).max()))
    ymb_med.append(float(np.median(ymb))); ymb_max.append(float(np.max(ymb)))
    print(f'{LAB[k]:40s} n {R["n"][k]:7.1f}, mean tau1 max {(S / R["n"][k]).max():.3g}, '
          f'max f*tau1 at best mass {ft_max[-1]:.2g}, y_max median {ymb_med[-1]:.3g} max {ymb_max[-1]:.3g}')
OUT = Path(os.environ.get('PBH_SUMMARY_OUT', str(paths.DATA_DIR / 'paper' / 'pbh')))
OUT.mkdir(parents=True, exist_ok=True)
np.savez(OUT / 'pbh_pop_tau_mean.npz', MP=MP, labels=np.array(LAB), thr=R['thr'], n=R['n'],
         tau_mean=R['S'] / R['n'][:, None], ft_max=np.array(ft_max), ymb_med=np.array(ymb_med),
         ymb_max=np.array(ymb_max))
print('wrote', OUT / 'pbh_pop_tau_mean.npz')
