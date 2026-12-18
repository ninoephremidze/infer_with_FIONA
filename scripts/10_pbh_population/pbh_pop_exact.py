"""Exact-Poisson f_PBH bound from the per-event tau1 of pbh_pop_bound.npz: N(f) = sum_i w_i [1 - exp(-f tau1_i)] = 3
(95%, no lensed event), solved per M_PBH by bisection in ln f. Also compares with the strongest literature bound at each
mass (Carr et al. 2026 tables, all non-hint files, from data/external_bounds/PBHconstraints/, see fetch_pbhconstraints.sh
there; only the printed comparison and the saved 'lit' array use them).
Reads $PBH_OUT/pbh_pop_bound.npz (default outputs/pbh_population), writes $PBH_EXACT_OUT/pbh_pop_exact.npz (default
data/paper/populations, the shipped input of paper/paper2/pbh_probes_population.py).
  python scripts/10_pbh_population/pbh_pop_exact.py
"""
import os
import numpy as np
from pathlib import Path
from scipy.optimize import brentq
from infer_with_fiona import paths
R = np.load(Path(os.environ.get('PBH_OUT', str(paths.OUTPUTS_DIR / 'pbh_population'))) / 'pbh_pop_bound.npz')
MP = R['MP']; LAB = list(R['labels'])
C26 = Path(os.environ.get('PBHCONSTRAINTS_DIR', str(paths.DATA_DIR / 'external_bounds' / 'PBHconstraints')))
lit = np.full_like(MP, np.inf); who = np.array([''] * len(MP), dtype=object)
for fn in sorted(C26.glob('*.dat')):
    if 'hint' in fn.stem.lower() or fn.stem in ('OGLEhc',):
        continue
    b = np.loadtxt(fn); b = b[np.argsort(b[:, 0])]
    if b[:, 0].max() < -1:       # evaporation range, not relevant
        continue
    f = 10 ** np.interp(np.log10(MP), b[:, 0], b[:, 1], left=np.inf, right=np.inf)
    who[f < lit] = fn.stem; lit = np.minimum(lit, f)
out = {}
for k, lab in enumerate(LAB):
    t, w = R[f'ev{k}__t'], R[f'ev{k}__w']
    fe = np.full(len(MP), np.inf)
    for j in range(len(MP)):
        N = lambda lf: (w * (1 - np.exp(-np.exp(lf) * t[:, j]))).sum() - 3.0
        if N(np.log(1e3)) > 0:
            fe[j] = np.exp(brentq(N, np.log(1e-12), np.log(1e3)))
    out[lab] = fe
    jb = np.argmin(fe); fl = R['fmax'][k]
    beats = (fe < lit) & (fe < 1)
    rng = f'{MP[beats].min():.2g}-{MP[beats].max():.2g}' if beats.any() else 'none'
    print(f'{lab:40s} best f<{fe[jb]:.2g} at {MP[jb]:.2g} (linear {fl[jb]:.2g}); f at 1e5,1e6,1e7,1e8,1e9,1e10: '
          + ' '.join(f'{np.interp(np.log(m), np.log(MP), fe):.2g}' for m in (1e5, 1e6, 1e7, 1e8, 1e9, 1e10))
          + f' | below all literature bounds for M in {rng}')
print('strongest literature bound at 1e4..1e10:', ' '.join(f'{m:.0e}:{np.interp(np.log(m), np.log(MP), lit):.2g}({who[np.argmin(abs(np.log(MP/m)))]})' for m in (1e4, 1e5, 3e5, 1e6, 3e6, 1e7, 1e8, 1e9, 1e10)))
OUT = Path(os.environ.get('PBH_EXACT_OUT', str(paths.DATA_DIR / 'paper' / 'populations')))
OUT.mkdir(parents=True, exist_ok=True)
np.savez(OUT / 'pbh_pop_exact.npz', MP=MP, labels=np.array(LAB), fexact=np.array([out[l] for l in LAB]), lit=lit)
