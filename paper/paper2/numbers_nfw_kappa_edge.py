"""Paper II, Section sec:mass_scans, NFW lens (kappa = 8) at M_Lz = 1000 Msun: "the truncation follows from this
degeneracy. Below kappa ~ 5.9 the best-fitting M_Lz exceeds the upper edge of its prior, 2000 Msun, and the sharp lower
edge of the M_Lz posterior near 630 Msun corresponds to kappa = 10."

The posterior is a narrow ridge in (kappa, M_Lz). Its ridge line, a cubic fit of log10 M_Lz against kappa over all
samples (residual 0.004 dex), reaches the M_Lz prior edge, 2000 Msun, at kappa = 5.85, where the kappa posterior ends
(1st percentile 5.91, minimum 5.84, with M_Lz = 1880-2000 Msun for its samples below kappa = 6), and at the kappa
prior edge, kappa = 10, it gives M_Lz = 632 Msun, where the M_Lz posterior ends (minimum 628 Msun).

Supporting check (not a paper number): data/paper/cdm_ula/kappa_edge_check.json from
scripts/6_cdm_halos/nfw_kappa_edge_check.py, the likelihood along kappa at the run's maximum-likelihood sample, from
the interpolation table and from direct FIONA. Their agreement shows that the edge is not a table artifact.

Inputs (committed): results/posteriors/fiona/NFW_glworia_repro_mlz1000_kappa8_y0.3_..._0.npz,
data/paper/cdm_ula/kappa_edge_check.json
  python paper/paper2/numbers_nfw_kappa_edge.py
"""
import json

import numpy as np
from scipy.optimize import brentq

from infer_with_fiona import paths
from _posteriors import load

MLZ_MAX, KAPPA_MAX = 2000.0, 10.0              # prior edges
PAPER = dict(kappa_edge=5.9, mlz_edge=630)     # values in paper2_dm_constraints.tex


def make(verbose=True):
    """Compute and print the numbers. Returns (values, ok)."""
    s, _ = load('NFW', 8, mlz=1000)
    k, lm = np.asarray(s['lp']), np.log10(s['MLz'])
    p = np.polyfit(k, lm, 3)                                       # ridge line log10 M_Lz(kappa)
    v = dict(ridge_resid=float(np.std(lm - np.polyval(p, k))),
             kappa_at_mlz_max=brentq(lambda x: np.polyval(p, x) - np.log10(MLZ_MAX), 4.0, KAPPA_MAX),
             mlz_at_kappa_max=10 ** np.polyval(p, KAPPA_MAX),
             kappa_q01=np.percentile(k, 1), kappa_min=k.min(), mlz_min=10 ** lm.min(),
             mlz_low_kappa=(10 ** lm[k < 6].min(), 10 ** lm[k < 6].max()))
    e = json.load(open(paths.DATA_DIR / 'paper' / 'cdm_ula' / 'kappa_edge_check.json'))
    t, d, K = np.array(e['table']), np.array(e['direct']), np.array(e['kappa'])
    v['table_vs_direct'] = float(np.abs(t - d).max())
    checks = {
        'kappa edge ~5.9 (ridge at M_Lz = 2000)': round(v['kappa_at_mlz_max'], 1) == PAPER['kappa_edge'],
        'kappa edge ~5.9 (1st percentile of kappa)': round(v['kappa_q01'], 1) == PAPER['kappa_edge'],
        'M_Lz edge ~630 (posterior minimum)': round(v['mlz_min'], -1) == PAPER['mlz_edge'],
        'M_Lz edge ~630 at kappa = 10 (ridge)': round(v['mlz_at_kappa_max'], -1) == PAPER['mlz_edge'],
    }
    if verbose:
        print(f'NFW kappa = 8, M_Lz = 1000: ridge log10 M_Lz(kappa), cubic fit, residual {v["ridge_resid"]:.4f} dex')
        print(f'  ridge reaches M_Lz = {MLZ_MAX:g} at kappa = {v["kappa_at_mlz_max"]:.3f}; kappa posterior: '
              f'1st percentile {v["kappa_q01"]:.3f}, minimum {v["kappa_min"]:.3f}, samples below kappa = 6 have '
              f'M_Lz = {v["mlz_low_kappa"][0]:.0f}-{v["mlz_low_kappa"][1]:.0f} (paper: kappa ~ 5.9)')
        print(f'  ridge at kappa = {KAPPA_MAX:g}: M_Lz = {v["mlz_at_kappa_max"]:.1f}; M_Lz posterior minimum '
              f'{v["mlz_min"]:.1f} (paper: ~630)')
        print(f'  likelihood along kappa at the max-L sample: table vs direct FIONA differ by at most '
              f'{v["table_vs_direct"]:.1f} in ln L (range {t.max() - t.min():.0f}), maximum at kappa = '
              f'{K[np.argmax(t)]:g} (table) and {K[np.argmax(d)]:g} (direct)')
        for name, ok in checks.items():
            print(f'  {name}: matches paper: {ok}')
    return v, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
