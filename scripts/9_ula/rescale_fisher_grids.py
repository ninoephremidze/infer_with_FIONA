"""Legacy step, not needed for fresh runs. The paper's LISA soliton Fisher grids (data/paper/ula_lisa_fisher/) were
computed on 2026-11-30 with the pre-fix lisa_psd (S_n too large by 20/3, no inclination average) and rescaled on
2026-12-06. The grids are pure Fisher matrices at the native SNR (no priors, pinv only for cond > 1e12,
scale-invariant), so the rescale is exact: cov / k, sigma / sqrt(k), SNRs x sqrt(k), k = 20/3 x 4/5.
fisher_soliton_lisa.py with the current lisa_psd gives the rescaled grids directly.

  python scripts/9_ula/rescale_fisher_grids.py IN_DIR OUT_DIR      (IN_DIR: grids made with the pre-fix lisa_psd)
"""
import os
import sys
import numpy as np

IN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
k = 20 / 3 * 0.8   # PSD fix x inclination average (Robson+19 Eq. 18)
for mb in ('1e4', '1e5', '1e6', '1e7'):
    d = dict(np.load(os.path.join(IN, f'fisher_soliton_LISA_mbbh{mb}.npz'), allow_pickle=True))
    d['cov'] = d['cov'] / k; d['sigma'] = d['sigma'] / np.sqrt(k)
    d['snr_lensed'] = d['snr_lensed'] * np.sqrt(k); d['snr_unlensed'] = d['snr_unlensed'] * np.sqrt(k)
    np.savez(os.path.join(OUT, f'fisher_soliton_LISA_mbbh{mb}.npz'), **d)
    print(mb, 'SNR', round(float(d['snr_unlensed']), 1))
