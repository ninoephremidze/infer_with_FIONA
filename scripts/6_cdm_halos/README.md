# Cold-dark-matter halos (Paper II, Fig. `cdm_nfw_fisher`)

Detectability of NFW halos on the Diemer & Joyce (2019) concentration-mass relation, for the LIGO benchmark and the
four LISA binaries of the Fisher forecasts (full IMRPhenomD band, native signal-to-noise ratio).

The shipped results in `data/cdm/` reproduce the paper's figure (Paper II, Fig. `cdm_nfw_fisher`):

```bash
python paper/paper2/cdm_nfw_fisher.py          # -> outputs/figures/paper/cdm_nfw_fisher.{png,pdf}
python scripts/6_cdm_halos/plot_cdm_halos.py   # same thing (runs the paper script, the single source of the figure)
```

Shipped inputs and the steps that made them:

- `fiona_cdm_LIGO_BBH_30_{steep_core,cis_x2}.npz`: `fiona_cdm.py` (LIGO, two quadrature schedules).
- `native_snr.npz`: `native_snr.py` (native SNR of the four LISA binaries, full IMR band, `lisa_psd` with the 20/3
  fix and the 4/5 inclination average). Rerunning it overwrites `data/cdm/native_snr.npz` with identical values.
- `fiona_cdm_rate_post_SMBHB_{1e4..1e7}_imr.npz`: the chain below.

Full chain for the LISA binaries (raw FIONA runs go to `outputs/cdm/`, or `$CDM_RAW`. Each run takes 10-40 min on
112 cores and the raw files are 130-160 MB, so they are not shipped):

```bash
# 1. raw scans, two quadrature schedules (4x and 2x the CIS one), full band, native SNR
export LISA_BAND=imr NATIVE_SNR=1
for N in SMBHB_1e4 SMBHB_1e5 SMBHB_1e6; do
  for S in steep_core cis_x2; do
    python scripts/6_cdm_halos/fiona_cdm_rate.py $N --sched $S --out outputs/cdm/fiona_cdm_rate_${N}_${S}_imr.npz
  done
  # 2. third check with 8x the CIS schedule: M200 >= 1.8e10 Msun (grid indices 29-36) for all three binaries
  python scripts/6_cdm_halos/fiona_cdm_rate_x8.py $N --midx 29,30,31,32,33,34,35,36 \
      --out outputs/cdm/fiona_cdm_rate_${N}_x8_imr.npz
done
# and 1e9-1e10 Msun (grid indices 24-28) for 1e5 and 1e6 only
for N in SMBHB_1e5 SMBHB_1e6; do
  python scripts/6_cdm_halos/fiona_cdm_rate_x8.py $N --midx 24,25,26,27,28 \
      --out outputs/cdm/fiona_cdm_rate_${N}_x8lo_imr.npz
done
# 3. merge: 8x vs 4x where rerun, else 4x vs 2x  -> fiona_cdm_rate_<N>_{steep_core,cis_x2}_imrhi.npz
python scripts/6_cdm_halos/merge_x8.py SMBHB_1e4 SMBHB_1e5 SMBHB_1e6
# 10^7+10^7: run at SNR 1e3 (no NATIVE_SNR), two schedules, no 8x rerun (halo grid to 1e14 Msun)
unset NATIVE_SNR
for S in steep_core cis_x2; do
  python scripts/6_cdm_halos/fiona_cdm_rate.py SMBHB_1e7 --sched $S --out outputs/cdm/fiona_cdm_rate_SMBHB_1e7_${S}_imr1e3.npz
done
# 4. post-processing -> data/cdm/fiona_cdm_rate_post_<N>_imr.npz
for N in SMBHB_1e4 SMBHB_1e5 SMBHB_1e6; do
  IN_TAG=_imrhi TAG=_imr NATIVE_SNR=1 python scripts/6_cdm_halos/fiona_cdm_rate_post.py $N
done
IN_TAG=_imr1e3 TAG=_imr NATIVE_SNR=1 python scripts/6_cdm_halos/fiona_cdm_rate_post.py SMBHB_1e7
```

`NATIVE_SNR=1` in the post step rescales W and the fixed-intrinsic Delta chi^2 by (rho_native / rho_raw)^2, with
rho_native from `data/cdm/native_snr.npz` and rho_raw the `snr` stored in the raw file. It is needed for the
10^7+10^7 binary (raw run at SNR 1e3). For raw scans made with the current code at native SNR the factor is exactly 1,
so setting it is harmless.

Legacy raw scans. The shipped post files were made on 2026-12-06 from the raw scans of 2026-11 (`_imrhi` for
1e4-1e6, `_imr1e3` for 1e7), which predate the `lisa_psd` fix of 2026-12-04. Those raw files store the old native SNR
(51.0, 301.5 and 1041.5 for 1e4, 1e5, 1e6), and the post step with `NATIVE_SNR=1` rescaled them to the current values
in `native_snr.npz` (117.8, 696.2, 2405.2, 364.9), a factor 20/3 x 4/5 = 5.333 in rho^2. So for the old raw scans
`NATIVE_SNR=1` does the whole PSD correction. A fresh rerun of steps 1-4 with the current code gives the same post
files up to rounding (both PSD changes are constant factors), with no rescale knob beyond the one for the SNR-1e3 run.
`native_snr.py` reproduces the shipped `native_snr.npz` exactly with the current `lisa_psd`, so the former scratch
variant that applied the 4/5 factor by hand is no longer needed.

Convergence: only halos whose Delta chi^2 agrees to 2% between two schedules (and Fisher errors to 5%) are used.
Agreement between 2x and 4x alone is not sufficient above the masses quoted in the paper: there the 8x schedule
can differ by large factors, so the 8x check is part of the pipeline.

Optical depth: the scalar `<criterion>__tau` stored in `data/cdm/fiona_cdm_rate_post_*.npz` integrates
`<criterion>__dtau_dlnM` over the whole M200 grid, including masses beyond the convergence limit. The paper quotes tau
only for the 10^5 and 10^6 binaries, integrated up to M200 = 3.2e10 Msun (10^5: 5.5e-7, 4.1e-7, 7e-8 and
10^6: 4.2e-6, 3.8e-6, 9e-7 for LRT 3 sigma, B >= 100, LRT 5 sigma):

```python
import numpy as np
from scipy.integrate import trapezoid
d = np.load('data/cdm/fiona_cdm_rate_post_SMBHB_1e5_imr.npz')
k = d['M200'] <= 3.2e10
tau = trapezoid(d['LRT_3sig__dtau_dlnM'][k], np.log(d['M200'][k]))
```

Files: `scan_detect.py` (sources, band, SNR), `halo_born.py` (halo parameters), `nfw_stable.py` (NFW potential in a
form stable at x << r_s), `fiona_cdm.py` (LIGO), `fiona_cdm_rate.py` (LISA, all lens redshifts), `fiona_cdm_rate_post.py`
(intrinsic-parameter marginalization, likelihood-ratio and Bayes-factor criteria, optical depth).
