"""Final ULA detectability: combine FIONA (two schedules, incl. the w' > 400 rows rerun with OUT_TAG=_wrerun) and
bGO (bgo_ula.py) into one reliable Delta chi^2 per (M200, b) cell, for one (NAME, m_a).

Per cell, intrinsic-refit Delta chi^2 (vs no lens) of the ULA halo, in order of preference:
  'F'  FIONA, both schedules agree (fixed-intrinsic Delta chi^2 within TOL)            -> value = schedule A
  'G'  bGO, where FIONA is unconverged or not run, and bGO is in its validated regime:
       single image with r_c/xi_0 >= RC_BGO (large-core subcritical; bGO = FIONA within ~10% at r_c/xi_0 >= 13),
       or w'_max >= W_BGO (bGO = FIONA within 0.3 of ~170 at w'_max >= 110, and to 1e-5 relative at w'_max ~ 500-1100)
  'D'  decision only: FIONA unconverged but both schedules on the same side of the threshold -> range [min, max]
  'U'  undetermined (schedules straddle the threshold and bGO not valid)
b_max: crossing of the threshold on the cells with a value (lower / upper envelope using min / max of 'D' ranges);
'U' cells below the last detected b make the row undetermined (excluded, counted).
CDM reference: FIONA only (as the CDM scans), same rules 'F' / 'D'.
tau: one-z_L estimate (as ula_post.py), [low, high] from the two envelopes. Schive+16 suppression for ULA.

  python scripts/9_ula/ula_final.py BBH_30 1e-19     -> $ULA_DIR/final/final_<NAME>_<ma>.npz
Reads $ULA_DIR/raw (ula_detect.py) and $ULA_DIR/bgo (bgo_ula.py). Optional legacy inputs, merged when present:
raw/*_wrerun.npz (rows rerun at w' > 400), raw/*_mext.npz and bgo/*_mext.npz (LIGO grid extended to 10^10.5). With
the paper settings of ula_detect.py (M_GRID_HI = 10^10.5, W_MAX = 2400) these are not needed.

PSD_RESCALE (LISA only) multiplies W and the stored bGO Delta chi^2, i.e. rescales rho^2. It is needed only for raw
scans made with an older lisa_psd. Scans made with the current lisa_psd (20/3 fix and 4/5 inclination average) need
no rescale. The paper's LISA files (2026-12-07) were made from raw scans of 2026-12-06 that had the 20/3 fix but not
the inclination average (stored snr 2689 for SMBHB_1e6, vs 2405 in data/cdm/native_snr.npz), with PSD_RESCALE=0.8.
For raw scans made before the 2026-12-04 fix (neither factor) the value would be 20/3 x 4/5 = 5.333333333333333.
The right value is always (native SNR in data/cdm/native_snr.npz / snr stored in the raw file)^2.
"""
import os
import sys
import numpy as np
from scipy.stats import chi2, norm

NAME, MA = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1]
import ula_common as UC
CP = UC.cdm_post()
MU = UC.match_utils()
from colossus.cosmology import cosmology
from colossus.lss import mass_function
from astropy.cosmology import Planck18 as COSMO

cosmology.setCosmology('planck18')
HERE = UC.ULA_DIR
TOL, B_OK, RC_BGO, W_BGO = 0.02, 10.0, 10.0, 300.0
W_FIONA = float(os.environ.get('W_FIONA', 2400.0))            # FIONA validated against bGO at all b up to this w'max
M_TAU_MAX = float(os.environ.get('M_TAU_MAX', 3.2e10))       # tau over M200 <= 3e10 Msun, as the paper's CDM tau
THR = {'ula': chi2.isf(2 * norm.sf(3), 4), 'nfw': chi2.isf(2 * norm.sf(3), 3)}
DET = 'LIGO' if NAME == 'BBH_30' else 'LISA'


def load(sched):
    R = dict(np.load(f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2.npz', allow_pickle=True))
    fw = f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2_wrerun.npz'
    if os.path.exists(fw):
        Q = dict(np.load(fw, allow_pickle=True))
        rows = Q['done']
        for k, v in Q.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(rows) and k != 'M200':
                R[k][rows] = v[rows]
        R['done'] = R['done'] | rows
    R = extend(R, f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2_mext.npz', 'done')
    import glob
    # The direct FIONA runs at w'max ~ 1e4-4e4 (raw/*_whi*.npz, m_a = 1e-19) are NOT merged: in the single-image
    # region they give Delta chi^2 ~ 1e2-1e3 where bGO gives ~1e-9 (the two schedules agree, so the convergence test
    # does not catch it; check_whi.py). Up to w'max ~ 2400 (the _wrerun rows) FIONA matches bGO to < 1 in Delta chi^2.
    if os.environ.get('MERGE_WHI'):
        for pw in sorted(glob.glob(f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2_whi*.npz')):
            R = extend(R, pw, 'done', new_only=False)
    return R


def extend(R, path, key, new_only=True):
    """Pad the row arrays of R to the longer LIGO grid of the _mext run (M200 to 10^10.5) and fill its rows."""
    if not os.path.exists(path):
        return R
    Q = dict(np.load(path, allow_pickle=True))
    n0, n1 = len(R[key]), len(Q[key])
    rows = Q['done'] if 'done' in Q else Q['status'] < 2
    rows = rows & (np.arange(n1) >= n0) if (n1 > n0 and new_only) else rows
    for k, v in Q.items():
        if not (isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n1) or k not in R:
            continue
        r = R[k]
        if k == 'M200':
            R[k] = v; continue
        if r.shape[0] < n1:
            fill = False if r.dtype == bool else (2 if k == 'status' else (0 if r.dtype.kind in 'iu' else np.nan))
            r = np.concatenate([r, np.full((n1 - r.shape[0],) + r.shape[1:], fill, dtype=r.dtype)])
        r[rows] = v[rows]
        R[k] = r
    return R


A, B = load('steep_core'), load('cis_x2')
fb0 = f'{HERE}/bgo/bgo_{NAME}_{MA}.npz'
if os.path.exists(f'{HERE}/bgo/bgo_{NAME}_{MA}_mext.npz') and os.path.exists(fb0):
    _nb = len(np.load(f'{HERE}/bgo/bgo_{NAME}_{MA}_mext.npz')['M200'])
    for R in (A, B):
        n0 = len(R['done'])
        if n0 < _nb:                                     # FIONA rows absent for the new masses: pad as not run
            _M = np.load(f'{HERE}/bgo/bgo_{NAME}_{MA}_mext.npz')['M200']
            for k, v in list(R.items()):
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n0 and k != 'f' and k != 'wgt' and k != 'b_xi0':
                    fill = False if v.dtype == bool else (2 if k == 'status' else (0 if v.dtype.kind in 'iu' else np.nan))
                    R[k] = _M if k == 'M200' else np.concatenate([v, np.full((_nb - n0,) + v.shape[1:], fill, dtype=v.dtype)])
f, W, zs, zl, fs = A['f'], A['wgt'], float(A['z_s']), float(A['z_L']), float(A['f_star'])
if str(A['det']) == 'LISA' and os.environ.get('PSD_RESCALE'):   # raw scans made with the pre-fix lisa_psd
    W = W * float(os.environ['PSD_RESCALE'])                  # rho^2 rescale (exact), see the docstring
G = CP.g_theta(f, 30.0 / (1 + zs), zs, df=0.0625) if DET == 'LIGO' else CP.g_theta(f, 1e6, zs)
nm, nb = A['dchi2'].shape
bx = A['b_xi0']
fb = f'{HERE}/bgo/bgo_{NAME}_{MA}.npz'
BG = dict(np.load(fb)) if os.path.exists(fb) else None
if BG is not None:
    BG = extend(BG, f'{HERE}/bgo/bgo_{NAME}_{MA}_mext.npz', 'status')
if BG is not None and DET == 'LISA' and os.environ.get('PSD_RESCALE'):   # bGO Delta chi^2 stored at the scan's SNR:
    BG['d_bgo'] = BG['d_bgo'] * float(os.environ['PSD_RESCALE'])       # same factor as W (exact)


def tbest(X, span):
    good = W > 1e-3 * W.max()
    tau = -np.polyfit(2 * np.pi * f[good], np.unwrap(np.angle(X[good])), 1, w=np.sqrt(W[good]))[0]
    t, v = MU.best_time(X * np.exp(2j * np.pi * f * tau), f, fs, span)
    return tau + t, v


def dfix(F1, F2, span):
    _, v = tbest(F1 * np.conj(F2) * W, span)
    n1, n2 = np.sum(np.abs(F1) ** 2 * W), np.sum(np.abs(F2) ** 2 * W)
    return n2 * (1 - min(v / np.sqrt(n1 * n2), 1.0) ** 2)


def drefit(F, span):
    # F uses FIONA's e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
    F = np.conj(F)
    T0 = np.exp(-2j * np.pi * f * tbest(F * W, span)[0])
    T = T0 * np.sum(np.conj(T0) * F * W) / np.sum(W)
    return CP.gram_project(F - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)


ran = A['done'] & B['done'] & (A['status'] < 2)
exists = (A['status'] < 2) if BG is None else (BG['status'] < 2)
xi0 = np.where(np.isfinite(A['xi0_pc']), A['xi0_pc'], BG['xi0_pc'] if BG is not None else np.nan)
res = dict(M200=A['M200'], b_xi0=bx, z_L=zl, z_s=zs, exists=exists, ran=ran, xi0_pc=xi0, rF_pc=A['rF_pc'])
for key, fk in (('ula', 'F0'), ('nfw', 'F_ref')):
    lo, hi = np.full((nm, nb), np.nan), np.full((nm, nb), np.nan)
    src = np.full((nm, nb), '-', dtype='<U1')
    fixA, fixB = np.full((nm, nb), np.nan), np.full((nm, nb), np.nan)
    for i in range(nm):
        if not exists[i]:
            continue
        span = MU.t_span(fs, xi0[i] / A['rF_pc'][i]) if ran[i] else None
        for k in range(nb):
            if bx[k] > B_OK:
                continue
            # FIONA at w'max > W_FIONA: its error grows at large b (Delta chi^2 ~ 30-180 at b = 10 xi_0 for w'max 2900-3500,
            # where bGO gives ~1e-9, with both schedules equally wrong). There, use bGO in single-image cells (ULA) and
            # drop b > 7 xi_0 (CDM reference, no bGO); FIONA is kept in multi-image cells, where it matches bGO to < 1%.
            hi_w = BG is not None and np.isfinite(BG['wmax'][i]) and BG['wmax'][i] > W_FIONA
            fiona_cell = ran[i] and not (hi_w and ((key == 'ula' and BG['nimg'][i, k] == 1) or (key == 'nfw' and bx[k] > 7.0)))
            if fiona_cell:
                FA, FB = A[fk][i, k], B[fk][i, k]
                one = np.ones_like(FA)
                fixA[i, k], fixB[i, k] = dfix(one, FA, span), dfix(one, FB, span)
                dA, dB = drefit(FA, span), drefit(FB, span)
                if abs(fixA[i, k] - fixB[i, k]) <= TOL * max(abs(fixB[i, k]), 1e-12):
                    lo[i, k] = hi[i, k] = dA; src[i, k] = 'F'; continue
            bgo_ok = (key == 'ula' and BG is not None and np.isfinite(BG['d_bgo'][i, k])
                      and ((BG['nimg'][i, k] == 1 and BG['rc_xi0'][i] >= RC_BGO) or BG['wmax'][i] >= W_BGO))
            if bgo_ok:
                lo[i, k] = hi[i, k] = BG['d_bgo'][i, k]; src[i, k] = 'G'; continue
            if fiona_cell:
                a, b = sorted((dA, dB))
                lo[i, k], hi[i, k] = a, b
                src[i, k] = 'D' if (a > THR[key]) == (b > THR[key]) else 'U'
    res.update({f'{key}__lo': lo, f'{key}__hi': hi, f'{key}__src': src, f'{key}__fixA': fixA, f'{key}__fixB': fixB})

    # b_max envelopes per row
    bm = np.zeros((2, nm)); fl = np.zeros(nm, int)
    for i in range(nm):
        if not exists[i]:
            fl[i] = 8; continue
        for e, S in enumerate((lo[i], hi[i])):
            ok = np.isfinite(S) & (src[i] != 'U')
            if ok.sum() < 2:
                fl[i] = 9; continue
            bm[e, i], f_ = CP.crossing(bx[ok], S[ok], THR[key], True)
            if f_ == 1:
                fl[i] = max(fl[i], 1)
            und = (src[i] == 'U') & (bx < bm[e, i] * 1.0001) if bm[e, i] > 0 else np.zeros(nb, bool)
            if (src[i] == 'U').any() and (bm[e, i] == 0 or und.any()):
                fl[i] = 9
    res[f'{key}__bmax'] = bm; res[f'{key}__flag'] = fl

M = A['M200']
dndlnM = mass_function.massFunction(M * COSMO.h, zl, mdef='200c', model='tinker08', q_out='dndlnM') * COSMO.h ** 3
M0 = 1.6e10 * (float(MA) / 1e-22) ** (-4 / 3)
supp = (1 + (M / M0) ** -1.1) ** -2.2
chiS = COSMO.comoving_distance(zs).value
for key in ('ula', 'nfw'):
    S = supp if key == 'ula' else 1.0
    good = res[f'{key}__flag'] < 8
    sig = np.pi * (res[f'{key}__bmax'] * np.nan_to_num(xi0) * 1e-6 * (1 + zl)) ** 2 * good
    ig = dndlnM * S * sig * (M <= M_TAU_MAX)                 # same mass range as the CDM optical depth
    res[f'{key}__dtaudlnM'] = ig
    res[f'{key}__tau'] = 0.5 * chiS * np.trapezoid(ig, np.log(M), axis=1)            # [low, high]
    res[f'{key}__n_undet_rows'] = int((res[f'{key}__flag'] == 9).sum())
res.update(dndlnM=dndlnM, supp=supp, chiS=chiS)
os.makedirs(f'{HERE}/final', exist_ok=True)
np.savez(f'{HERE}/final/final_{NAME}_{MA}.npz', **res)
kb = int(np.argmin(np.abs(bx - 1.0)))
print(f'===== {NAME} m_a {MA}: tau ULA [{res["ula__tau"][0]:.3g}, {res["ula__tau"][1]:.3g}]  CDM '
      f'[{res["nfw__tau"][0]:.3g}, {res["nfw__tau"][1]:.3g}]  undetermined rows ULA {res["ula__n_undet_rows"]} '
      f'CDM {res["nfw__n_undet_rows"]}')
for i in np.where(exists)[0]:
    print(f'  {M[i]:8.2e} src {"".join(res["ula__src"][i][:12])} d(b=xi0) [{res["ula__lo"][i, kb]:.3g}, '
          f'{res["ula__hi"][i, kb]:.3g}] bmax [{res["ula__bmax"][0, i]:.3g}, {res["ula__bmax"][1, i]:.3g}] '
          f'flag {res["ula__flag"][i]} | CDM src {"".join(res["nfw__src"][i][:12])} bmax {res["nfw__bmax"][1, i]:.3g}')
