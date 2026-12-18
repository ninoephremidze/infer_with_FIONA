"""b_max beyond 10 xi_0 for LISA SMBHB_1e6, m_a = 1e-19 eV (raw/*_z2_bext.npz, run_bext.sh): the rows M200 = 1e10-3.2e10
reached the b = 10 xi_0 edge of the ULA grid (ula_final.py, B_OK = 10). Per cell the intrinsic-refit Delta chi^2 as in
ula_final.py ('F' if the two schedules agree on the fixed-intrinsic Delta chi^2 within TOL); b_max from the crossing of
the 3 sigma threshold; tau recomputed with these b_max. Writes final/final_SMBHB_1e6_1e-19_bext.npz (final file + new
b_max / tau) and prints the change.
  sbatch -J ulaBext_steep_core slurm/ula_detect_bext.sh steep_core      (and cis_x2)
  python scripts/9_ula/ula_final.py SMBHB_1e6 1e-19
  python scripts/9_ula/post_bext.py        -> $ULA_DIR/final/final_SMBHB_1e6_1e-19_bext.npz
The raw W is rescaled to the native SNR of data/cdm/native_snr.npz (factor 1 for scans made with the current lisa_psd,
0.8 for the paper's 2026-12-08 scans, which lacked the inclination average)."""
import os, sys
import numpy as np
from scipy.stats import chi2, norm

sys.argv = sys.argv[:1]
import ula_common as UC
from infer_with_fiona import paths
HERE = UC.ULA_DIR
CP = UC.cdm_post()
MU = UC.match_utils()

TOL = 0.02
THR = chi2.isf(2 * norm.sf(3), 4)
A = dict(np.load(f'{HERE}/raw/ula_SMBHB_1e6_ma1e-19_steep_core_z2_bext.npz', allow_pickle=True))
B = dict(np.load(f'{HERE}/raw/ula_SMBHB_1e6_ma1e-19_cis_x2_z2_bext.npz', allow_pickle=True))
f, W, zs, fs = A['f'], A['wgt'], float(A['z_s']), float(A['f_star'])
# the stored final file is at the native SNR of native_snr.npz (2405, IMR band), the raw scan W at SNR 2689:
SNR_T = float(np.load(paths.DATA_DIR / 'cdm' / 'native_snr.npz')['SMBHB_1e6'])
W = W * (SNR_T / float(A['snr'])) ** 2
G = CP.g_theta(f, 1e6, zs)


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
    F = np.conj(F)
    T0 = np.exp(-2j * np.pi * f * tbest(F * W, span)[0])
    T = T0 * np.sum(np.conj(T0) * F * W) / np.sum(W)
    return CP.gram_project(F - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)


Fin = dict(np.load(f'{HERE}/final/final_SMBHB_1e6_1e-19.npz', allow_pickle=True))
bx = A['b_xi0']
newb = Fin['ula__bmax'].copy(); newfl = Fin['ula__flag'].copy()
for i in np.where(A['done'] & B['done'])[0]:
    span = MU.t_span(fs, A['xi0_pc'][i] / A['rF_pc'][i])
    d, ok = [], []
    for k in range(len(bx)):
        one = np.ones_like(A['F0'][i, k])
        a, b = dfix(one, A['F0'][i, k], span), dfix(one, B['F0'][i, k], span)
        d.append(drefit(A['F0'][i, k], span)); ok.append(abs(a - b) <= TOL * max(abs(b), 1e-12))
    d, ok = np.array(d), np.array(ok)
    j = int(np.argmin(abs(Fin['M200'] - A['M200'][i])))
    bm, fl = CP.crossing(bx[ok], d[ok], THR, True)
    print(f'M200 {A["M200"][i]:.3g}: b/xi0 ' + ' '.join(f'{b:g}:{v:.3g}{"" if o else "*"}' for b, v, o in zip(bx, d, ok))
          + f' | b_max {Fin["ula__bmax"][0, j]:.3g} -> {bm:.3g} (edge flag {fl})   (* = schedules disagree)')
    newb[:, j] = bm; newfl[j] = fl
M, xi0, zl = Fin['M200'], np.nan_to_num(Fin['xi0_pc']), float(Fin['z_L'])
sig = np.pi * (newb * xi0 * 1e-6 * (1 + zl)) ** 2 * (newfl < 8)
ig = Fin['dndlnM'] * Fin['supp'] * sig * (M <= 3.2e10)
tau = 0.5 * float(Fin['chiS']) * np.trapezoid(ig, np.log(M), axis=1)
print(f'tau: {Fin["ula__tau"][0]:.4g} -> {tau[0]:.4g}  ({tau[0] / Fin["ula__tau"][0] - 1:+.1%})')
Fin.update(ula__bmax=newb, ula__flag=newfl, ula__dtaudlnM=ig, ula__tau=tau)
np.savez(f'{HERE}/final/final_SMBHB_1e6_1e-19_bext.npz', **Fin)
