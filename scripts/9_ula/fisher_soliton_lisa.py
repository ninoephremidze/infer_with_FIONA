"""LISA Fisher forecasts for the ULA soliton lens (Schive profile, ULASoliton), for one of the paper's four LISA binaries
(equal-mass, z_S = 3, last month before merger, full IMRPhenomD band up to M f = 0.2, native SNR), as in
scripts/1_fisher/core_size_fisher.py (LISA branch). The lens part: F from FIONA (steep_core schedule, w <= 254),
referenced to the first-arriving image before differencing (ref_call), central differences in ln M_Lz, y, r_s.
Six-parameter Fisher {ln M_Lz, y, r_s, ln D_L, phi_0, t_c}; sigma and covariance of (ln M_Lz, y, r_s), others marginalized.

Grid: M_Lz from 3 decades below the heaviest lens with w_max <= 254 up to it (13 values) plus the lens mass paired
with the source in the paper (w = 10 at f_*, the 90% SNR^2 frequency), r_s in RS, y in YS.

  python scripts/9_ula/fisher_soliton_lisa.py 1e6     -> outputs/ula_lisa_fisher/fisher_soliton_LISA_mbbh1e6.npz
  (or $ULA_FISHER_DIR; Slurm: slurm/ula_lisa_fisher.sh 1e6, 35-55 min on 112 cores per binary)

lisa_psd includes the 20/3 fix and the 4/5 inclination average, so a fresh run gives the paper's grids directly
(shipped in data/paper/ula_lisa_fisher/). The shipped grids were computed on 2026-11-30 with the pre-fix lisa_psd and
then rescaled exactly (pure Fisher matrices at the native SNR): cov / k, sigma / sqrt(k), SNRs x sqrt(k), with
k = 20/3 x 4/5 = 5.333 (rescale_fisher_grids.py).
"""
import os, sys, time
import finufft  # noqa: F401
import numpy as np
from infer_with_fiona import paths, quadrature
quadrature.get_schedule('steep_core').apply()
from infer_with_fiona.fiona.lenses import ULASoliton
from infer_with_fiona.fisher import f_1month, imrphenomd_pycbc_amplitude, lisa_psd, luminosity_distance
from infer_with_fiona.fisher.fisher import _inner_product
from infer_with_fiona.fisher.lensing import _make_solver, _DEFAULT_GL_DIR
from infer_with_fiona.fisher.utils import G_over_c3_Msun

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
MTOW = 8 * np.pi * G_over_c3_Msun
W_MAX, EPS = 254.0, 5e-6
mbbh = float(sys.argv[1])
SMOKE = len(sys.argv) > 2 and sys.argv[2] == 'smoke'
z_s = 3.0
D_L = luminosity_distance(z_s)
M_tot, eta = 2 * mbbh, 0.25
f_lo = max(f_1month(M_tot, eta, z_s), 1e-4)
f_hi = min(0.2 / (M_tot * (1 + z_s) * 4.925491e-6), 1.0)
f = np.logspace(np.log10(f_lo), np.log10(f_hi), 512)
h0 = imrphenomd_pycbc_amplitude(f, mbbh, mbbh, z_s, D_L, f_lo, f_hi, delta_f=1e-7)
S = lisa_psd(f)
snr = np.sqrt(_inner_product(h0, h0, S, f))
cum = np.cumsum(np.abs(h0) ** 2 / S * np.gradient(f)); f_star = float(np.interp(0.9 * cum[-1], cum, f))
M_pair = 10.0 / (MTOW * f_star)
M_top = W_MAX / (MTOW * f_hi * np.exp(EPS)) * 0.999
MS = np.unique(np.concatenate([np.logspace(np.log10(M_top) - 3, np.log10(M_top), 13), [M_pair] if M_pair <= M_top else []]))
RS = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5])
YS = np.array([0.1, 0.3, 0.6, 1.0])
if SMOKE:
    MS, RS = np.array([min(M_pair, M_top)]), np.array([0.5])
print(f'LISA {mbbh:.0e}+{mbbh:.0e}: band {f_lo:.3g}-{f_hi:.3g} Hz, SNR {snr:.1f}, f_* {f_star:.3g} Hz, '
      f'paired M_Lz {M_pair:.3g} (w_max {MTOW * M_pair * f_hi:.1f}), M_Lz grid {MS[0]:.3g}-{MS[-1]:.3g}', flush=True)


def phi_min(lens, y):
    from scipy.optimize import minimize_scalar
    T = lambda x: 0.5 * (x - y) ** 2 - float(lens.psi_r(abs(x)))
    xs = np.linspace(1e-4, y + 3.0, 3000)
    Tv = 0.5 * (xs - y) ** 2 - lens.psi_r(xs)
    k = int(np.argmin(Tv))
    r = minimize_scalar(T, bracket=(xs[max(k - 1, 0)], xs[k], xs[min(k + 1, len(xs) - 1)]), tol=1e-12)
    return min(float(r.fun), float(Tv[k]))


def ref_call(solver, lens, w, ys):
    F = solver(w, ys)
    return F * np.exp(-1j * np.outer(w, [phi_min(lens, y) for y in ys]))


def derivs(rs, M, ys, eps_rs):
    w = MTOW * M * f
    lb, lp, lm = ULASoliton(psi0=1.0, r_s=rs), ULASoliton(psi0=1.0, r_s=rs + eps_rs), ULASoliton(psi0=1.0, r_s=rs - eps_rs)
    sb = _make_solver(lb, _DEFAULT_GL_DIR, NW)
    n = len(ys)
    Fb = ref_call(sb, lb, w, np.concatenate([ys, ys + EPS, ys - EPS]))
    F, dy = Fb[:, :n], (Fb[:, n:2 * n] - Fb[:, 2 * n:]) / (2 * EPS)
    dL = (ref_call(sb, lb, w * np.exp(EPS), ys) - ref_call(sb, lb, w * np.exp(-EPS), ys)) / (2 * EPS)
    sp, sm = _make_solver(lp, _DEFAULT_GL_DIR, NW), _make_solver(lm, _DEFAULT_GL_DIR, NW)
    dr = (ref_call(sp, lp, w, ys) - ref_call(sm, lm, w, ys)) / (2 * eps_rs)
    return F, dL, dy, dr


def fisher(F, dL, dy, dr):
    h = F * h0
    der = [dL * h0, dy * h0, dr * h0, -h, 1j * h, 2j * np.pi * f * h]
    Fm = np.array([[_inner_product(a, b, S, f) for b in der] for a in der])
    cond = np.linalg.cond(Fm)
    C = np.linalg.pinv(Fm) if cond > 1e12 else np.linalg.inv(Fm)
    return np.sqrt(np.abs(np.diag(C)[:3])), cond, C[:3, :3], np.sqrt(_inner_product(h, h, S, f))


sig = np.full((len(MS), len(RS), len(YS), 3), np.nan); cond = np.full((len(MS), len(RS), len(YS)), np.nan)
cov = np.full((len(MS), len(RS), len(YS), 3, 3), np.nan); snr_l = np.full_like(cond, np.nan)
t0 = time.time()
for i, M in enumerate(MS):
    for j, rs in enumerate(RS):
        F, dL, dy, dr = derivs(rs, M, YS, 5e-3 * rs)
        for k in range(len(YS)):
            sig[i, j, k], cond[i, j, k], cov[i, j, k], snr_l[i, j, k] = fisher(F[:, k], dL[:, k], dy[:, k], dr[:, k])
        print(f'M_Lz {M:9.3g} r_s {rs:4g}: sigma(r_s) y=0.1/0.3/0.6/1 = ' + ' '.join(f'{v:.3g}' for v in sig[i, j, :, 2])
              + ' | sigma(lnM) ' + ' '.join(f'{v:.2g}' for v in sig[i, j, :, 0]) + f'   [{time.time() - t0:.0f} s]', flush=True)
tag = f'{mbbh:.0e}'.replace('+0', '')
OUT = os.environ.get('ULA_FISHER_DIR', str(paths.OUTPUTS_DIR / 'ula_lisa_fisher'))
os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, f'fisher_soliton_LISA_mbbh{tag}{"_smoke" if SMOKE else ""}.npz')
np.savez(fn, M_Lz=MS, r_s=RS, y=YS, sigma=sig, cond=cond, cov=cov, snr_lensed=snr_l, M_pair=M_pair, f_star=f_star,
         snr_unlensed=snr, z_s=z_s, D_L=D_L, mbbh=mbbh, f_lo=f_lo, f_hi=f_hi)
print(f'wrote {fn} in {time.time() - t0:.0f} s')
