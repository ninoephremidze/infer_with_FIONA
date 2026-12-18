"""POPULATION GRID version (pbh_dchi2_pop.py DET M_tot,z z_S; source normalized to rho = 1, written to pop/).
Point-mass (PBH) lensing detectability Delta chi^2(M_Lz, y) for LIGO (the PE benchmark, 30+30 Msun at 500 Mpc,
SNR 31.7) or a LISA binary (equal mass, z_S = 3, last month, full IMRPhenomD band, native SNR), with the method of
GW-lensing-inference-with-FIONA/scripts/1_fisher/pbh_detectability.py: Delta chi^2 = rho_L^2 (1 - match^2), the match
maximized over the amplitude, phase and arrival time of the unlensed template.
F: FIONA's softened point lens where w <= 254 (steep_core schedule), referenced to the first-arriving image, and the
exact point-mass geometric-optics sum above w = 254 (two images, same reference). Frequencies log-spaced (512); the
time maximization is a direct scan around the first image plus two refinement passes.

The source is normalized to rho = 1, so the constant factors of the LISA PSD (20/3 fix, 4/5 inclination average) do
not enter the saved Delta chi^2 / rho^2.

  python scripts/10_pbh_population/pbh_dchi2_pop.py LIGO 60 0.105     (det, M_tot,z [Msol], z_S)
  MASS_EXT=1 python scripts/10_pbh_population/pbh_dchi2_pop.py LIGO 60 0.105   (LIGO M_Lz 1.3e5-1e11, merge_ligo_ext.py)
    -> $PBH_POP_DIR/pbh_dchi2_<DET>_M<M_tot,z>_z<z_S>[_ext].npz   (default outputs/pbh_population/pop)
Slurm: slurm/pbh_dchi2_pop.sh; the paper's source grid is in paper/README.md.
"""
import os, sys, time
import finufft  # noqa: F401
import numpy as np
from infer_with_fiona import paths, quadrature, table
quadrature.get_schedule('steep_core').apply()
from infer_with_fiona import dm_conversions as D
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fisher import (imrphenomd_pycbc_amplitude, ligo_o4_psd, lisa_psd, f_1month, luminosity_distance)
from infer_with_fiona.fisher.fisher import _inner_product
from infer_with_fiona.fisher.utils import G_over_c3_Msun
OUT_DIR = os.environ.get('PBH_POP_DIR', str(paths.OUTPUTS_DIR / 'pbh_population' / 'pop'))
os.makedirs(OUT_DIR, exist_ok=True)

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
MTOW = 8 * np.pi * G_over_c3_Msun
W_FIONA = 254.0
Y_FIONA = float(os.environ.get('Y_FIONA', 5.0))
DET, MTZ, ZS = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])    # detector-frame total mass, q = 1
m_src = MTZ / 2 / (1 + ZS)
if DET == 'LIGO':      # O4 PSD, 20 Hz to the IMRPhenomD cutoff (as bgo_pop.py)
    f_hi = min(0.2 / (MTZ * 4.925491e-6), 2048.0)
    f = np.geomspace(20.0, f_hi, 512)
    h0 = imrphenomd_pycbc_amplitude(f, m_src, m_src, ZS, 1000.0, 20.0, f_hi, delta_f=0.25)
    S = ligo_o4_psd(f)
    MASSES = np.geomspace(1.0, 1e5, 41)
    if os.environ.get('MASS_EXT') == '1':          # extension above the original grid (merged by merge_ligo_ext.py)
        MASSES = np.geomspace(1e5, 1e11, 49)[1:]
else:                  # last month before merger to the cutoff, as bgo_pop.py
    f_lo = max(f_1month(2 * m_src, 0.25, ZS), 1e-4); f_hi = min(0.2 / (MTZ * 4.925491e-6), 1.0)
    f = np.geomspace(f_lo, f_hi, 512)
    h0 = imrphenomd_pycbc_amplitude(f, m_src, m_src, ZS, luminosity_distance(ZS), f_lo, f_hi, delta_f=1e-7)
    S = lisa_psd(f)
    MASSES = np.geomspace(1e2, 1e11, 46)
keep = h0 > 0
f, h0, S = f[keep], h0[keep], S[keep]
h0 = h0 / np.sqrt(_inner_product(h0, h0, S, f))     # rho = 1: saved Delta chi^2 is Delta chi^2 / rho^2
z_s = ZS
tag = f'{DET}_M{MTZ:g}_z{ZS:g}' + ('_ext' if os.environ.get('MASS_EXT') == '1' else '')
YS = np.geomspace(0.03, 60.0, 80)
wgt = np.abs(h0) ** 2 / S * np.gradient(f)          # 4 x this x |F|^2 summed = rho^2 (trapezoid-like on the log grid)
norm0 = 4 * np.sum(wgt)
print(f'{tag}: z_S {z_s:.3f}, band {f[0]:.3g}-{f[-1]:.3g} Hz, SNR {np.sqrt(norm0):.1f}', flush=True)


def go_point(w, y):
    """Point-mass geometric optics, referenced to the first-arriving (minimum) image: F = sqrt(mu+) - i sqrt(|mu-|) e^{i w dT}."""
    s = np.sqrt(y * y + 4.0)
    mup, mum = 0.5 * ((y * y + 2) / (y * s) + 1), 0.5 * ((y * y + 2) / (y * s) - 1)
    dT = 0.5 * y * s + np.log((s + y) / (s - y))
    return np.sqrt(mup) - 1j * np.sqrt(mum) * np.exp(1j * w * dT)


def phi_min(y):
    x = 0.5 * (y + np.sqrt(y * y + 4.0))
    return 0.5 * (x - y) ** 2 - np.log(x)


lens = [table.make_lens('PointLens', table.POINT_LENS_SOFTENING)]
solver = FresnelNUFHTLensBatched(lens, gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)


def F_of(M):
    w = MTOW * M * f
    F = np.empty((len(f), len(YS)), complex)
    F[:] = go_point(w[:, None], YS[None, :])            # GO everywhere, replaced by FIONA where needed
    lo = w <= W_FIONA
    near = YS <= Y_FIONA                                 # far from the lens the faint second image is in GO
    if lo.any() and near.any():
        Ff = solver(w[lo], YS[near])[:, 0, :]
        F[np.ix_(lo, near)] = Ff * np.exp(-1j * np.outer(w[lo], phi_min(YS[near])))
    return F


def best_match(X, tmax):
    """max_t |sum_j X_j e^{2 pi i f_j t}| over |t| <= tmax, scan + two refinements."""
    ts = np.linspace(-tmax, tmax, 801)
    v = np.abs(np.exp(2j * np.pi * np.outer(ts, f)) @ X)
    tb, half = ts[np.argmax(v)], ts[1] - ts[0]
    for _ in range(2):
        tt = tb + np.linspace(-half, half, 41)
        v = np.abs(np.exp(2j * np.pi * np.outer(tt, f)) @ X)
        tb, half = tt[np.argmax(v)], half / 20
    return v.max()


dchi2 = np.full((len(MASSES), len(YS)), np.nan); rhoL = np.full_like(dchi2, np.nan)
t0 = time.time()
for i, M in enumerate(MASSES):
    F = F_of(M)
    for k in range(len(YS)):
        nL = 4 * np.sum(np.abs(F[:, k]) ** 2 * wgt)
        X = F[:, k] * wgt
        m = 4 * best_match(X, 2.0 / f[np.argmax(wgt)]) / np.sqrt(nL * norm0)
        rhoL[i, k], dchi2[i, k] = np.sqrt(nL), nL * (1 - min(m, 1.0) ** 2)
    np.savez(os.path.join(OUT_DIR, f'pbh_dchi2_{tag}.npz'),
             M_Lz=MASSES, y=YS, dchi2=dchi2, rho_L=rhoL, z_s=z_s, snr=np.sqrt(norm0))      # partial save
    print(f'M_Lz {M:9.3g} (w_max {MTOW * M * f[-1]:.3g}): dchi2(y=0.3,1,3,10,30) = '
          + ' '.join(f'{np.interp(yy, YS, dchi2[i]):.3g}' for yy in (0.3, 1, 3, 10, 30)) + f'   [{time.time() - t0:.0f} s]', flush=True)
np.savez(os.path.join(OUT_DIR, f'pbh_dchi2_{tag}.npz'),
         M_Lz=MASSES, y=YS, dchi2=dchi2, rho_L=rhoL, z_s=z_s, snr=np.sqrt(norm0))
print('done', time.time() - t0)
