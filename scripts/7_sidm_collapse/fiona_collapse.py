"""FIONA F(w) for core-collapsed SIDM field halos (Gilman et al. 2026, G26: TNFW + central cusp, Eqs. 12-18) on
the CDM c-M relation (Diemer & Joyce 2019), lensing the LIGO benchmark or a LISA source, on a grid of lens
redshifts, halo masses and impact parameters. For every point it also evaluates the uncollapsed reference halo
(the same TNFW, no central term), so that the post-processing (post_collapse.py) can compute
  * detection:       collapsed vs unlensed,
  * discrimination:  collapsed vs the best-fitting uncollapsed halo (linearized refit),
  * Fisher errors on (ln M200, ln c200, ln b, xi_core) and the optical depth.

Units. Lengths are in units of xi_0 = max(R_E, r_F): R_E is the Einstein radius of the fiducial collapsed halo
and r_F = r_s / sqrt(w_s(f_*)) its Fresnel radius at the source's reference frequency f_* (90% of the unlensed
SNR^2 below it; r_F does not depend on the lens). In these units w'(f) = (xi_0 / r_F)^2 f / f_* for every halo at
this z_L, so one FIONA call per (z_L, M200) evaluates the fiducial, all finite-difference neighbours and the
reference halo at all b. A halo (M200, c200) with scale radius r_s has
    psi'(x') = kappa xs^2 Psi(x'/xs),  xs = r_s / xi_0   ->  SIDMCollapsed(kappa, c200, xi_core, xs),
with Psi from infer_with_fiona.sidm_collapse. The phase exp(-i w' psi'(y')) (a time shift, absorbed by t_c) is
removed analytically, as in scripts/6_cdm_halos/fiona_cdm_rate.py.

Saved per (z_L, M200, b): Delta chi^2 (fixed intrinsic parameters, maximized over amplitude, phase and time, the
latter over +-max(2, 0.5 (xi_0/r_F)^2)/f_*, see match_utils.py; +-2/f_* before 2026-11-23 was too short) of
collapsed vs unlensed, reference vs unlensed and collapsed vs reference; F0, dF (4, n_f) for
(ln M200, ln c200, ln b, xi_core); the reference's F and dF (3, n_f); the 7x7 Fisher matrices for both steps
(eps[iz, i] in ln M200, ln c200, ln b; twice that in xi_core; eps_1 = min(1e-2, EPS_C / w'max), eps_2 = eps_1 / 3).

  python fiona_collapse.py LISA SMBHB_1e5 [--xi 0] [--sched steep_core] [--zidx 0,1] [--midx 3,4] [--out f.npz]
  python fiona_collapse.py LIGO BBH_30 --xi 1
"""
import finufft  # noqa: F401 -- must precede any fiona import
import argparse, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('det')
ap.add_argument('name')
ap.add_argument('--xi', type=float, default=0.0, help='fiducial xi_core (0: Gurian & May slope 2.6, 1: 2.95)')
ap.add_argument('--sched', default='steep_core')
ap.add_argument('--zidx', default=None)
ap.add_argument('--midx', default=None)
ap.add_argument('--out', default=None)
A = ap.parse_args()
sys.argv = [sys.argv[0], A.det, A.name]                     # scan_detect parses argv[1:3]

from infer_with_fiona import paths, quadrature
quadrature.get_schedule(A.sched).apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona import sidm_collapse as SC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '6_cdm_halos'))
import scan_detect as SD                                      # sources, band, noise, SNR, f_*
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_utils as MU                                      # time search wide enough for the primary image
from astropy.cosmology import Planck18 as COSMO, z_at_value

NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
W_MAX = float(os.environ.get('W_MAX', 400.0))   # skip halos with w'max above this (FIONA cost grows ~ w'max)
EPS_C = float(os.environ.get('EPS_C', 3e-4))   # converged steps: ~1e-6 at w' = 385, ~3e-5 at w' = 53 (step_scan.py)
# Steps in ln M200, ln c200, ln b: eps_1 = min(1e-2, EPS_C / w'max) and eps_1 / 3; xi_core steps are twice these.
# At high w' the image phases change by O(1) rad over a fixed step of 1e-2, and the near-degeneracy of the xi_core
# derivative with ln M200 and ln b then makes sigma(xi_core) wrong by orders of magnitude (step_scan.py).
def steps_for(w_max):
    e1 = min(1e-2, EPS_C / w_max)
    return (e1, e1 / 3), (2 * e1, 2 * e1 / 3)


EPS, EPS_XI = steps_for(1.0)                                  # (number of steps; per-point values set below)
B_XI0 = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])   # b / xi_0
XFRAC = np.array([0.1, 0.3, 0.5, 0.7, 0.9])                   # chi_L / chi_S
M200 = {'LIGO': np.geomspace(1e2, 1e7, 21), 'LISA': np.geomspace(1e5, 1e11, 25)}[A.det]
if os.environ.get('M200_GRID'):                               # "lo,hi,n", e.g. LISA 1e3,1e11,33 (paper figure)
    _lo, _hi, _n = os.environ['M200_GRID'].split(',')
    M200 = np.geomspace(float(_lo), float(_hi), int(_n))
f, WGT, F_STAR, z_s = SD.f, SD.WGT, SD.F_STAR, SD.z_s
CHI_S = COSMO.comoving_distance(z_s)
ZL = np.array([float(z_at_value(COSMO.comoving_distance, x * CHI_S)) for x in XFRAC])
ZI = range(len(ZL)) if A.zidx is None else [int(i) for i in A.zidx.split(',')]
MI = range(len(M200)) if A.midx is None else [int(i) for i in A.midx.split(',')]
MSUN_S = 4.925490947e-6                                       # G Msun / c^3 [s]


def w_rs(M_Lz, freq):
    """Dimensionless frequency in r_s units (M_Lz: mass whose Einstein radius is r_s)."""
    return 8 * np.pi * MSUN_S * M_Lz * np.asarray(freq, float)


def lens_of(M, c, zl, xi, xi0_pc):
    h = SC.nfw_halo(M, c, zl, z_s)
    return SIDMCollapsed(kappa=h['kappa'], c=c, xi_core=xi, xs=h['rs_pc'] / xi0_pc)


def best_match_dchi2(F1, F2, span):
    """rho^2 (1 - match^2) of F2 h0 against F1 h0, maximized over amplitude, phase and time in [-span, span]."""
    return MU.best_match_dchi2(F1, F2, f, WGT, F_STAR, span)


def fisher_mat(F0, dF):
    der = list(dF) + [F0, 1j * F0, 2j * np.pi * f * F0]
    return np.array([[np.sum(np.real(np.conj(a) * b) * WGT) for b in der] for a in der])


nz, nm, nb, ne, nf = len(ZL), len(M200), len(B_XI0), len(EPS), len(f)
out = dict(det=A.det, name=A.name, xi_core=A.xi, M200=M200, z_L=ZL, xfrac=XFRAC, b_xi0=B_XI0, f=f, wgt=WGT,
           f_star=F_STAR, z_s=z_s, snr=SD.SNR, eps_c=EPS_C, eps=np.full((len(ZL), len(M200), 2), np.nan),
           c200=np.full((nz, nm), np.nan), kappa=np.full((nz, nm), np.nan), rs_pc=np.full((nz, nm), np.nan),
           rF_pc=np.full((nz, nm), np.nan), RE_pc=np.full((nz, nm), np.nan), xi0_pc=np.full((nz, nm), np.nan),
           f_central=np.full((nz, nm), np.nan),
           dchi2=np.full((nz, nm, nb), np.nan), tbest=np.full((nz, nm, nb), np.nan),
           dchi2_ref=np.full((nz, nm, nb), np.nan), tbest_ref=np.full((nz, nm, nb), np.nan),
           dchi2_vs_ref=np.full((nz, nm, nb), np.nan),
           F0=np.full((nz, nm, nb, nf), np.nan, complex), dF=np.full((nz, nm, nb, 4, nf), np.nan, complex),
           F_ref=np.full((nz, nm, nb, nf), np.nan, complex),
           dF_ref=np.full((nz, nm, nb, 3, nf), np.nan, complex),
           fish=np.full((nz, nm, nb, ne, 7, 7), np.nan), done=np.zeros((nz, nm), bool))
out_path = A.out or os.path.join(os.environ.get('COLLAPSE_RAW', str(paths.OUTPUTS_DIR / 'sidm_collapse')),
                                 f'fiona_collapse_{A.name}_xi{A.xi:g}_{A.sched}.npz')
os.makedirs(os.path.dirname(out_path), exist_ok=True)
print(f'{A.det} {A.name}: xi_core {A.xi:g}, {nf} freqs, f* {F_STAR:.3g} Hz, z_s {z_s:.3f}, z_L {np.round(ZL, 3)}, '
      f'sched {A.sched}, {NW} workers', flush=True)
t_all = time.time()
for iz in ZI:
    zl = ZL[iz]
    CC = np.array([SC.concentration_dj19(m, zl) for m in M200])
    for i in MI:
        t0 = time.time()
        M, c = M200[i], CC[i]
        h = SC.nfw_halo(M, c, zl, z_s)
        rF = h['rs_pc'] / np.sqrt(w_rs(h['M_Lz'], F_STAR))
        pot = SC.CollapsedPotential(c, A.xi)
        uE = SC.einstein_radius(pot, h['kappa'])
        RE = uE * h['rs_pc'] if np.isfinite(uE) else 0.0
        xi0 = max(RE, rF)
        WP = (xi0 / rF) ** 2 * f / F_STAR                       # w' in xi_0 units
        EPS, EPS_XI = steps_for(WP.max())
        out['eps'][iz, i] = EPS
        out['c200'][iz, i], out['kappa'][iz, i], out['rs_pc'][iz, i] = c, h['kappa'], h['rs_pc']
        out['rF_pc'][iz, i], out['RE_pc'][iz, i], out['xi0_pc'][iz, i] = rF, RE, xi0
        out['f_central'][iz, i] = pot.prof['f_central']
        if WP.max() > W_MAX:                                     # deep geometric optics: cost ~ w'max, skipped
            print(f'z_L {zl:.3f} M200 {M:.2e}: w\'max {WP.max():.3g} > W_MAX {W_MAX:g}, skipped', flush=True)
            continue
        L = lambda MM, cc, xx: lens_of(MM, cc, zl, xx, xi0)
        lenses = [L(M, c, A.xi)]                                 # 0: fiducial collapsed
        for e, ex in zip(EPS, EPS_XI):                           # 1 + 6 ie + (0..5): M+-, c+-, xi+-
            lenses += [L(M * np.exp(e), c, A.xi), L(M * np.exp(-e), c, A.xi),
                       L(M, c * np.exp(e), A.xi), L(M, c * np.exp(-e), A.xi),
                       L(M, c, A.xi + ex), L(M, c, A.xi - ex)]
        i_ref = len(lenses)                                      # reference (uncollapsed TNFW): fiducial, then
        lenses += [L(M, c, None)]                                # i_ref + 1 + 4 ie + (0..3): M+-, c+-
        for e in EPS:
            lenses += [L(M * np.exp(e), c, None), L(M * np.exp(-e), c, None),
                       L(M, c * np.exp(e), None), L(M, c * np.exp(-e), None)]
        ys = np.array([bb * s for bb in B_XI0 for s in [1.0] + [np.exp(sg * e) for e in EPS for sg in (1, -1)]])
        solver = FresnelNUFHTLensBatched(lenses, gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)
        raw = solver(WP, ys)
        psi_y = np.array([Lz.psi_r(ys) for Lz in lenses])
        Fall = raw * np.exp(1j * WP[:, None, None] * psi_y[None])
        nyb = 1 + 2 * ne
        span = MU.t_span(F_STAR, xi0 / rF)
        for k in range(nb):
            jb = k * nyb
            F0, Fr = Fall[:, 0, jb], Fall[:, i_ref, jb]
            out['dchi2'][iz, i, k], out['tbest'][iz, i, k] = best_match_dchi2(np.ones_like(F0), F0, span)
            out['dchi2_ref'][iz, i, k], out['tbest_ref'][iz, i, k] = best_match_dchi2(np.ones_like(Fr), Fr, span)
            out['dchi2_vs_ref'][iz, i, k] = best_match_dchi2(Fr, F0, span)[0]
            out['F0'][iz, i, k], out['F_ref'][iz, i, k] = F0, Fr
            for ie, (e, ex) in enumerate(zip(EPS, EPS_XI)):
                l0, r0 = 1 + 6 * ie, i_ref + 1 + 4 * ie
                yb = (Fall[:, 0, jb + 1 + 2 * ie] - Fall[:, 0, jb + 2 + 2 * ie]) / (2 * e)
                dF = ((Fall[:, l0, jb] - Fall[:, l0 + 1, jb]) / (2 * e),
                      (Fall[:, l0 + 2, jb] - Fall[:, l0 + 3, jb]) / (2 * e),
                      yb,
                      (Fall[:, l0 + 4, jb] - Fall[:, l0 + 5, jb]) / (2 * ex))
                out['fish'][iz, i, k, ie] = fisher_mat(F0, dF)
                if ie == 0:
                    out['dF'][iz, i, k] = np.array(dF)
                    out['dF_ref'][iz, i, k] = np.array([
                        (Fall[:, r0, jb] - Fall[:, r0 + 1, jb]) / (2 * e),
                        (Fall[:, r0 + 2, jb] - Fall[:, r0 + 3, jb]) / (2 * e),
                        (Fall[:, i_ref, jb + 1] - Fall[:, i_ref, jb + 2]) / (2 * e)])
        out['done'][iz, i] = True
        kk = [int(np.argmin(np.abs(B_XI0 - b))) for b in (0.3, 1.0, 3.0, 10.0)]
        print(f'z_L {zl:.3f} M200 {M:.2e} c {c:.1f} kappa {h["kappa"]:.2e} f_cen {pot.prof["f_central"]:.3f} '
              f'R_E/r_F {RE / rF:.3g} w\'max {WP.max():.3g} | dchi2 coll/ref/coll-vs-ref (b/xi0=0.3,1,3,10): '
              + ' '.join(f'{out["dchi2"][iz, i, q]:.3g}/{out["dchi2_ref"][iz, i, q]:.3g}/'
                         f'{out["dchi2_vs_ref"][iz, i, q]:.3g}' for q in kk)
              + f'  [{time.time() - t0:.0f} s]', flush=True)
        np.savez(out_path, **out)                                # after every halo, so a timeout loses one point
np.savez(out_path, **out)
print(f'wrote {out_path} in {time.time() - t_all:.0f} s', flush=True)
