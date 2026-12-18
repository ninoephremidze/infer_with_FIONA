"""Detectability of realistic ultralight-axion halos (Schive soliton in a cored NFW envelope, Laroche et al. 2022 /
pyHalo, infer_with_fiona.uldm_halo) for the LIGO benchmark or a LISA source, analogous to the collapsed-SIDM scan
(scripts/7_sidm_collapse/fiona_collapse.py), at one lens redshift (halfway to the source in comoving distance).

For each halo (m_a, M200) on the Diemer & Joyce c-M relation: the ULA halo and the NFW halo of the same M200 and c
(the CDM reference, truncated at r200 as in the SIDM scan), F(w) by FIONA at 14 impact parameters b / xi_0, with
xi_0 = max(R_E, r_F) (R_E: Einstein radius of the ULA halo, 0 if subcritical), and Delta chi^2 against no lens
(amplitude, phase, time refit). F is saved for the post-processing (intrinsic-parameter refit, b_max, tau).
In units of xi_0 the lens is
    psi(x) = ULASoliton(psi0 = q Sigma_0 / Sigma_cr, r_s = r_sol / xi_0).psi(x) + psi_env(x),
    psi_env = (kappa_n xs_n^2 / pi) P(x / xs_n),  kappa_n = rho_s r_s / Sigma_cr,  xs_n = r_s / xi_0   (uldm_halo.envelope).

  python scripts/9_ula/ula_detect.py LIGO BBH_30 --ma 1e-17 --sched steep_core
Paper settings (slurm/ula_detect.sh): M_GRID_HI=31622776601.683792 W_MAX=2400 LISA_BAND=imr NATIVE_SNR=1.
Writes $ULA_DIR/raw/ula_<NAME>_ma<ma>_<sched>_z<zidx><OUT_TAG>.npz (41 MB LIGO, 13 MB LISA).
Env: W_MAX (skip rows with w'_max above it), M_MIN / M_MAX (rerun only some rows), B_LIST (other b / xi_0), OUT_TAG."""
import finufft  # noqa: F401 -- must precede any fiona import
import argparse, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('det'); ap.add_argument('name')
ap.add_argument('--ma', type=float, required=True)
ap.add_argument('--sched', default='steep_core')
ap.add_argument('--zidx', type=int, default=2)
A = ap.parse_args()
from infer_with_fiona import paths, quadrature
quadrature.get_schedule(A.sched).apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona import sidm_collapse as SC, uldm_halo as UH
import ula_common as UC

MU = UC.match_utils()
GR = UC.grid(A.det, A.name, A.zidx)
SD = GR['SD']
NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
W_MAX = float(os.environ.get('W_MAX', 400.0))
M_MIN = float(os.environ.get('M_MIN', 0.0))           # rerun only rows with M200 >= M_MIN
M_MAX = float(os.environ.get('M_MAX', np.inf))        # ... and M200 <= M_MAX (one job per mass)
OUT_TAG = os.environ.get('OUT_TAG', '')
B_XI0, M200 = GR['B_XI0'], GR['M200']
f, WGT, F_STAR, z_s, zl = GR['f'], GR['WGT'], GR['F_STAR'], GR['z_s'], GR['z_L']
MSUN_S = UC.MSUN_S
ULAPhys, ula_params = UC.ULAPhys, UC.ula_params


def best(F1, F2, span):
    return MU.best_match_dchi2(F1, F2, f, WGT, F_STAR, span)


nm, nb, nf = len(M200), len(B_XI0), len(f)
out = dict(det=A.det, name=A.name, m_a=A.ma, M200=M200, z_L=zl, z_s=z_s, b_xi0=B_XI0, f=f, wgt=WGT, f_star=F_STAR,
           snr=SD.SNR, c200=np.full(nm, np.nan), rs_pc=np.full(nm, np.nan), rF_pc=np.full(nm, np.nan),
           RE_pc=np.full(nm, np.nan), xi0_pc=np.full(nm, np.nan), rc_pc=np.full(nm, np.nan), q=np.full(nm, np.nan),
           M_Lz=np.full(nm, np.nan), f_sol_E=np.full(nm, np.nan), status=np.zeros(nm, int),
           dchi2=np.full((nm, nb), np.nan), dchi2_ref=np.full((nm, nb), np.nan),
           dchi2_vs_ref=np.full((nm, nb), np.nan), F0=np.full((nm, nb, nf), np.nan, complex),
           F_ref=np.full((nm, nb, nf), np.nan, complex), done=np.zeros(nm, bool))
OUTF = os.path.join(UC.ULA_DIR, 'raw', f'ula_{A.name}_ma{A.ma:.0e}_{A.sched}_z{A.zidx}{OUT_TAG}.npz')
os.makedirs(os.path.dirname(OUTF), exist_ok=True)
print(f'{A.det} {A.name}: m_a {A.ma:.1e} eV, z_L {zl:.3f}, z_s {z_s:.3f}, f* {F_STAR:.3g} Hz, sched {A.sched}', flush=True)
t_all = time.time()
for i, M in enumerate(M200):
    t0 = time.time()
    if M < M_MIN or M > M_MAX:
        continue
    c = SC.concentration_dj19(M, zl)
    h = SC.nfw_halo(M, c, zl, z_s)
    rF = h['rs_pc'] / np.sqrt(8 * np.pi * MSUN_S * h['M_Lz'] * F_STAR)
    out['c200'][i], out['rs_pc'][i], out['rF_pc'][i] = c, h['rs_pc'], rF
    try:
        U = ula_params(A.ma, M, zl, z_s)
    except ValueError as e:                                 # no core-halo solution (q >= 0.5)
        out['status'][i] = 2
        print(f'M200 {M:.2e}: {e}', flush=True); continue
    RE = U['xiE_pc']
    out['status'][i] = 0 if RE > 0 else 1                   # 1: subcritical (no Einstein radius)
    out['M_Lz'][i], out['f_sol_E'][i] = U['M_Lz'], U['f_sol_E']
    xi0 = max(RE, rF)
    out['RE_pc'][i], out['xi0_pc'][i], out['rc_pc'][i], out['q'][i] = RE, xi0, U['rc_pc'], U['q']
    WP = (xi0 / rF) ** 2 * f / F_STAR
    if WP.max() > W_MAX:
        print(f'M200 {M:.2e}: w\'max {WP.max():.3g} > {W_MAX:g}, skipped', flush=True); continue
    rs_sol = U['rc_pc'] / UH.SQ091
    S0 = U['rho_c'] * rs_sol * UH.B_SIGMA
    lens = ULAPhys(U['q'] * S0 / U['Sigma_cr'], rs_sol / xi0, U['kappa_n'], h['rs_pc'] / xi0, U['ct'])
    ref = SIDMCollapsed(kappa=h['kappa'], c=c, xi_core=None, xs=h['rs_pc'] / xi0)
    ys = B_XI0.copy()
    solver = FresnelNUFHTLensBatched([lens, ref], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)
    raw = solver(WP, ys)
    psi_y = np.array([L.psi_r(ys) for L in (lens, ref)])
    Fall = raw * np.exp(1j * WP[:, None, None] * psi_y[None])
    span = MU.t_span(F_STAR, xi0 / rF)
    for k in range(nb):
        F0, Fr = Fall[:, 0, k], Fall[:, 1, k]
        out['F0'][i, k], out['F_ref'][i, k] = F0, Fr
        out['dchi2'][i, k] = best(np.ones_like(F0), F0, span)[0]
        out['dchi2_ref'][i, k] = best(np.ones_like(Fr), Fr, span)[0]
        out['dchi2_vs_ref'][i, k] = best(Fr, F0, span)[0]
    out['done'][i] = True
    kk = [int(np.argmin(np.abs(B_XI0 - b))) for b in (0.3, 1.0, 3.0)]
    print(f'M200 {M:.2e} c {c:.1f} R_E/r_F {RE / rF:.3g} r_c/xi0 {U["rc_pc"] / xi0:.3g} q {U["q"]:.3f} '
          f'M_Lz {out["M_Lz"][i]:.3g} | dchi2 ULA/NFW (b/xi0 = 0.3,1,3): '
          + ' '.join(f'{out["dchi2"][i, q]:.3g}/{out["dchi2_ref"][i, q]:.3g}' for q in kk)
          + f'  [{time.time() - t0:.0f} s]', flush=True)
    np.savez(OUTF, **out)
np.savez(OUTF, **out)
print(f'wrote {OUTF} in {time.time() - t_all:.0f} s', flush=True)
