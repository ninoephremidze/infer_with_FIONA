"""Post-processing of fiona_collapse_<NAME>_xi<XI>_<sched>.npz (two quadrature schedules) for core-collapsed SIDM
halos (G26 profile): intrinsic-parameter marginalization, detection and discrimination criteria, Fisher errors on
xi_core, and the optical depth. Intrinsic parameters (ln Mc, eta, chi) enter as in
scripts/6_cdm_halos/fiona_cdm_rate_post.py (whose g_theta, gram_project are reused).

1. Detection (collapsed halo vs no lens). Delta chi^2_int: residual between the lensed signal and the best unlensed
   template, after a linearized refit of amplitude, phase, time and intrinsic parameters. Likelihood-ratio test
   with k = 4 extra parameters (ln M200, ln c200, ln b, xi_core): 3 sigma (16.3) and 5 sigma (34.6).
2. Discrimination (collapsed vs uncollapsed halo). Residual between the collapsed signal and the uncollapsed TNFW
   halo of the same (M200, c200, b), with the reference's amplitude, phase and time maximized and a linearized
   refit of the intrinsic parameters. We quote Delta chi^2 >= 9 (3 sigma) and 25 (5 sigma). The halo parameters
   of the reference are NOT refit: a linearized refit of (ln M200, ln c200, ln b) is invalid here (it needs shifts
   of ln M200 ~ 1e2-1e5, because an uncollapsed halo of similar mass barely lenses), and a nonlinear best fit over
   all uncollapsed halos needs a template bank.
3. Fisher errors: 10x10 in (ln M200, ln c200, ln b, xi_core, ln A, phi_0, t_c, ln Mc, eta, chi). sig_xi
   [all marginalized, ln c200 fixed]. sigma(p) = 0.35 sigma(xi_core).
4. Optical depth (conditional on all halos in the mass range being collapsed). b_max from the crossing of each
   criterion on the b grid (in units of xi_0), tau = int dchi int dlnM dn/dlnM pi [b_max xi_0 (1 + z_L)]^2,
   Tinker et al. (2008) mass function, as the CDM post-processing.
   Convergence: Delta chi^2 (fixed intrinsic) of both statistics agree to TOL between the two schedules, b <= B_OK.

  python post_collapse.py BBH_30 0   |   python post_collapse.py SMBHB_1e5 1
"""
import os
import sys
import numpy as np
from scipy.stats import chi2, norm
from colossus.cosmology import cosmology
from colossus.lss import mass_function
from astropy.cosmology import Planck18 as COSMO

NAME, XI = sys.argv[1], float(sys.argv[2])
sys.argv = sys.argv[:1]                                         # fiona_cdm_rate_post loops over argv[1:]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '6_cdm_halos'))
import fiona_cdm_rate_post as CP                                # g_theta, gram_project, ip, crossing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_utils as MU                                        # time search wide enough for the primary image
from infer_with_fiona import paths

cosmology.setCosmology('planck18')
RAW = os.environ.get('COLLAPSE_RAW', str(paths.OUTPUTS_DIR / 'sidm_collapse'))
D = str(paths.DATA_DIR / 'sidm_collapse')
SCHED = os.environ.get('SCHEDS', 'steep_core,cis_x2').split(',')
TOL, B_OK = 0.02, 20.0
LRT_DET = {'3sig': chi2.isf(2 * norm.sf(3), 4), '5sig': chi2.isf(2 * norm.sf(5), 4)}
LRT_DIS = {'3sig': 9.0, '5sig': 25.0}
M_SRC = {'BBH_30': None, 'SMBHB_1e4': 1e4, 'SMBHB_1e5': 1e5, 'SMBHB_1e6': 1e6, 'SMBHB_1e7': 1e7}

def load_raw(sched):
    """The run's file, or the merge of its per-z_L parts (..._z<i>.npz, one job per lens redshift)."""
    base = f'{RAW}/fiona_collapse_{NAME}_xi{XI:g}_{sched}'
    if os.path.exists(base + '.npz'):
        return dict(np.load(base + '.npz', allow_pickle=True))
    import glob
    parts = sorted(glob.glob(base + '_z*.npz'))
    if not parts:
        raise FileNotFoundError(base)
    out = dict(np.load(parts[0], allow_pickle=True))
    for p in parts[1:]:
        q = dict(np.load(p, allow_pickle=True))
        rows = q['done']
        for k, v in q.items():
            if isinstance(v, np.ndarray) and v.shape[:2] == rows.shape and k != 'done' and k in out:
                out[k][rows] = v[rows]
        out['done'] = out['done'] | rows
    return out


A = load_raw(SCHED[0])
B = load_raw(SCHED[1]) if len(SCHED) > 1 else A
f, W, zs = A['f'], A['wgt'], float(A['z_s'])
det = str(A['det'])
if det == 'LISA' and os.environ.get('PSD_RESCALE'):   # raw scans made with the pre-2026-12-04 lisa_psd (20/3 too large):
    W = W * float(os.environ['PSD_RESCALE'])          # PSD_RESCALE=5.333333333333333 = (20/3) x 4/5 gives the current
                                                      # lisa_psd (fixed and inclination-averaged), exactly
    for X in {id(A): A, id(B): B}.values():           # raw Delta chi^2 and Fisher matrices scale the same way
        for key in ('dchi2', 'dchi2_ref', 'dchi2_vs_ref', 'fish'):
            X[key] = X[key] * float(os.environ['PSD_RESCALE'])
if det == 'LIGO':                                               # 30+30 Msun (detector frame) at d_L = 500 Mpc
    G = CP.g_theta(f, 30.0 / (1 + zs), zs, df=0.0625)
else:
    G = CP.g_theta(f, M_SRC[NAME], zs)
nz, nm, nb = A['dchi2'].shape


def conv_of(key):
    return (A['done'][..., None] & B['done'][..., None]
            & (np.abs(A[key] - B[key]) <= TOL * np.maximum(np.abs(B[key]), 1e-12)))


def best_t(F1, F2, span):
    """Time shift t maximizing |<F2 h0 e^{-2 pi i f t}, F1 h0>| in [-span, span], so that F1 ~ const F2 e^{-2 pi i f t}."""
    return MU.best_time(F1 * np.conj(F2) * W, f, float(A['f_star']), span)[0]


conv_det = conv_of('dchi2') & (A['b_xi0'] <= B_OK)[None, None, :]
conv_dis = conv_of('dchi2_vs_ref') & (A['b_xi0'] <= B_OK)[None, None, :]
d_det = np.full((nz, nm, nb), np.nan)
d_dis = np.full((nz, nm, nb), np.nan)
sig = np.full((nz, nm, nb, 2, 4), np.nan)        # [all marg., ln c fixed] x (ln M200, ln c200, ln b, xi_core)
sig_xi_steps = np.full((nz, nm, nb, 3), np.nan)  # sigma(xi | ln c fixed, intrinsic fixed): sched A eps 0, 1; sched B
for iz in range(nz):
    for i in range(nm):
        if not A['done'][iz, i]:
            continue
        span = MU.t_span(float(A['f_star']), A['xi0_pc'][iz, i] / A['rF_pc'][iz, i])
        for k in range(nb):
            # FIONA F uses e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
            F0, dF = np.conj(A['F0'][iz, i, k]), np.conj(A['dF'][iz, i, k])
            T0 = np.exp(-2j * np.pi * f * best_t(F0, np.ones_like(F0), span))
            T = T0 * np.sum(np.conj(T0) * F0 * W) / np.sum(W)
            d_det[iz, i, k] = CP.gram_project(F0 - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)
            Fr = np.conj(A['F_ref'][iz, i, k])
            T0 = np.exp(-2j * np.pi * f * best_t(F0, Fr, span))
            Tr = Fr * T0 * np.sum(np.conj(Fr * T0) * F0 * W) / np.sum(np.abs(Fr) ** 2 * W)
            d_dis[iz, i, k] = CP.gram_project(F0 - Tr, [Tr, 1j * Tr, 2j * np.pi * f * Tr] + [Tr * g for g in G], W)
            der = list(dF) + [F0, 1j * F0, 2j * np.pi * f * F0] + [F0 * g for g in G]
            Fi = np.array([[CP.ip(a, b, W) for b in der] for a in der])
            for j, keep in enumerate((list(range(10)), [0, 2, 3] + list(range(4, 10)))):
                try:
                    C = np.linalg.inv(Fi[np.ix_(keep, keep)])
                    s = np.sqrt(np.abs(np.diag(C)))
                    sig[iz, i, k, j] = s[:4] if j == 0 else [s[0], np.nan, s[1], s[2]]
                except np.linalg.LinAlgError:
                    pass
            for q, Fm in enumerate((A['fish'][iz, i, k, 0], A['fish'][iz, i, k, 1], B['fish'][iz, i, k, 0])):
                keep = [0, 2, 3, 4, 5, 6]
                try:
                    sig_xi_steps[iz, i, k, q] = np.sqrt(abs(np.linalg.inv(Fm[np.ix_(keep, keep)])[2, 2]))
                except np.linalg.LinAlgError:
                    pass
v = sig_xi_steps
conv_sig = conv_det & np.all(np.isfinite(v), -1) & (np.ptp(v, -1) <= 0.05 * v[..., 0])

# optical depth
chiS = COSMO.comoving_distance(zs).value
xg = np.concatenate([[0.0], A['xfrac'], [1.0]])
lnM = np.log(A['M200'])
dndlnM = np.array([mass_function.massFunction(A['M200'] * COSMO.h, z, mdef='200c', model='tinker08',
                                              q_out='dndlnM') * COSMO.h ** 3 for z in A['z_L']])
crits = {f'det_{k}': (d_det, conv_det, v) for k, v in LRT_DET.items()}
crits.update({f'dis_{k}': (d_dis, conv_dis, v) for k, v in LRT_DIS.items()})
res = {}
for cname, (S, cv, thr) in crits.items():
    bm = np.zeros((nz, nm)); fl = np.zeros((nz, nm), int)
    for iz in range(nz):
        for i in range(nm):
            ok = cv[iz, i] & np.isfinite(S[iz, i])
            if ok.sum() < 2:
                fl[iz, i] = 9; continue
            bm[iz, i], fl[iz, i] = CP.crossing(A['b_xi0'][ok], S[iz, i][ok], thr, True)
    integ = np.where(fl == 9, 0.0, dndlnM * np.pi * (bm * A['xi0_pc'] * 1e-6 * (1 + A['z_L'][:, None])) ** 2)
    integ = np.nan_to_num(integ)
    per_z = np.trapezoid(integ, lnM, axis=1)
    tau = np.trapezoid(np.concatenate([[0.0], per_z, [0.0]]), xg * chiS)
    dtau = np.trapezoid(np.vstack([np.zeros(nm), integ, np.zeros(nm)]), xg * chiS, axis=0)
    res[cname] = dict(b_max=bm, flag=fl, tau=tau, dtau_dlnM=dtau, thr=thr)

os.makedirs(D, exist_ok=True)
out = f'{D}/post_collapse_{NAME}_xi{XI:g}.npz'
np.savez(out, d_det=d_det, d_dis=d_dis, sig=sig, sig_xi_steps=sig_xi_steps, conv_det=conv_det, conv_dis=conv_dis,
         conv_sig=conv_sig, M200=A['M200'], z_L=A['z_L'], b_xi0=A['b_xi0'], c200=A['c200'], kappa=A['kappa'],
         rs_pc=A['rs_pc'], rF_pc=A['rF_pc'], RE_pc=A['RE_pc'], xi0_pc=A['xi0_pc'], f_central=A['f_central'],
         dchi2_fixed=A['dchi2'], dchi2_ref_fixed=A['dchi2_ref'], dchi2_vs_ref_fixed=A['dchi2_vs_ref'],
         **{f'{c}__{k}': v for c, r in res.items() for k, v in r.items()})

print(f'===== {NAME} xi_core {XI:g} (z_s {zs:.3f}); detection LRT (k=4): '
      + ', '.join(f'{k} {v:.1f}' for k, v in LRT_DET.items()) + '; discrimination: 9, 25')
kz = int(np.argmin(np.abs(A['xfrac'] - 0.5))); kb = int(np.argmin(np.abs(A['b_xi0'] - 1.0)))
print(f'z_L = {A["z_L"][kz]:.3f}, b = xi_0:  M200  R_E/r_F  conv  d_det  d_ref(fixed)  d_dis | sig(xi) [marg, c fixed]'
      f'  sig(ln M200)')
for i in range(nm):
    if not A['done'][kz, i]:
        continue
    print(f'  {A["M200"][i]:8.2e} {A["RE_pc"][kz, i] / A["rF_pc"][kz, i]:7.3g} '
          f'{"y" if conv_det[kz, i, kb] else "n"}{"y" if conv_dis[kz, i, kb] else "n"}{"y" if conv_sig[kz, i, kb] else "n"} '
          f'{d_det[kz, i, kb]:10.3g} {A["dchi2_ref"][kz, i, kb]:10.3g} {d_dis[kz, i, kb]:10.3g} | '
          f'{sig[kz, i, kb, 0, 3]:8.3g} {sig[kz, i, kb, 1, 3]:8.3g}  {sig[kz, i, kb, 0, 0]:8.3g}')
for cname, r in res.items():
    print(f'tau[{cname}] = {r["tau"]:.3g} (if all halos collapsed); unconverged (z, M) cells: {(r["flag"] == 9).sum()}')
print('wrote', out)
