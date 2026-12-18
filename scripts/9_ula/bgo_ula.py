"""Beyond-geometric-optics (bGO, Tambalo+23) amplification for the ULA scan halos, as an independent method for the
cells where FIONA's two quadrature schedules disagree (subcritical halos with soliton cores r_c >> r_F) and the rows
skipped at w' > W_MAX (ula_detect.py).

F_bGO = sum_I |mu_I|^1/2 (1 + i Delta_I / w) exp(i w phi_I - i pi n_I) with the Delta_I formula of
infer_with_fiona/fisher/generic_go.image_properties (imported formula, unchanged), but derivatives of the ANALYTIC
deflection alpha_r with a 5-point stencil of step h = H_FRAC * min(r_sol, |x|) (generic_go uses h = 1e-3 on psi, which
is roundoff-dominated for psi'''/psi'''' when r_sol ~ 100). Images: sign changes of x - alpha(x) - y on a fine grid,
Brent refinement; images with |mu| < 1e-2 dropped (as generic_go).

For each (M200, b) of the scan grid (status < 2, all rows incl. W-skipped): F_bGO on the scan frequencies, the
refit Delta chi^2 vs no lens (ULA and CDM reference), and, where FIONA ran, the mismatch Delta chi^2 between F_bGO
and FIONA (both schedules).

  python scripts/9_ula/bgo_ula.py LIGO BBH_30 1e-19        -> $ULA_DIR/bgo/bgo_<NAME>_<ma>.npz
Reads the FIONA scans $ULA_DIR/raw/ula_<NAME>_ma<ma>_{steep_core,cis_x2}_z2.npz (ula_detect.py, same env: M_GRID_HI).
"""
import os
import sys
import numpy as np
from scipy.optimize import brentq

DET, NAME, MA = sys.argv[1], sys.argv[2], sys.argv[3]
H_FRAC = float(os.environ.get('H_FRAC', 0.02))
SPAN_NARROW = float(os.environ.get('SPAN_NARROW', 4.0))   # time-search half-width in 1/f_* after removing the bulk delay (0: full)
import ula_common as UC
from infer_with_fiona import sidm_collapse as SC, uldm_halo as UH
HERE = UC.ULA_DIR
MU = UC.match_utils()
CP = UC.cdm_post()
GR = UC.grid(DET, NAME)                                  # zidx = 2, as the FIONA scan
f, WGT, F_STAR, z_s, zl, M200, B_XI0 = (GR[k] for k in ('f', 'WGT', 'F_STAR', 'z_s', 'z_L', 'M200', 'B_XI0'))
MSUN_S, ULAPhys, ula_params = UC.MSUN_S, UC.ULAPhys, UC.ula_params

W = WGT
G = CP.g_theta(f, 30.0 / (1 + z_s), z_s, df=0.0625) if DET == 'LIGO' else CP.g_theta(f, 1e6, z_s)


def derivs(alpha, x, scale):
    """(alpha, alpha', alpha'', alpha''') at x from a 5-point stencil on the analytic alpha (signed x)."""
    h = H_FRAC * max(min(scale, abs(x)), 1e-3 * scale)
    a = lambda t: np.sign(t) * alpha(abs(t))
    fm2, fm1, f0, fp1, fp2 = (float(a(x + k * h)) for k in (-2, -1, 0, 1, 2))
    d1 = (-fp2 + 8 * fp1 - 8 * fm1 + fm2) / (12 * h)
    d2 = (-fp2 + 16 * fp1 - 30 * f0 + 16 * fm1 - fm2) / (12 * h ** 2)
    d3 = (fp2 - 2 * fp1 + 2 * fm1 - fm2) / (2 * h ** 3)
    return f0, d1, d2, d3


def F_bgo(L, y, w, scale):
    al = lambda t: L.alpha_r(np.maximum(np.abs(t), 1e-300)) * np.sign(t)
    xm = 5 * max(1.0, y) / max(1 - L.psi0, 0.05) + 5 * scale
    xg = np.concatenate([-np.geomspace(xm, 1e-6, 4000), np.geomspace(1e-6, xm, 4000)])
    fg = xg - al(xg) - y
    F = np.zeros(len(w), complex)
    nimg = 0
    for i in np.where(np.sign(fg[:-1]) * np.sign(fg[1:]) < 0)[0]:
        x = brentq(lambda t: t - al(t) - y, xg[i], xg[i + 1], xtol=1e-14, rtol=1e-14)
        a0, d1, d2, d3 = derivs(L.alpha_r, x, scale)
        f1, f2 = 1 - a0 / x, 1 - d1
        mu = 1 / (f1 * f2)
        if abs(mu) < 1e-2:
            continue
        n = 0.0 if (f1 > 0 and f2 > 0) else (1.0 if (f1 < 0 and f2 < 0) else 0.5)
        a, b = f2 / 2, f1 / 2
        dl = (1 / 16) * (d3 / (2 * a ** 2) + 5 * d2 ** 2 / (12 * a ** 3) + d2 / (a ** 2 * x) + (a - b) / (a * b * x ** 2))
        phi = 0.5 * (x - y) ** 2 - float(L.psi_r(abs(x)))
        F += np.sqrt(abs(mu)) * (1 + 1j * dl / w) * np.exp(1j * w * phi - 1j * np.pi * n)
        nimg += 1
    return F, nimg


def tbest(X, span):
    good = W > 1e-3 * W.max()
    tau = -np.polyfit(2 * np.pi * f[good], np.unwrap(np.angle(X[good])), 1, w=np.sqrt(W[good]))[0]
    sp = min(span, SPAN_NARROW / F_STAR) if SPAN_NARROW > 0 else span   # narrow search after the bulk delay
    t, v = MU.best_time(X * np.exp(2j * np.pi * f * tau), f, F_STAR, sp)
    return tau + t, v


def dfix(F1, F2, span):
    _, v = tbest(F1 * np.conj(F2) * W, span)
    n1, n2 = np.sum(np.abs(F1) ** 2 * W), np.sum(np.abs(F2) ** 2 * W)
    return n2 * (1 - min(v / np.sqrt(n1 * n2), 1.0) ** 2)


def drefit(F, span):
    # F uses FIONA's e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
    F = np.conj(F)
    t = tbest(F * W, span)[0]
    T0 = np.exp(-2j * np.pi * f * t)
    T = T0 * np.sum(np.conj(T0) * F * W) / np.sum(W)
    return CP.gram_project(F - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)


M_MIN_B = float(os.environ.get('M_MIN', 0.0))           # only rows with M200 >= M_MIN (with OUT_TAG, e.g. _mext)
OUT_TAG = os.environ.get('OUT_TAG', '')


def raw(sched):
    """Raw FIONA rows on the current M200 grid (padded if the base file is on the shorter 1e10 grid), with the
    rows of the OUT_TAG run filled in."""
    R = dict(np.load(f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2.npz'))
    n0 = len(R['done'])
    if n0 < len(M200):
        R['done'] = np.concatenate([R['done'], np.zeros(len(M200) - n0, bool)])
        R['F0'] = np.concatenate([R['F0'], np.full((len(M200) - n0,) + R['F0'].shape[1:], np.nan, complex)])
        R['dchi2'] = np.concatenate([R['dchi2'], np.full((len(M200) - n0,) + R['dchi2'].shape[1:], np.nan)])
    if OUT_TAG and os.path.exists(f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2{OUT_TAG}.npz'):
        Q = dict(np.load(f'{HERE}/raw/ula_{NAME}_ma{MA}_{sched}_z2{OUT_TAG}.npz'))
        R['done'][Q['done']] = True; R['F0'][Q['done']] = Q['F0'][Q['done']]; R['dchi2'][Q['done']] = Q['dchi2'][Q['done']]
    return R


RA, RB = raw('steep_core'), raw('cis_x2')
nm, nb = len(M200), len(B_XI0)
out = dict(M200=M200, b_xi0=B_XI0, status=np.full(nm, 2), rc_xi0=np.full(nm, np.nan), kappa0=np.full(nm, np.nan),
           RE_pc=np.full(nm, np.nan), rF_pc=np.full(nm, np.nan), xi0_pc=np.full(nm, np.nan), wmax=np.full(nm, np.nan),
           nimg=np.zeros((nm, nb), int), d_bgo=np.full((nm, nb), np.nan), dfix_bgo=np.full((nm, nb), np.nan),
           mis_A=np.full((nm, nb), np.nan), mis_B=np.full((nm, nb), np.nan), F_bgo=np.full((nm, nb, len(f)), np.nan, complex),
           fiona_ran=RA['done'].copy())
for i, M in enumerate(M200):
    if M < M_MIN_B:
        continue
    c = SC.concentration_dj19(M, zl)
    h = SC.nfw_halo(M, c, zl, z_s)
    rF = h['rs_pc'] / np.sqrt(8 * np.pi * MSUN_S * h['M_Lz'] * F_STAR)
    try:
        U = ula_params(float(MA), M, zl, z_s)
    except ValueError:
        continue
    RE = U['xiE_pc']; xi0 = max(RE, rF)
    WP = (xi0 / rF) ** 2 * f / F_STAR
    rs_sol = U['rc_pc'] / UH.SQ091
    k0 = U['q'] * U['rho_c'] * rs_sol * UH.B_SIGMA / U['Sigma_cr']
    L = ULAPhys(k0, rs_sol / xi0, U['kappa_n'], h['rs_pc'] / xi0, U['ct'])
    out['status'][i] = 0 if RE > 0 else 1
    out['rc_xi0'][i], out['kappa0'][i], out['RE_pc'][i], out['rF_pc'][i], out['xi0_pc'][i], out['wmax'][i] = \
        U['rc_pc'] / xi0, k0, RE, rF, xi0, WP.max()
    span = MU.t_span(F_STAR, xi0 / rF)
    for k, y in enumerate(B_XI0):
        Fb, ni = F_bgo(L, y, WP, rs_sol / xi0)
        out['F_bgo'][i, k], out['nimg'][i, k] = Fb, ni
        if ni == 0:
            continue
        out['d_bgo'][i, k] = drefit(Fb, span)
        out['dfix_bgo'][i, k] = dfix(np.ones_like(Fb), Fb, span)
        if RA['done'][i]:
            out['mis_A'][i, k] = dfix(RA['F0'][i, k], Fb, span)
            out['mis_B'][i, k] = dfix(RB['F0'][i, k], Fb, span)
    kb = 5
    print(f'M200 {M:.2e} k0 {k0:.3g} rc/xi0 {U["rc_pc"] / xi0:.3g} RE/rF {RE / rF:.3g} wmax {WP.max():.3g} '
          f'nimg(b=xi0) {out["nimg"][i, kb]} | d_bgo {out["d_bgo"][i, kb]:.3g} fixed {out["dfix_bgo"][i, kb]:.3g} '
          f'| FIONA fixed A {RA["dchi2"][i, kb]:.3g} B {RB["dchi2"][i, kb]:.3g} | mismatch bGO-A {out["mis_A"][i, kb]:.3g} '
          f'bGO-B {out["mis_B"][i, kb]:.3g}', flush=True)
os.makedirs(f'{HERE}/bgo', exist_ok=True)
tag = ('' if H_FRAC == 0.02 else f'_h{H_FRAC:g}') + OUT_TAG
np.savez(f'{HERE}/bgo/bgo_{NAME}_{MA}{tag}.npz', **out)
print('wrote', f'{HERE}/bgo/bgo_{NAME}_{MA}{tag}.npz')
