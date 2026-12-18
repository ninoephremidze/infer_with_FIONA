"""Beyond-geometric-optics (bGO, Tambalo+23) amplification for core-collapsed SIDM halos (G26 profile), to extend the
FIONA detectability scan (fiona_collapse.py)
to the halos FIONA skips (w'max > W_MAX = 400, i.e. R_E >~ 10 r_F) and, for LIGO, to M200 = 1e10 Msun (the CDM
range). Same source setup (scan_detect.py with LISA_BAND=imr NATIVE_SNR=1), lens (SIDMCollapsed in xi_0 units),
b grid and lens redshifts as fiona_collapse.py.

F_bGO = sum_I |mu_I|^1/2 (1 + i Delta_I / w) exp(i w phi_I - i pi n_I), Delta_I as in generic_go.image_properties,
derivatives of the deflection by a 5-point stencil on alpha_r with step H_FRAC |x|. Images with |mu| < MU_MIN dropped;
two variants are saved (MU_MIN = 1e-2 as generic_go, and 1e-8, keeping the faint inner image of the cusp).
Bulk time delay removed before the time search (as for the ULA scan), so the window always contains the primary.

Per (z_L, M200, b): Delta chi^2 of collapsed vs no lens after the linearized refit of amplitude, phase, time and
intrinsic parameters (post_collapse.py's d_det), collapsed vs the uncollapsed reference (d_dis), and, where the
FIONA raw files have the cell, the mismatch Delta chi^2 between F_bGO and FIONA (validation).

  python scripts/7_sidm_collapse/bgo_collapse.py LISA SMBHB_1e5 0 2     (det, name, xi_core, z index)
      -> outputs/sidm_collapse/bgo/bgo_<NAME>_xi<XI>_z<Z>.npz   ($COLLAPSE_BGO overrides the directory)

The validation columns (mis_A, mis_B) need the raw FIONA scans in outputs/sidm_collapse/ ($COLLAPSE_RAW). Without them
those columns stay NaN and everything else is unchanged.

LISA noise: the paper's bgo LISA files (2026-12-05) were made with the lisa_psd of 2026-12-04 to 2026-12-17, which had
the 20/3 fix but not the 4/5 inclination average, so post_ext.py rescales their Delta chi^2 by LISA_RHO2_SCALE=0.8.
The current lisa_psd includes the 4/5 factor: a fresh run needs no rescale (leave LISA_RHO2_SCALE unset in post_ext.py).
"""
import os, sys, time
import numpy as np
from scipy.optimize import brentq

DET, NAME, XI, ZIDX = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
H_FRAC = float(os.environ.get('H_FRAC', 0.02))
W_MIN = float(os.environ.get('W_MIN', 30.0))          # bGO only where w'max >= W_MIN
SPAN_NARROW = float(os.environ.get('SPAN_NARROW', 4.0))   # time-search half-width in 1/f_* after the bulk delay (0: full)
M_HI = float(os.environ.get('M_HI', 3.2e10))          # skip halos above the tau mass cut
HERE = os.path.dirname(os.path.abspath(__file__))
from infer_with_fiona import paths
RAW = os.environ.get('COLLAPSE_RAW', str(paths.OUTPUTS_DIR / 'sidm_collapse'))
OUT_DIR = os.environ.get('COLLAPSE_BGO', str(paths.OUTPUTS_DIR / 'sidm_collapse' / 'bgo'))
os.environ.setdefault('LISA_BAND', 'imr'); os.environ.setdefault('NATIVE_SNR', '1')
sys.path.insert(0, os.path.join(HERE, '..', '6_cdm_halos')); sys.path.insert(0, HERE)
sys.argv = [sys.argv[0], DET, NAME]
import scan_detect as SD
sys.argv = sys.argv[:1]
import fiona_cdm_rate_post as CP
import match_utils as MU
from infer_with_fiona import sidm_collapse as SC
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from astropy.cosmology import Planck18 as COSMO, z_at_value

f, W, F_STAR, z_s = SD.f, SD.WGT, SD.F_STAR, SD.z_s
B_XI0 = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
XFRAC = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
M200 = {'LIGO': np.geomspace(1e2, 10 ** 10.5, 35), 'LISA': np.geomspace(1e3, 1e11, 33)}[DET]   # LIGO to the CDM range (tau cut 3e10)
CHI_S = COSMO.comoving_distance(z_s)
zl = float(z_at_value(COSMO.comoving_distance, XFRAC[ZIDX] * CHI_S))
MSUN_S = 4.925490947e-6
M_SRC = {'SMBHB_1e4': 1e4, 'SMBHB_1e5': 1e5, 'SMBHB_1e6': 1e6, 'SMBHB_1e7': 1e7}
G = CP.g_theta(f, 30.0 / (1 + z_s), z_s, df=0.0625) if DET == 'LIGO' else CP.g_theta(f, M_SRC[NAME], z_s)
MU_MINS = (1e-2, 1e-8)


def derivs(alpha, x):
    """(alpha, alpha', alpha'', alpha''') at signed x from a 5-point stencil on alpha (odd extension)."""
    h = H_FRAC * abs(x)
    a = lambda t: np.sign(t) * float(alpha(np.array([abs(t)]))[0])
    fm2, fm1, f0, fp1, fp2 = (a(x + k * h) for k in (-2, -1, 0, 1, 2))
    d1 = (-fp2 + 8 * fp1 - 8 * fm1 + fm2) / (12 * h)
    d2 = (-fp2 + 16 * fp1 - 30 * f0 + 16 * fm1 - fm2) / (12 * h ** 2)
    d3 = (fp2 - 2 * fp1 + 2 * fm1 - fm2) / (2 * h ** 3)
    return f0, d1, d2, d3


def images(L, y):
    al = lambda t: L.alpha_r(np.abs(t)) * np.sign(t)
    a1 = float(L.alpha_r(np.array([1.0]))[0])
    xm = 2 * y + 4 * max(a1, 1.0) + 2
    xg = np.concatenate([-np.geomspace(xm, 1e-12, 6000), np.geomspace(1e-12, xm, 6000)])
    fg = xg - al(xg) - y
    out = []
    for i in np.where(np.sign(fg[:-1]) * np.sign(fg[1:]) < 0)[0]:
        if xg[i] < 0 < xg[i + 1]:
            continue                                         # sign flip across x = 0 (alpha odd, divergent): not an image
        x = brentq(lambda t: t - float(al(np.array([t]))[0]) - y, xg[i], xg[i + 1], xtol=1e-15, rtol=1e-14)
        a0, d1, d2, d3 = derivs(L.alpha_r, x)
        f1, f2 = 1 - a0 / x, 1 - d1
        mu = 1 / (f1 * f2)
        n = 0.0 if (f1 > 0 and f2 > 0) else (1.0 if (f1 < 0 and f2 < 0) else 0.5)
        a, b = f2 / 2, f1 / 2
        dl = (1 / 16) * (d3 / (2 * a ** 2) + 5 * d2 ** 2 / (12 * a ** 3) + d2 / (a ** 2 * x) + (a - b) / (a * b * x ** 2))
        phi = 0.5 * (x - y) ** 2 - float(L.psi_r(np.array([abs(x)]))[0])
        out.append((x, mu, n, dl, phi))
    return out


def F_of(imgs, w, mu_min):
    F = np.zeros(len(w), complex)
    keep = [im for im in imgs if abs(im[1]) >= mu_min]
    if not keep:
        return F, 0
    ph0 = min(im[4] for im in keep)                          # phases relative to the first-arriving kept image
    for x, mu, n, dl, phi in keep:
        F += np.sqrt(abs(mu)) * (1 + 1j * dl / w) * np.exp(1j * w * (phi - ph0) - 1j * np.pi * n)
    return F, len(keep)


def tbest(X, span):
    good = W > 1e-3 * W.max()
    tau = -np.polyfit(2 * np.pi * f[good], np.unwrap(np.angle(X[good])), 1, w=np.sqrt(W[good]))[0]
    # after removing the bulk delay the best time is within a few 1/f_* (checked against the full window on the
    # validation cells), so the search uses SPAN_NARROW / f_* instead of the w'-scaled window (cost ~ w')
    sp = min(span, SPAN_NARROW / F_STAR) if SPAN_NARROW > 0 else span
    t, v = MU.best_time(X * np.exp(2j * np.pi * f * tau), f, F_STAR, sp)
    return tau + t, v


def dfix(F1, F2, span):
    _, v = tbest(F1 * np.conj(F2) * W, span)
    n1, n2 = np.sum(np.abs(F1) ** 2 * W), np.sum(np.abs(F2) ** 2 * W)
    return n2 * (1 - min(v / np.sqrt(n1 * n2), 1.0) ** 2)


def d_det_of(F0, span):
    # F uses FIONA's e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
    F0 = np.conj(F0)
    t = tbest(F0 * W, span)[0]
    T0 = np.exp(-2j * np.pi * f * t)
    T = T0 * np.sum(np.conj(T0) * F0 * W) / np.sum(W)
    return CP.gram_project(F0 - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)


def d_dis_of(F0, Fr, span):
    # F uses FIONA's e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
    F0, Fr = np.conj(F0), np.conj(Fr)
    t = tbest(F0 * np.conj(Fr) * W, span)[0]
    T0 = np.exp(-2j * np.pi * f * t)
    Tr = Fr * T0 * np.sum(np.conj(Fr * T0) * F0 * W) / np.sum(np.abs(Fr) ** 2 * W)
    return CP.gram_project(F0 - Tr, [Tr, 1j * Tr, 2j * np.pi * f * Tr] + [Tr * g for g in G], W)


def raw_cell(sched):
    p = f'{RAW}/fiona_collapse_{NAME}_xi{XI:g}_{sched}_z{ZIDX}.npz'
    if not os.path.exists(p):
        return None
    R = np.load(p, allow_pickle=True)
    return dict(M200=R['M200'], done=R['done'][ZIDX], F0=R['F0'][ZIDX])


RA, RB = raw_cell('steep_core'), raw_cell('cis_x2')
nm, nb, nv = len(M200), len(B_XI0), len(MU_MINS)
out = dict(det=DET, name=NAME, xi_core=XI, zidx=ZIDX, z_L=zl, z_s=z_s, M200=M200, b_xi0=B_XI0, mu_mins=np.array(MU_MINS),
           c200=np.full(nm, np.nan), kappa=np.full(nm, np.nan), rs_pc=np.full(nm, np.nan), rF_pc=np.full(nm, np.nan),
           RE_pc=np.full(nm, np.nan), xi0_pc=np.full(nm, np.nan), wmax=np.full(nm, np.nan), done=np.zeros(nm, bool),
           nimg=np.zeros((nm, nb, nv), int), mu_min_img=np.full((nm, nb), np.nan),
           d_det=np.full((nm, nb, nv), np.nan), d_dis=np.full((nm, nb, nv), np.nan), dfix=np.full((nm, nb, nv), np.nan),
           mis_A=np.full((nm, nb, nv), np.nan), mis_B=np.full((nm, nb, nv), np.nan), fiona_d_fixed_A=np.full((nm, nb), np.nan))
t_all = time.time()
os.makedirs(OUT_DIR, exist_ok=True)
for i, M in enumerate(M200):
    t0 = time.time()
    c = SC.concentration_dj19(M, zl)
    h = SC.nfw_halo(M, c, zl, z_s)
    rF = h['rs_pc'] / np.sqrt(8 * np.pi * MSUN_S * h['M_Lz'] * F_STAR)
    pot = SC.CollapsedPotential(c, XI)
    uE = SC.einstein_radius(pot, h['kappa'])
    RE = uE * h['rs_pc'] if np.isfinite(uE) else 0.0
    xi0 = max(RE, rF)
    WP = (xi0 / rF) ** 2 * f / F_STAR
    out['c200'][i], out['kappa'][i], out['rs_pc'][i], out['rF_pc'][i], out['RE_pc'][i], out['xi0_pc'][i], out['wmax'][i] = \
        c, h['kappa'], h['rs_pc'], rF, RE, xi0, WP.max()
    if WP.max() < W_MIN or RE <= 0 or M > M_HI:
        continue
    L = SIDMCollapsed(kappa=h['kappa'], c=c, xi_core=XI, xs=h['rs_pc'] / xi0, pot=pot)
    Lr = SIDMCollapsed(kappa=h['kappa'], c=c, xi_core=None, xs=h['rs_pc'] / xi0)
    span = MU.t_span(F_STAR, xi0 / rF)
    jA = None
    if RA is not None:
        jj = np.where(np.isclose(RA['M200'], M, rtol=1e-6))[0]
        jA = int(jj[0]) if len(jj) and RA['done'][jj[0]] and RB is not None and RB['done'][jj[0]] else None
    for k, y in enumerate(B_XI0):
        im = images(L, y)
        out['mu_min_img'][i, k] = min(abs(q[1]) for q in im) if im else np.nan
        Fr, nr = F_of(images(Lr, y), WP, 0.0)
        for v, mm in enumerate(MU_MINS):
            F0, ni = F_of(im, WP, mm)
            out['nimg'][i, k, v] = ni
            if ni == 0:
                continue
            out['d_det'][i, k, v] = d_det_of(F0, span)
            out['dfix'][i, k, v] = dfix(np.ones_like(F0), F0, span)
            if nr:
                out['d_dis'][i, k, v] = d_dis_of(F0, Fr, span)
            if jA is not None:
                out['mis_A'][i, k, v] = dfix(RA['F0'][jA, k], F0, span)
                out['mis_B'][i, k, v] = dfix(RB['F0'][jA, k], F0, span)
    out['done'][i] = True
    kb = 5
    print(f'z_L {zl:.3f} M200 {M:.2e} R_E/r_F {RE / rF:.3g} w\'max {WP.max():.3g} nimg(b=1) {out["nimg"][i, kb]} | '
          f'd_det(b=1,3,10) mu>1e-2: ' + ' '.join(f'{out["d_det"][i, q, 0]:.3g}' for q in (5, 8, 11))
          + ' | all: ' + ' '.join(f'{out["d_det"][i, q, 1]:.3g}' for q in (5, 8, 11))
          + (f' | mismatch vs FIONA A/B (b=1, all imgs): {out["mis_A"][i, kb, 1]:.3g}/{out["mis_B"][i, kb, 1]:.3g}' if jA is not None else '')
          + f'  [{time.time() - t0:.0f} s]', flush=True)
    np.savez(f'{OUT_DIR}/bgo_{NAME}_xi{XI:g}_z{ZIDX}{os.environ.get("OUT_TAG", "")}.npz', **out)
np.savez(f'{OUT_DIR}/bgo_{NAME}_xi{XI:g}_z{ZIDX}{os.environ.get("OUT_TAG", "")}.npz', **out)
print(f'done in {time.time() - t_all:.0f} s', flush=True)
