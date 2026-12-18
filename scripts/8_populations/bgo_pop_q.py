"""Mass-ratio check of the population grids (Paper II, Sec. sidm_collapse: a mass ratio of 0.3 changes tau by less
than 6%). A copy of bgo_pop.py (the collapsed-SIDM detectability of one grid source and lens-redshift slice, FIONA for
w'max < W_BGO = 100, bGO otherwise) with unequal component masses m2/m1 = Q: the waveform amplitude, the 1-month band and
the intrinsic-parameter derivatives (g_theta_q: ln Mc, eta, chi at eta = Q/(1+Q)^2) use the two masses. Everything
else is as bgo_pop.py (LENS=collapsed). Ported from claude_scratch_tools/sidm_population/checks/bgo_pop_q.py
(2026-12-05), with repo-relative paths.

  Q=0.3 python scripts/8_populations/bgo_pop_q.py LISA 1e6 3 0 4     (det, M_tot,z [Msol], z_S, xi_core, z index)
  Q=1   python scripts/8_populations/bgo_pop_q.py LISA 1e6 3 0 4
  Q=0.3 python scripts/8_populations/bgo_pop_q.py LIGO 60 0.5 0 4
  Q=1   python scripts/8_populations/bgo_pop_q.py LIGO 60 0.5 0 4
    -> $POP_Q_OUT/q<Q>_<DET>_M<M_tot,z>_z<z_S>_xi<XI>_z<ZIDX>.npz (default outputs/populations/bgo_pop_q; the paper's
       four files are shipped in data/paper/sidm/). One compute node each (as slurm/bgo_pop.sh), 15-30 min.
The Q = 1 rerun reproduces the grid slice of bgo_pop.py (median ratio of d_det 1.000), which
paper/paper2/numbers_sidm_population.py checks.
"""
import finufft  # noqa: F401 -- must precede any fiona import
import os, sys, time
import numpy as np
from scipy.optimize import brentq

DET, MTZ, ZS, XI, ZIDX = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
H_FRAC, SPAN_NARROW = 0.02, 4.0
W_BGO = float(os.environ.get('W_BGO', 100.0))   # bGO for w'max >= W_BGO, FIONA below (as post_ext.py)
NW = int(os.environ.get('SLURM_CPUS_ON_NODE', 8))
M_HI = 3.2e10
HERE = os.path.dirname(os.path.abspath(__file__))
Q = float(os.environ.get('Q', 1.0))   # check A5: mass ratio m2/m1
sys.path.insert(0, os.path.join(HERE, '..', '6_cdm_halos')); sys.path.insert(0, os.path.join(HERE, '..', '7_sidm_collapse'))
sys.argv = sys.argv[:1]
import fiona_cdm_rate_post as CP
import match_utils as MU
from infer_with_fiona import sidm_collapse as SC, paths, quadrature
quadrature.get_schedule(os.environ.get('SCHED', 'steep_core')).apply()
from infer_with_fiona.fiona import utils as _fu
_fu._FIONA_GL2D_DIR = str(paths.GL_RULES_DIR)
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched
from infer_with_fiona.fiona.lenses import SIDMCollapsed
from infer_with_fiona.fisher import imrphenomd_pycbc_amplitude, ligo_o4_psd, lisa_psd, f_1month, luminosity_distance
from astropy.cosmology import Planck18 as COSMO, z_at_value

XFRAC = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
B_XI0 = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0, 50.0])
M200 = {'LIGO': np.geomspace(1e2, 10 ** 10.5, 35), 'LISA': np.geomspace(1e3, 1e11, 33)}[DET]
MSUN_S = 4.925490947e-6
m1s = MTZ / (1 + Q) / (1 + ZS); m2s = Q * m1s; m_src = MTZ / 2 / (1 + ZS)   # check A5: unequal masses

if DET == 'LIGO':   # O4 PSD, 20 Hz to the IMRPhenomD cutoff (as scan_detect.py, band widened for light sources)
    f_hi = min(0.2 / (MTZ * MSUN_S), 2048.0)
    f = np.arange(20.0, f_hi, 0.25)
    h0 = imrphenomd_pycbc_amplitude(f, m1s, m2s, ZS, 1000.0, 20.0, f_hi, delta_f=0.25)
    S = ligo_o4_psd(f)
else:               # last month before merger to the IMRPhenomD cutoff (scan_detect.py with LISA_BAND=imr)
    eta = Q / (1 + Q) ** 2
    f_lo = max(f_1month(m1s + m2s, eta, ZS), 1e-4)
    f_hi = min(0.2 / (MTZ * MSUN_S), 1.0)
    f = np.geomspace(f_lo, f_hi, 768)
    h0 = imrphenomd_pycbc_amplitude(f, m1s, m2s, ZS, luminosity_distance(ZS), f_lo, f_hi, delta_f=1e-7)
    S = lisa_psd(f)

def g_theta_q(f, df=5e-8):
    """CP.g_theta at eta = Q/(1+Q)^2 (check A5): d ln h / d (ln Mc, eta, chi), detector-frame masses."""
    Mt0 = MTZ; eta0 = Q / (1 + Q) ** 2; Mc0 = eta0 ** 0.6 * Mt0; f_lo = f[0] * 0.98
    def masses(Mc, eta):
        Mt = Mc / eta ** 0.6; d = np.sqrt(max(1 - 4 * eta, 0.0)); return Mt * (1 + d) / 2, Mt * (1 - d) / 2
    def ratio(pa, pb, step):
        fa, ha = CP.hfd(*pa, f_lo, df); fb, hb = CP.hfd(*pb, f_lo, df)
        n = min(len(ha), len(hb)); ok = (np.abs(ha[:n]) > 0) & (np.abs(hb[:n]) > 0)
        g = np.zeros(n, complex); g[ok] = np.log(ha[:n][ok] / hb[:n][ok]) / step
        return np.interp(f, fa[:n], g.real) + 1j * np.interp(f, fa[:n], g.imag)
    e = 1e-7; gMc = ratio((*masses(Mc0 * np.exp(e), eta0), 0.0), (*masses(Mc0 * np.exp(-e), eta0), 0.0), 2 * e)
    e = 1e-6; gEta = ratio((*masses(Mc0, eta0 + e / 2), 0.0), (*masses(Mc0, eta0 - e / 2), 0.0), e)
    e = 1e-6; gChi = ratio((*masses(Mc0, eta0), e), (*masses(Mc0, eta0), -e), 2 * e)
    return np.array([gMc, gEta, gChi])


keep = h0 > 0
f, h0, S = f[keep], h0[keep], S[keep]
dens = h0 ** 2 / S
W = 4 * np.gradient(f) * dens
SNR_NAT = float(np.sqrt(W.sum()))                       # native SNR (LIGO: face-on, overhead, 1 Gpc; LISA: sky-averaged PSD at d_L(z_S))
W /= W.sum()                                            # rho = 1
cum = np.cumsum(W)
F_STAR = float(np.interp(0.9, cum, f))
G = g_theta_q(f, df=0.0625) if DET == 'LIGO' else g_theta_q(f)
CHI_S = COSMO.comoving_distance(ZS)
zl = float(z_at_value(COSMO.comoving_distance, XFRAC[ZIDX] * CHI_S))


def derivs(alpha, x):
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
            continue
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


def F_of(imgs, w):
    F = np.zeros(len(w), complex)
    if not imgs:
        return F
    ph0 = min(im[4] for im in imgs)
    for x, mu, n, dl, phi in imgs:
        F += np.sqrt(abs(mu)) * (1 + 1j * dl / w) * np.exp(1j * w * (phi - ph0) - 1j * np.pi * n)
    return F


def tbest(X, span):
    good = W > 1e-3 * W.max()
    tau = -np.polyfit(2 * np.pi * f[good], np.unwrap(np.angle(X[good])), 1, w=np.sqrt(W[good]))[0]
    sp = min(span, SPAN_NARROW / F_STAR)
    t, v = MU.best_time(X * np.exp(2j * np.pi * f * tau), f, F_STAR, sp)
    return tau + t, v


def d_det_of(F0, span):
    # F uses FIONA's e^{+iwT}, the pycbc derivatives g_theta the LAL e^{-iwT}: conj(F) (amplification.py)
    F0 = np.conj(F0)
    t = tbest(F0 * W, span)[0]
    T0 = np.exp(-2j * np.pi * f * t)
    T = T0 * np.sum(np.conj(T0) * F0 * W) / np.sum(W)
    return CP.gram_project(F0 - T, [T, 1j * T, 2j * np.pi * f * T] + [T * g for g in G], W)


nm, nb = len(M200), len(B_XI0)
out = dict(det=DET, mtz=MTZ, z_s=ZS, xi_core=XI, zidx=ZIDX, z_L=zl, xfrac=XFRAC[ZIDX], M200=M200, b_xi0=B_XI0,
           f_star=F_STAR, snr_native=SNR_NAT, c200=np.full(nm, np.nan), kappa=np.full(nm, np.nan), rs_pc=np.full(nm, np.nan),
           rF_pc=np.full(nm, np.nan), RE_pc=np.full(nm, np.nan), xi0_pc=np.full(nm, np.nan), wmax=np.full(nm, np.nan),
           done=np.zeros(nm, bool), mode=np.zeros(nm, int), nimg=np.zeros((nm, nb), int), d_det=np.full((nm, nb), np.nan))
POP_Q_OUT = os.environ.get('POP_Q_OUT', str(paths.OUTPUTS_DIR / 'populations' / 'bgo_pop_q'))
os.makedirs(POP_Q_OUT, exist_ok=True)
path = f'{POP_Q_OUT}/q{Q:g}_{DET}_M{MTZ:g}_z{ZS:g}_xi{XI:g}_z{ZIDX}.npz'
t_all = time.time()
for i, M in enumerate(M200):
    t0 = time.time()
    c = SC.concentration_dj19(M, zl)
    h = SC.nfw_halo(M, c, zl, ZS)
    rF = h['rs_pc'] / np.sqrt(8 * np.pi * MSUN_S * h['M_Lz'] * F_STAR)
    pot = SC.CollapsedPotential(c, XI)
    uE = SC.einstein_radius(pot, h['kappa'])
    RE = uE * h['rs_pc'] if np.isfinite(uE) else 0.0
    xi0 = max(RE, rF)
    WP = (xi0 / rF) ** 2 * f / F_STAR
    out['c200'][i], out['kappa'][i], out['rs_pc'][i], out['rF_pc'][i], out['RE_pc'][i], out['xi0_pc'][i], out['wmax'][i] = \
        c, h['kappa'], h['rs_pc'], rF, RE, xi0, WP.max()
    if M > M_HI:
        continue
    L = SIDMCollapsed(kappa=h['kappa'], c=c, xi_core=XI, xs=h['rs_pc'] / xi0, pot=pot)
    span = MU.t_span(F_STAR, xi0 / rF)
    if WP.max() < W_BGO or RE <= 0:                      # wave optics: FIONA
        solver = FresnelNUFHTLensBatched([L], gl_dir=str(paths.GL_RULES_DIR), n_workers=NW, print_timing=False)
        Fall = solver(WP, B_XI0) * np.exp(1j * WP[:, None, None] * L.psi_r(B_XI0)[None, None, :])
        for k in range(len(B_XI0)):
            out['d_det'][i, k] = d_det_of(Fall[:, 0, k], span)
        out['mode'][i] = 1
    else:
        for k, y in enumerate(B_XI0):
            im = images(L, y)
            out['nimg'][i, k] = len(im)
            if im:
                out['d_det'][i, k] = d_det_of(F_of(im, WP), span)
        out['mode'][i] = 2
    out['done'][i] = True
    print(f'z_L {zl:.3f} M200 {M:.2e} {"FB"[out["mode"][i] - 1]} R_E/r_F {RE / rF:.3g} w\'max {WP.max():.3g} | d_det/rho^2 (b=1,3,10): '
          + ' '.join(f'{out["d_det"][i, q]:.3g}' for q in (5, 8, 11)) + f'  [{time.time() - t0:.0f} s]', flush=True)
    np.savez(path, **out)
np.savez(path, **out)
print(f'done in {time.time() - t_all:.0f} s', flush=True)
