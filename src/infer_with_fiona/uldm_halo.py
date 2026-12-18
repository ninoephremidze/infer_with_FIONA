"""Ultralight-axion (fuzzy dark matter) halo: a Schive soliton embedded in a cored NFW envelope, following Laroche,
Gilman et al. 2022 (MNRAS 517, 1867; arXiv:2206.11269) as implemented in pyHalo's ULDMFieldHalo (lenstronomy
profiles ['CNFW', 'ULDM']).

  rho(r)      = rho_CNFW(r; rt) + q rho_sol(r),
  rho_CNFW    = rho_s r_s^3 / [(r + rt)(r + r_s)^2]                    (cored NFW, core rt),
  rho_sol     = rho_c / [1 + 0.091 (r / r_c)^2]^8                       (Schive et al. 2014),
  r_c         = 1.6 kpc m22^-1 a^(1/2) (zeta(z)/zeta(0))^(-1/6) (M200 / 1e9 Msun)^(-1/3)      (pyHalo _core_radius),
  rho_c       = 1.9 m23^-2 (r_c / kpc)^-4 Msun/pc^3   (physical; Schive's 1.9 a^-1 m23^-2 (x_c/kpc)^-4 with comoving
                x_c = r_c / a is a comoving density, a^3 times the physical one, as pyHalo _central_density),

with a = 1/(1+z), m22 = m_a/1e-22 eV, m23 = m_a/1e-23 eV, zeta(z) = (18 pi^2 + 82 (Om(z)-1) - 39 (Om(z)-1)^2)/Om(z),
and (rho_s, r_s) the NFW of mass M200 with the Diemer & Joyce (2019) concentration (as pyHalo). rt and q follow from
  central density:     rho_CNFW(0) + q rho_c = rho_c,   i.e.  rho_s r_s / rt = (1 - q) rho_c,
  mass conservation:   M_CNFW(<r200; rt) + q M_sol(<r200) = M200.
(The core-halo exponent is 1/3, Schive et al. 2014; Laroche et al. sample it in [0.2, 0.5].)

Lensing, in units of the total Einstein radius xi_E (alpha(1) = 1):
  soliton:   ULASoliton(psi0 = a_sol, r_s = r_sol / xi_E),  r_sol = r_c / sqrt(0.091)  (its projected profile),
  envelope:  alpha_env(x) = (kappa_n xs_n / pi) m(u) / u,  psi_env(x) = (kappa_n xs_n^2 / pi) int_0^u m(u')/u' du',
             u = x / xs_n,  xs_n = r_s / xi_E,  kappa_n = rho_s r_s / Sigma_cr,  m(u) = M_2D,CNFW(<u r_s)/(rho_s r_s^3),
  a_sol = 1 - alpha_env(1).
The inference family 'ULACNFW[kappa_n,xs_n,ct]' (ct = rt / r_s) keeps the envelope of the injected halo fixed and
samples the soliton's r_s, with alpha(1) = 1 throughout (as the soliton+NFW Fisher check,
claude_scratch_tools/soliton_nfw/fisher_soliton.py).
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, fsolve
from scipy.special import beta as _beta

from .sidm_collapse import _outer_shell, nfw_halo, concentration_dj19, ligo_redshifts  # noqa: F401

SQ091 = np.sqrt(0.091)
B_SIGMA = _beta(0.5, 7.5)            # int dz (1 + z^2)^-8 = B(1/2, 15/2)


# ---------------------------------------------------------------------------------------------------------------
# Soliton (physical units: pc, Msun)
# ---------------------------------------------------------------------------------------------------------------

def _zeta(z):
    from astropy.cosmology import Planck18 as COSMO
    Om = float(COSMO.Om(z))
    return (18 * np.pi ** 2 + 82 * (Om - 1) - 39 * (Om - 1) ** 2) / Om


def soliton_params(m_a, M200, z):
    """(r_c [pc], rho_c [Msun/pc^3]) from pyHalo's ULDMFieldHalo._core_radius / _central_density."""
    a = 1.0 / (1.0 + z)
    m22, m23 = m_a / 1e-22, m_a / 1e-23
    rc_kpc = 1.6 / m22 * a ** 0.5 * (_zeta(z) / _zeta(0.0)) ** (-1 / 6) * (M200 / 1e9) ** (-1 / 3)
    rho_c = 1.9 / m23 ** 2 * rc_kpc ** -4         # physical (fixed 2026-12-04: was the comoving 1.9 a^-1 m23^-2 (r_c/a)^-4)
    return rc_kpc * 1e3, rho_c


def soliton_m3d(r, rc, rho_c):
    """Soliton mass within r: 4 pi rho_c rs^3 int_0^(r/rs) u^2 (1+u^2)^-8 du = 2 pi rho_c rs^3 B_v(3/2, 13/2),
    v = (r/rs)^2 / (1 + (r/rs)^2) (exact; adaptive quadrature misses the core when r >> rs)."""
    from scipy.special import betainc
    rs = rc / SQ091
    x2 = (r / rs) ** 2
    return 2 * np.pi * rho_c * rs ** 3 * _beta(1.5, 6.5) * betainc(1.5, 6.5, x2 / (1 + x2))


def soliton_m2d(R, rc, rho_c):
    """Projected mass within R: pi rs^2 Sigma_0 [1 - (1 + R^2/rs^2)^-6.5] / 6.5, Sigma_0 = rho_c rs B(1/2, 15/2)."""
    rs = rc / SQ091
    S0 = rho_c * rs * B_SIGMA
    return np.pi * rs ** 2 * S0 * (1 - (1 + (np.asarray(R, float) / rs) ** 2) ** -6.5) / 6.5


# ---------------------------------------------------------------------------------------------------------------
# Cored NFW (units r_s, rho_s; ct = rt / r_s)
# ---------------------------------------------------------------------------------------------------------------

def cnfw_m3d_hat(x, ct):
    """M_CNFW(<x r_s) / (rho_s r_s^3) = 4 pi int_0^x u^2 / [(u + ct)(u + 1)^2] du."""
    return 4 * np.pi * quad(lambda u: u * u / ((u + ct) * (u + 1) ** 2), 0, x, epsrel=1e-13, limit=200)[0]


def cnfw_m2d_hat(u, ct):
    """M_2D,CNFW(<u r_s) / (rho_s r_s^3) at one radius (direct quadrature)."""
    rho = lambda r: 1.0 / ((r + ct) * (r + 1) ** 2)
    return cnfw_m3d_hat(u, ct) + _outer_shell(float(u), rho, (ct, 1.0))


_LN_U_MIN, _N_PER_EFOLD = np.log(1e-12), 48


@lru_cache(maxsize=64)
def cnfw_table(ct):
    """ln u grid, m(u) = M_2D(<u r_s)/(rho_s r_s^3) and P(u) = int_0^u m/u' du' for the cored NFW (untruncated)."""
    ln_u_max = np.log(1e5)
    lu = np.linspace(_LN_U_MIN, ln_u_max, int((ln_u_max - _LN_U_MIN) * _N_PER_EFOLD) + 1)
    rho = lambda r: 1.0 / ((r + ct) * (r + 1) ** 2)
    m3, prev, r_prev = np.empty_like(lu), 0.0, 0.0
    for k, l in enumerate(lu):
        R = np.exp(l)
        prev += 4 * np.pi * quad(lambda r: r * r * rho(r), r_prev, R, epsrel=1e-13, limit=200)[0]
        m3[k], r_prev = prev, R
    m2 = np.array([m3[k] + _outer_shell(np.exp(l), rho, (ct, 1.0)) for k, l in enumerate(lu)])
    # below u_min: rho ~ const = 1/ct, m ~ 2 pi u^2 * (column ~ ln) -- negligible (< 1e-20), P(u_min) = 0
    P = CubicSpline(lu, m2).antiderivative()(lu)
    return lu, m2, P


class CNFWPotential:
    """m(u), dm/dlnu and P(u) of the cored NFW (r_s units), with log tails beyond the grid."""

    def __init__(self, ct):
        self.ct = float(ct)
        lu, m2, P = cnfw_table(self.ct)
        self._lu = lu
        self._lnm = CubicSpline(lu, np.log(np.maximum(m2, 1e-300)))
        self._P = CubicSpline(lu, P)
        self._m_end, self._P_end = m2[-1], P[-1]
        self._slope_end = float(self._lnm(lu[-1], 1)) * m2[-1]          # dm/dlnu at the end (~ 4 pi, log growth)

    def m(self, u):
        lu = np.log(np.maximum(np.asarray(u, float), 1e-300))
        out = np.zeros_like(lu)
        mid = (lu >= self._lu[0]) & (lu <= self._lu[-1])
        out[mid] = np.exp(self._lnm(lu[mid]))
        hi = lu > self._lu[-1]
        out[hi] = self._m_end + self._slope_end * (lu[hi] - self._lu[-1])
        return out

    def dm_dlnu(self, u):
        lu = np.log(np.maximum(np.asarray(u, float), 1e-300))
        out = np.zeros_like(lu)
        mid = (lu >= self._lu[0]) & (lu <= self._lu[-1])
        out[mid] = np.exp(self._lnm(lu[mid])) * self._lnm(lu[mid], 1)
        out[lu > self._lu[-1]] = self._slope_end
        return out

    def P(self, u):
        lu = np.log(np.maximum(np.asarray(u, float), 1e-300))
        out = np.zeros_like(lu)
        mid = (lu >= self._lu[0]) & (lu <= self._lu[-1])
        out[mid] = self._P(lu[mid])
        hi = lu > self._lu[-1]
        d = lu[hi] - self._lu[-1]
        out[hi] = self._P_end + self._m_end * d + 0.5 * self._slope_end * d * d
        return out


# ---------------------------------------------------------------------------------------------------------------
# The halo
# ---------------------------------------------------------------------------------------------------------------

def uldm_halo(m_a, M200, z_L, z_S):
    """Soliton + cored NFW halo (Laroche et al. 2022 / pyHalo) and its lensing quantities (pc, Msun)."""
    c = concentration_dj19(M200, z_L)
    h = nfw_halo(M200, c, z_L, z_S)
    rs, rhos, Scr = h['rs_pc'], h['rhos'], h['Sigma_cr']
    r200 = c * rs
    rc, rho_c = soliton_params(m_a, M200, z_L)
    Msol_200 = soliton_m3d(r200, rc, rho_c)
    q_of = lambda ct: 1.0 - rhos / (ct * rho_c)             # central-density condition (ct in units of r_s)
    # mass conservation as q M_sol(<r200) = M_NFW(<r200) - M_CNFW(<r200; ct), the mass the core removes, written
    # without cancellation: 4 pi rho_s r_s^3 ct int_0^c u / [(u + ct)(1 + u)^2] du (M_NFW(<r200) = M200 exactly)
    def deficit(ct):
        g = lambda u: u / ((u + ct) * (1 + u) ** 2)
        edges = [0.0] + [e for e in (10 * ct, 1e3 * ct, 1e-2, 1.0) if e < c] + [c]   # integrand turns on at u ~ ct
        return 4 * np.pi * rhos * rs ** 3 * ct * sum(quad(g, a0, b0, epsrel=1e-13, limit=200)[0]
                                                      for a0, b0 in zip(edges[:-1], edges[1:]) if b0 > a0)
    F = lambda lct: q_of(np.exp(lct)) * Msol_200 / deficit(np.exp(lct)) - 1.0
    # Two roots: q ~ 0 just above ct = rho_s / rho_c (unphysical), and the one in which the soliton replaces the
    # envelope's inner mass (q ~ 1). pyHalo bounds q to [0.5, 1.5]; we take the root with q >= 0.5.
    lo, hi = np.log(2.0 * rhos / rho_c), np.log(1e3)
    if F(lo) <= 0:
        raise ValueError(f'no (rt, q >= 0.5) solution for m_a={m_a:.3g}, M200={M200:.3g}')
    ct = float(np.exp(brentq(F, lo, hi, xtol=1e-14)))
    q = q_of(ct)
    # Einstein radius of the total lens: mean convergence 1
    def m2d_tot(R):
        return q * soliton_m2d(R, rc, rho_c) + rhos * rs ** 3 * cnfw_m2d_hat(R / rs, ct)
    g = lambda lR: np.log(m2d_tot(np.exp(lR)) / (np.pi * np.exp(2 * lR) * Scr))
    lo, hi = np.log(1e-6 * rc), np.log(10 * r200)
    if g(lo) < 0:
        raise ValueError('subcritical: the halo has no Einstein radius')
    xiE = float(np.exp(brentq(g, lo, hi, xtol=1e-13)))
    M_E = m2d_tot(xiE)
    M_sol_E = q * soliton_m2d(xiE, rc, rho_c)
    return dict(m_a=m_a, M200=M200, c200=c, z_L=z_L, z_S=z_S, rs_pc=rs, rhos=rhos, Sigma_cr=Scr, r200_pc=r200,
                rc_pc=rc, rho_c=rho_c, ct=ct, rt_pc=ct * rs, q=q, xiE_pc=xiE, M_Lz=(1 + z_L) * M_E,
                f_sol_E=M_sol_E / M_E, r_s_sol=rc / SQ091 / xiE, kappa_n=rhos * rs / Scr, xs_n=rs / xiE,
                res_density=(rhos / ct + q * rho_c) / rho_c - 1.0,
                res_mass=q * Msol_200 / deficit(ct) - 1.0,
                M_sol_total=q * 4 * np.pi * rho_c * (rc / SQ091) ** 3 * _beta(1.5, 6.5) / 2)


def halo_for_soliton(M_Lz, r_s, z_L, z_S):
    """The halo (m_a, M200) whose total lens has Einstein-radius mass M_Lz and soliton scale r_sol / xi_E = r_s."""
    def res(v):
        try:
            h = uldm_halo(np.exp(v[0]), np.exp(v[1]), z_L, z_S)
        except ValueError:
            return [10.0, 10.0]
        return [np.log(h['M_Lz'] / M_Lz), np.log(h['r_s_sol'] / r_s)]
    # starting point: grid search (the soliton-only estimate of the paper's Eq. ma_soliton is ~1e-17 eV)
    best, start = np.inf, None
    for lma in np.log(np.geomspace(1e-19, 1e-15, 9)):
        for lM in np.log(np.geomspace(1e6, 1e11, 11)):
            r = res([lma, lM])
            s = r[0] ** 2 + r[1] ** 2
            if s < best:
                best, start = s, [lma, lM]
    sol, info, ier, msg = fsolve(res, start, full_output=True, xtol=1e-12)
    h = uldm_halo(np.exp(sol[0]), np.exp(sol[1]), z_L, z_S)
    if abs(np.log(h['M_Lz'] / M_Lz)) > 1e-6 or abs(np.log(h['r_s_sol'] / r_s)) > 1e-6:
        raise ValueError(f'halo_for_soliton did not converge: {msg}')
    return h


# ---------------------------------------------------------------------------------------------------------------
# Inference lens family 'ULACNFW[kappa_n,xs_n,ct]'
# ---------------------------------------------------------------------------------------------------------------

def model_name(h):
    return f'ULACNFW[{h["kappa_n"]:.10g},{h["xs_n"]:.10g},{h["ct"]:.10g}]'


def parse_model(name):
    if not (isinstance(name, str) and name.startswith('ULACNFW[') and name.endswith(']')):
        return None
    return tuple(float(v) for v in name[len('ULACNFW['):-1].split(','))


@lru_cache(maxsize=16)
def envelope(kappa_n, xs_n, ct):
    """alpha_env, dalpha_env, psi_env (x in units of xi_E) and a_env = alpha_env(1)."""
    pot = CNFWPotential(ct)
    A = kappa_n * xs_n / np.pi

    def alpha(x):
        u = np.maximum(np.asarray(x, float), 1e-300) / xs_n
        return A * pot.m(u) / u

    def dalpha(x):
        u = np.maximum(np.asarray(x, float), 1e-300) / xs_n
        return (kappa_n / np.pi) * (pot.dm_dlnu(u) - pot.m(u)) / (u * u)

    def psi(x):
        return kappa_n * xs_n ** 2 / np.pi * pot.P(np.asarray(x, float) / xs_n)
    return alpha, dalpha, psi, float(alpha(np.array([1.0]))[0])


def family_alpha(kappa_n, xs_n, ct, r_s):
    """alpha(x), alpha'(x) of the inference lens (soliton r_s with alpha_sol(1) = 1 - a_env, plus the envelope)."""
    from .table import _ula_alpha, _ula_dalpha
    a_e, da_e, _, a_env = envelope(kappa_n, xs_n, ct)
    a_sol = 1.0 - a_env
    return (lambda x: a_sol * _ula_alpha(x, r_s) + a_e(x)), (lambda x: a_sol * _ula_dalpha(x, r_s) + da_e(x))


def y_crit(kappa_n, xs_n, ct, r_s):
    """Radial caustic of the family lens at r_s (alpha' = 1 at r_crit, y = |r_crit - alpha(r_crit)|); -99 if none."""
    alpha, dalpha = family_alpha(kappa_n, xs_n, ct, r_s)
    rr = np.geomspace(1e-4 * r_s, 50.0, 20000)
    g = 1.0 - dalpha(rr)
    k = np.nonzero(g[:-1] * g[1:] < 0)[0]
    if len(k) == 0:
        return -99.0
    rc = brentq(lambda r: 1.0 - float(dalpha(np.array([r]))[0]), rr[k[0]], rr[k[0] + 1], xtol=1e-14)
    return abs(rc - float(alpha(np.array([rc]))[0]))


@lru_cache(maxsize=16)
def _y_crit_tab(kappa_n, xs_n, ct):
    g = np.geomspace(1e-3, 2.0, 1500)
    yc = np.array([y_crit(kappa_n, xs_n, ct, s) for s in g])
    return np.log(g), yc


def y_crit_fast(kappa_n, xs_n, ct, r_s):
    lg, yc = _y_crit_tab(kappa_n, xs_n, ct)
    return np.interp(np.log(np.asarray(r_s, float)), lg, yc)


def prior_masked(kappa_n, xs_n, ct, r_s, y, half_width=0.15):
    """The ULA mask (|y - y_crit(r_s)| < 0.15, as table.ula_prior_masked) with the family's caustic."""
    return np.abs(np.asarray(y, float) - y_crit_fast(kappa_n, xs_n, ct, r_s)) < half_width
