"""Core-collapsed self-interacting dark-matter halos as gravitational lenses.

Profile of Gilman et al. 2026 (G26, arXiv:2609.35974, Eqs. 4 and 12-18) for a collapsed field halo:

    rho_SIDM    = rho_central + A_m rho_tnfw,
    rho_tnfw    = rho_s / [x (1 + x)^2] * tau^2 / (tau^2 + x^2),       x = r / r_s,  tau = r_t / r_s,
    rho_central = rho_0 / [(r/s)^p (1 + r^2/s^2)^((6-p)/2)],
    d ln rho_tnfw / d ln r = gamma_s = -1.9 at r = s,                                   (Eq. 14)
    M_central(s)    + A_m M_tnfw(s)    = B_m M_tnfw(s),                                  (Eq. 15)
    M_central(r200) + A_m M_tnfw(r200) = M_tnfw(r200),                                   (Eq. 16)
    p = 2.6 + 0.35 xi_core,   B_m = 1.6 + 0.9 xi_core,   xi_core in [0, 1].              (Eq. 18)

For field halos G26 use r_t = r_200, i.e. tau = c (f_t = 1). rho_s and r_s are those of the NFW halo of mass M200
and concentration c (as pyHalo's TNFW), so the mass enclosed in r_200 is M_tnfw(r200) <= M200; the collapse
conserves it (Eq. 16).

Everything below is in units of (r_s, rho_s). The dimensionless projected mass is
m2d(u) = M_2D(<u r_s) / (4 pi rho_s r_s^3), the convention of the NFW lens (for NFW, m2d = ln(u/2) + F(u)), so
with kappa = 4 rho_s r_s / Sigma_cr the deflection and potential in r_s units are

    alpha(u) = kappa m2d(u) / u,       psi(u) = kappa Psi(u),   Psi(u) = int_0^u m2d(u')/u' du'   (Psi(0) = 0).
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import beta as _beta, betainc, gamma as _gamma

GAMMA_S = -1.9          # G26 Eq. 14


def p_of_xi(xi_core):
    return 2.6 + 0.35 * float(xi_core)


def Bm_of_xi(xi_core):
    return 1.6 + 0.9 * float(xi_core)


# ---------------------------------------------------------------------------------------------------------------
# Truncated NFW (unit rho_s, r_s)
# ---------------------------------------------------------------------------------------------------------------

def rho_tnfw(x, tau):
    x = np.asarray(x, float)
    return tau ** 2 / (x * (1 + x) ** 2 * (tau ** 2 + x ** 2))


def slope_tnfw(x, tau):
    return -1.0 - 2.0 * x / (1.0 + x) - 2.0 * x ** 2 / (tau ** 2 + x ** 2)


def m3d_tnfw(x, tau):
    """M_tnfw(<x) / (rho_s r_s^3)."""
    return 4 * np.pi * quad(lambda r: r * r * rho_tnfw(r, tau), 0.0, x, epsabs=0, epsrel=1e-13, limit=200)[0]


def s_of_tau(tau):
    """Transition radius s/r_s where the TNFW log-slope equals gamma_s (Eq. 14)."""
    return brentq(lambda x: slope_tnfw(x, tau) - GAMMA_S, 1e-6, 1e3, xtol=1e-15, rtol=1e-15)


# ---------------------------------------------------------------------------------------------------------------
# Central component (unit rho_0, s)
# ---------------------------------------------------------------------------------------------------------------

def rho_central_hat(t, p):
    t = np.asarray(t, float)
    return t ** (-p) * (1 + t * t) ** (-(6 - p) / 2)


def m3d_central_hat(T, p):
    """4 pi int_0^T t^2 rho_central_hat dt (analytic: an incomplete beta function)."""
    a = (3 - p) / 2
    v = T * T / (1 + T * T)
    return 2 * np.pi * _beta(a, 1.5) * betainc(a, 1.5, v)


def m3d_central_total(p):
    return 2 * np.pi * _beta((3 - p) / 2, 1.5)


def _K_central(p):
    """Small-t projected mass of the central term: M_2D_hat(t) -> K t^(3-p)."""
    return 2 * np.pi ** 1.5 * _gamma((p - 1) / 2) / _gamma(p / 2) / (3 - p)


# ---------------------------------------------------------------------------------------------------------------
# Projection: M_2D(<R) = M_3D(<R) + 4 pi int_R^inf r^2 rho(r) [1 - sqrt(1 - R^2/r^2)] dr,
# with r = R cosh v (1 - tanh v = 2 / (1 + e^{2v})), which is smooth and free of cancellation at R -> 0.
# ---------------------------------------------------------------------------------------------------------------

def _outer_shell(R, rho, breaks):
    def integrand(v):
        if v > 30.0:                                   # cosh ~ sinh ~ e^v/2, 1 - tanh ~ 2 e^{-2v}
            return 0.25 * np.exp(v) * rho(0.5 * R * np.exp(v))
        ch = np.cosh(v)
        return ch * ch * np.sinh(v) * rho(R * ch) * 2.0 / (1.0 + np.exp(2.0 * v))
    pts = sorted({float(np.arccosh(b / R)) for b in breaks if b > R * 1.000001})
    v_end = float(np.arccosh(max(1e8 * max(breaks), 2 * R) / R))    # rho ~ r^-5 or steeper beyond: negligible
    edges = [0.0] + [q for q in pts if q < v_end] + [v_end]
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        tot += quad(integrand, a, b, epsabs=0, epsrel=1e-12, limit=400)[0]
    return 4 * np.pi * R ** 3 * tot


_LN_U_MIN, _N_PER_EFOLD = np.log(1e-12), 64


@lru_cache(maxsize=64)
def _tnfw_table(tau):
    """ln u grid, m2d_tnfw(u) and Psi_tnfw(u) = int_0^u m2d/u' du' (unit rho_s, r_s), plus total mass."""
    ln_u_max = np.log(1e4 * max(tau, 1.0))
    lu = np.linspace(_LN_U_MIN, ln_u_max, int((ln_u_max - _LN_U_MIN) * _N_PER_EFOLD) + 1)
    rho = lambda r: rho_tnfw(r, tau)
    m3 = np.empty_like(lu)
    prev, r_prev = 0.0, 0.0
    for k, l in enumerate(lu):                      # cumulative 3D mass, piecewise
        R = np.exp(l)
        prev += 4 * np.pi * quad(lambda r: r * r * rho(r), r_prev, R, epsabs=0, epsrel=1e-13, limit=200)[0]
        m3[k], r_prev = prev, R
    m2 = np.array([m3[k] + _outer_shell(np.exp(l), rho, (1.0, tau)) for k, l in enumerate(lu)]) / (4 * np.pi)
    m_tot = (m3[-1] + 4 * np.pi * quad(lambda r: r * r * rho(r), np.exp(lu[-1]), np.inf, epsabs=0,
                                       epsrel=1e-12)[0]) / (4 * np.pi)
    # Psi: below u_min, m2d ~ u^2 ln(1/u) contributes < 1e-23, so Psi(u_min) = 0
    sp = CubicSpline(lu, m2)
    Psi = sp.antiderivative()(lu)
    return lu, m2, Psi, m_tot


@lru_cache(maxsize=64)
def _central_table(p):
    """ln t grid (t = r/s), M_2D_hat(t) and Q(t) = int_0^t M_2D_hat/t' dt' (unit rho_0, s), plus total mass.
    Below t0 = 1e-4 the exact power-law asymptote is used (relative corrections O(t^2) < 1e-8)."""
    t0, t1 = 1e-4, 1e5
    lt = np.linspace(np.log(t0), np.log(t1), int(np.log(t1 / t0) * _N_PER_EFOLD) + 1)
    rho = lambda r: rho_central_hat(r, p)
    m2 = np.array([m3d_central_hat(np.exp(l), p) + _outer_shell(np.exp(l), rho, (1.0,)) for l in lt])
    K = _K_central(p)
    Q0 = K * t0 ** (3 - p) / (3 - p)
    Q = Q0 + CubicSpline(lt, m2).antiderivative()(lt)
    return lt, m2, Q, K, m3d_central_total(p)


# Central tables for arbitrary p (the sampler asks for any xi_core): exact tables on a p grid, interpolated in p.
# The interpolated quantities are G_M = ln M_2D_hat - ln K - (3-p) ln t and G_Q = ln Q - ln[K/(3-p)] - (3-p) ln t,
# which vanish as t -> 0 and are smooth in p (the power law t^(3-p) is taken out exactly). Checked against the
# exact tables at off-grid p (check_collapse_lens.py).
P_GRID = np.round(np.arange(2.56, 2.99 + 1e-9, 0.005), 6)
_PTAB = None


def _central_row(p):
    lt, m2, Q, K, _ = _central_table(float(p))
    return (np.log(m2) - np.log(K) - (3 - p) * lt, np.log(Q) - np.log(K / (3 - p)) - (3 - p) * lt)


def central_ptable(cache_path=None, n_workers=None):
    """(lt, G_M, G_Q) on P_GRID, built once (parallel, fork) and cached on disk."""
    global _PTAB
    if _PTAB is not None:
        return _PTAB
    if cache_path is None:
        from . import paths
        cache_path = str(paths.OUTPUTS_DIR / 'sidm_collapse' / f'central_ptable_n{_N_PER_EFOLD}.npz')
    import os
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        if np.array_equal(d['p'], P_GRID):
            _PTAB = (d['lt'], d['GM'], d['GQ'])
            return _PTAB
    import multiprocessing as mp
    nw = n_workers or int(os.environ.get('SLURM_CPUS_ON_NODE', os.cpu_count() or 1))
    with mp.get_context('fork').Pool(min(nw, len(P_GRID))) as pool:
        rows = pool.map(_central_row, P_GRID)
    lt = _central_table(float(P_GRID[0]))[0]
    GM, GQ = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, p=P_GRID, lt=lt, GM=GM, GQ=GQ)
    _PTAB = (lt, GM, GQ)
    return _PTAB


def _central_interp(p):
    """Same output as _central_table(p), from the p-interpolated table."""
    lt, GM, GQ = central_ptable()
    if not P_GRID[0] <= p <= P_GRID[-1]:
        raise ValueError(f'p = {p} outside the tabulated range [{P_GRID[0]}, {P_GRID[-1]}]')
    gm = CubicSpline(P_GRID, GM, axis=0)(p)
    gq = CubicSpline(P_GRID, GQ, axis=0)(p)
    K = _K_central(p)
    m2 = np.exp(gm + np.log(K) + (3 - p) * lt)
    Q = np.exp(gq + np.log(K / (3 - p)) + (3 - p) * lt)
    return lt, m2, Q, K, m3d_central_total(p)


# ---------------------------------------------------------------------------------------------------------------
# The collapsed profile
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=256)
def collapsed_profile(c, xi_core):
    """Solve Eqs. 14-16 for a field halo of concentration c (tau = c). Units r_s, rho_s.

    Returns dict(p, B_m, s, rho_0, A_m, tau, M_tnfw_r200, M_central_s, M_central_r200, f_central) where
    f_central = M_central(s) / M_tnfw(r200)."""
    c, xi_core = float(c), float(xi_core)
    tau = c
    p, Bm = p_of_xi(xi_core), Bm_of_xi(xi_core)
    s = s_of_tau(tau)
    Mt_s, Mt_c = m3d_tnfw(s, tau), m3d_tnfw(c, tau)
    Mc_s, Mc_c = s ** 3 * m3d_central_hat(1.0, p), s ** 3 * m3d_central_hat(c / s, p)
    rho_0, A_m = np.linalg.solve([[Mc_s, Mt_s], [Mc_c, Mt_c]], [Bm * Mt_s, Mt_c])
    return dict(p=p, B_m=Bm, s=s, rho_0=float(rho_0), A_m=float(A_m), tau=tau, M_tnfw_r200=Mt_c,
                M_central_s=float(rho_0 * Mc_s), M_central_r200=float(rho_0 * Mc_c),
                f_central=float(rho_0 * Mc_s / Mt_c))


class CollapsedPotential:
    """Dimensionless m2d(u) and Psi(u) (r_s units) of a collapsed (xi_core given) or uncollapsed TNFW
    (xi_core=None) halo of concentration c."""

    def __init__(self, c, xi_core=None, fast=False):
        """fast: central term from the p-interpolated table (any xi_core at no table-building cost)."""
        self.c, self.xi_core = float(c), xi_core
        self.tau = self.c
        lu, m2t, Psit, mtot_t = _tnfw_table(self.tau)
        if xi_core is None:
            self.prof = None
            self.A_m, self.amp_c, self.s, self.p = 1.0, 0.0, 1.0, 2.0
        else:
            self.prof = collapsed_profile(self.c, float(xi_core))
            self.A_m, self.s, self.p = self.prof['A_m'], self.prof['s'], self.prof['p']
            self.amp_c = self.prof['rho_0'] * self.s ** 3 / (4 * np.pi)   # central m2d = amp_c * M2D_hat(u/s)
        self._lu_t, self._lu_t_max = lu, lu[-1]
        self._Psi_t = CubicSpline(lu, Psit)
        self._lnm2_t = CubicSpline(lu, np.log(np.maximum(m2t, 1e-300)))
        self._Psit_end, self._mtot_t = Psit[-1], mtot_t
        if self.prof is not None:
            lt, m2c, Q, K, mtot_c = (_central_interp if fast else _central_table)(self.p)
            self._lt, self._K = lt, K
            self._Q = CubicSpline(lt, Q)
            self._lnm2_c = CubicSpline(lt, np.log(m2c))
            self._Q_end, self._mtot_c = Q[-1], mtot_c
        self.m_total = self.A_m * mtot_t + (self.amp_c * self._mtot_c if self.prof is not None else 0.0)

    # central term, as a function of t = u / s (unit rho_0, s); scaled by amp_c below
    def _Q_c(self, t):
        lt = np.log(t)
        out = np.empty_like(t)
        lo, hi = lt < self._lt[0], lt > self._lt[-1]
        mid = ~(lo | hi)
        p = self.p
        out[lo] = self._K * t[lo] ** (3 - p) / (3 - p)
        out[mid] = self._Q(lt[mid])
        out[hi] = self._Q_end + self._mtot_c * (lt[hi] - self._lt[-1])
        return out

    def _M2D_c(self, t):
        lt = np.log(t)
        out = np.empty_like(t)
        lo, hi = lt < self._lt[0], lt > self._lt[-1]
        mid = ~(lo | hi)
        out[lo] = self._K * t[lo] ** (3 - self.p)
        out[mid] = np.exp(self._lnm2_c(lt[mid]))
        out[hi] = self._mtot_c
        return out

    def Psi(self, u):
        """int_0^u m2d(u')/u' du' (so psi = kappa Psi in r_s units)."""
        u = np.maximum(np.asarray(u, float), 1e-300)
        lu = np.log(u)
        out = np.zeros_like(u)
        mid = (lu >= self._lu_t[0]) & (lu <= self._lu_t_max)
        hi = lu > self._lu_t_max
        out[mid] = self._Psi_t(lu[mid])
        out[hi] = self._Psit_end + self._mtot_t * (lu[hi] - self._lu_t_max)
        out *= self.A_m
        if self.prof is not None:
            out += self.amp_c * self._Q_c(u / self.s)
        return out

    def m2d(self, u):
        u = np.maximum(np.asarray(u, float), 1e-300)
        lu = np.log(u)
        out = np.zeros_like(u)
        mid = (lu >= self._lu_t[0]) & (lu <= self._lu_t_max)
        out[mid] = np.exp(self._lnm2_t(lu[mid]))
        out[lu > self._lu_t_max] = self._mtot_t
        out *= self.A_m
        if self.prof is not None:
            out += self.amp_c * self._M2D_c(u / self.s)
        return out

    def dm2d_dlnu(self, u):
        """d m2d / d ln u = u^2 Sigma(u) / (2 rho_s r_s) (from the splines; exact power laws off the grids)."""
        u = np.maximum(np.asarray(u, float), 1e-300)
        lu = np.log(u)
        out = np.zeros_like(u)
        mid = (lu >= self._lu_t[0]) & (lu <= self._lu_t_max)
        out[mid] = np.exp(self._lnm2_t(lu[mid])) * self._lnm2_t(lu[mid], 1)
        lo = lu < self._lu_t[0]                          # NFW: m2d ~ u^2 [ln(2/u) - 1/2]/2 -> slope ~ 2 m2d
        out[lo] = 2.0 * np.exp(self._lnm2_t(np.full(lo.sum(), self._lu_t[0]))) * np.exp(2 * (lu[lo] - self._lu_t[0]))
        out *= self.A_m
        if self.prof is not None:
            t = u / self.s
            lt = np.log(t)
            c = np.zeros_like(t)
            lo, hi = lt < self._lt[0], lt > self._lt[-1]
            mid = ~(lo | hi)
            c[lo] = (3 - self.p) * self._K * t[lo] ** (3 - self.p)
            c[mid] = np.exp(self._lnm2_c(lt[mid])) * self._lnm2_c(lt[mid], 1)
            out += self.amp_c * c
        return out


# ---------------------------------------------------------------------------------------------------------------
# Lens families for inference: a fixed G26 halo (kappa, c) in units of its own Einstein radius, xi_core free
# ---------------------------------------------------------------------------------------------------------------
#
# The inference pipeline samples (M_Lz, y, xi_core) with lengths in units of the lens's Einstein radius (alpha(1) = 1,
# as for the ULA soliton). The rest of the profile -- kappa = 4 rho_s r_s / Sigma_cr and c -- is that of the injected
# G26 halo and is carried in the lens-model name, 'SIDMcc[kappa,c]', so that the F table's cache key depends on it.

def model_name(kappa, c):
    return f'SIDMcc[{float(kappa):.10g},{float(c):.10g}]'


def parse_model(name):
    """(kappa, c) from 'SIDMcc[kappa,c]', or None for any other lens-model name."""
    if not (isinstance(name, str) and name.startswith('SIDMcc[') and name.endswith(']')):
        return None
    k, c = name[len('SIDMcc['):-1].split(',')
    return float(k), float(c)


@lru_cache(maxsize=256)
def einstein_potential(kappa, c, xi_core):
    """(CollapsedPotential (fast), u_E) for halo (kappa, c) and xi_core; u_E = R_E / r_s."""
    pot = CollapsedPotential(c, xi_core, fast=True)
    uE = einstein_radius(pot, kappa)
    if not np.isfinite(uE):
        raise ValueError(f'subcritical: no Einstein radius for kappa={kappa}, c={c}, xi_core={xi_core}')
    return pot, uE


def einstein_alpha(kappa, c, xi_core):
    """alpha(x), alpha'(x) of the Einstein-unit lens (x = r / R_E, alpha(1) = 1)."""
    pot, uE = einstein_potential(float(kappa), float(c), float(xi_core))
    xs = 1.0 / uE

    def alpha(x):
        u = np.asarray(x, float) / xs
        return kappa * xs * pot.m2d(u) / u

    def dalpha(x):
        u = np.asarray(x, float) / xs
        return kappa * (pot.dm2d_dlnu(u) - pot.m2d(u)) / (u * u)
    return alpha, dalpha


def ligo_redshifts():
    """(z_L, z_S) of the LIGO benchmark: the source at d_L = 500 Mpc and the lens at half its comoving distance,
    as in the CDM-halo scan (scripts/6_cdm_halos/scan_detect.py)."""
    import astropy.units as un
    from astropy.cosmology import Planck18 as COSMO, z_at_value
    zs = float(z_at_value(COSMO.luminosity_distance, 500 * un.Mpc))
    zl = float(z_at_value(COSMO.comoving_distance, COSMO.comoving_distance(zs) / 2))
    return zl, zs


def halo_for_einstein_mass(M_Lz, xi_core, z_L, z_S):
    """The G26 field halo (Diemer & Joyce c-M relation) whose collapsed profile has Einstein-radius mass M_Lz:
    dict(M200, c200, kappa, rs_pc, u_E, ...). M_Lz(R_E) = M_Lz(r_s) u_E^2 increases monotonically with M200."""
    def mlz(lnM):
        M = np.exp(lnM)
        c = concentration_dj19(M, z_L)
        h = nfw_halo(M, c, z_L, z_S)
        uE = einstein_radius(CollapsedPotential(c, xi_core, fast=True), h['kappa'])
        return h, c, uE, h['M_Lz'] * uE ** 2
    lnM = brentq(lambda x: np.log(mlz(x)[3] / M_Lz), np.log(1.0), np.log(1e12), xtol=1e-10)
    h, c, uE, m = mlz(lnM)
    return dict(h, u_E=uE, M_Lz_E=m)


# ---------------------------------------------------------------------------------------------------------------
# Physical halos
# ---------------------------------------------------------------------------------------------------------------

def nfw_halo(M200, c200, z_L, z_S):
    """NFW halo (M200 [Msun], c200 w.r.t. rho_crit(z_L), Planck18) -> r_s [pc], rho_s, kappa = 4 rho_s r_s / Sigma_cr,
    and M_Lz, the redshifted mass whose Einstein radius equals r_s (as scripts/6_cdm_halos/halo_born.halo)."""
    import astropy.units as un
    from astropy.constants import G, c as C
    from astropy.cosmology import Planck18 as COSMO
    rhoc = COSMO.critical_density(z_L).to(un.Msun / un.pc ** 3).value
    DL = COSMO.angular_diameter_distance(z_L).to(un.pc).value
    DS = COSMO.angular_diameter_distance(z_S).to(un.pc).value
    DLS = COSMO.angular_diameter_distance_z1z2(z_L, z_S).to(un.pc).value
    G_pc = (G / C ** 2).to(un.pc / un.Msun).value
    Scr = DS / (4 * np.pi * G_pc * DL * DLS)
    r200 = (3 * M200 / (4 * np.pi * 200 * rhoc)) ** (1 / 3)
    rs = r200 / c200
    rhos = M200 / (4 * np.pi * rs ** 3 * (np.log1p(c200) - c200 / (1 + c200)))
    kappa_s = rhos * rs / Scr
    M_Lz = rs ** 2 * DS * (1 + z_L) / (4 * G_pc * DL * DLS)
    return dict(M200=M200, c200=c200, z_L=z_L, z_S=z_S, rs_pc=rs, rhos=rhos, kappa=4 * kappa_s, M_Lz=M_Lz,
                Sigma_cr=Scr)


def concentration_dj19(M200, z_L):
    """Median c200 of Diemer & Joyce (2019), via colossus (Planck18), as scripts/6_cdm_halos/fiona_cdm.py."""
    from colossus.cosmology import cosmology
    from colossus.halo import concentration
    from astropy.cosmology import Planck18 as COSMO
    cosmology.setCosmology('planck18')
    return float(concentration.concentration(M200 * COSMO.h, '200c', z_L, model='diemer19'))


def einstein_radius(pot, kappa):
    """Einstein radius u_E (r_s units): kappa m2d(u)/u^2 = 1, i.e. mean convergence 1. NaN if subcritical."""
    f = lambda lu: np.log(kappa * pot.m2d(np.array([np.exp(lu)]))[0]) - 2 * lu
    lo, hi = np.log(1e-12), np.log(1e4 * pot.c)
    if f(lo) < 0:
        return np.nan
    return float(np.exp(brentq(f, lo, hi, xtol=1e-14)))
