"""ULA lens (Schive soliton in a cored NFW envelope, Laroche+22 core-halo relation) for the population grids
(bgo_pop.py with LENS=ula). Copied unchanged from ula_detect/ula_detect.py (ULAPhys, ula_params)."""
import numpy as np
from infer_with_fiona.fiona.lenses import AxisymmetricLens, ULASoliton
from infer_with_fiona import sidm_collapse as SC, uldm_halo as UH


class ULAPhys(AxisymmetricLens):
    """Soliton + cored-NFW halo in units of a length xi_0 (see module docstring)."""
    def __init__(self, psi0, r_sol, kappa_n, xs_n, ct):
        self.psi0, self.r_sol = float(psi0), float(r_sol)        # psi0: central convergence q Sigma_0 / Sigma_cr
        a1 = self.psi0 * self.r_sol ** 2 * (1 - (1 + self.r_sol ** -2) ** -6.5) / 6.5   # alpha_sol(1)
        self.sol = ULASoliton(psi0=a1, r_s=self.r_sol)            # ULASoliton is normalised to alpha(1) = psi0
        self._a, _, self._p, _ = UH.envelope(float(kappa_n), float(xs_n), float(ct))

    def psi_r(self, r):
        r = np.asarray(r, float)
        return self.sol.psi_r(r) + self._p(r)

    def alpha_r(self, r):
        """Soliton: Sigma = Sigma_0 (1 + x^2/r_s^2)^-7.5 -> alpha = psi0 r_s^2 [1 - (1 + x^2/r_s^2)^-6.5] / (6.5 x)."""
        x = np.maximum(np.asarray(r, float), 1e-300)
        a_sol = self.psi0 * self.r_sol ** 2 * (1 - (1 + (x / self.r_sol) ** 2) ** -6.5) / (6.5 * x)
        return a_sol + self._a(x)


def ula_params(m_a, M200, z_L, z_S):
    """uldm_halo.uldm_halo, but returning the halo also when it is subcritical (xiE_pc = 0, M_Lz = f_sol_E = nan)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    c = SC.concentration_dj19(M200, z_L)
    h = SC.nfw_halo(M200, c, z_L, z_S)
    rs, rhos, Scr = h['rs_pc'], h['rhos'], h['Sigma_cr']
    r200 = c * rs
    rc, rho_c = UH.soliton_params(m_a, M200, z_L)
    Msol_200 = UH.soliton_m3d(r200, rc, rho_c)
    q_of = lambda ct: 1.0 - rhos / (ct * rho_c)

    def deficit(ct):
        g = lambda u: u / ((u + ct) * (1 + u) ** 2)
        edges = [0.0] + [e for e in (10 * ct, 1e3 * ct, 1e-2, 1.0) if e < c] + [c]
        return 4 * np.pi * rhos * rs ** 3 * ct * sum(quad(g, a0, b0, epsrel=1e-13, limit=200)[0]
                                                      for a0, b0 in zip(edges[:-1], edges[1:]) if b0 > a0)
    F = lambda lct: q_of(np.exp(lct)) * Msol_200 / deficit(np.exp(lct)) - 1.0
    lo, hi = np.log(2.0 * rhos / rho_c), np.log(1e3)
    if F(lo) <= 0:
        raise ValueError(f'no (rt, q >= 0.5) solution for m_a={m_a:.3g}, M200={M200:.3g}')
    ct = float(np.exp(brentq(F, lo, hi, xtol=1e-14)))
    q = q_of(ct)
    m2d_tot = lambda R: q * UH.soliton_m2d(R, rc, rho_c) + rhos * rs ** 3 * UH.cnfw_m2d_hat(R / rs, ct)
    g = lambda lR: np.log(m2d_tot(np.exp(lR)) / (np.pi * np.exp(2 * lR) * Scr))
    lo, hi = np.log(1e-6 * rc), np.log(10 * r200)
    xiE, M_Lz, fsol = 0.0, np.nan, np.nan
    if g(lo) >= 0:
        xiE = float(np.exp(brentq(g, lo, hi, xtol=1e-13)))
        M_Lz = (1 + z_L) * m2d_tot(xiE)
        fsol = q * UH.soliton_m2d(xiE, rc, rho_c) / m2d_tot(xiE)
    return dict(rc_pc=rc, rho_c=rho_c, ct=ct, q=q, xiE_pc=xiE, M_Lz=M_Lz, f_sol_E=fsol, Sigma_cr=Scr,
                kappa_n=rhos * rs / Scr)
