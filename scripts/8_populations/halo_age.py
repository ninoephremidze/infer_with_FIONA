"""Halo age t_age(M200, z_L) = t(z_L) - t(z_form), with z_form the median half-mass formation redshift of extended
Press-Schechter theory (Lacey & Cole 1993), the definition of the paper (Sec. sidm, ~9 Gyr at z_L ~ 0.05 and ~3 Gyr
at z_L ~ 1). omega = [delta_c(z_f) - delta_c(z_L)] / sqrt(S(M/2) - S(M)) has p(omega) = 2 omega (1/f - 1)
erfc(omega / sqrt 2) for f = 1/2 (LC93 Eq. 2.26, exact for white noise and accurate in general); its median sets z_f.
Variant: fixed z_form (AGE_MODE=zform, Z_FORM).
  python halo_age.py      -> prints a table"""
import os
import numpy as np
from scipy.special import erfc
from scipy.optimize import brentq
from colossus.cosmology import cosmology
from colossus.lss import peaks
from astropy.cosmology import Planck18 as COSMO

cosmo = cosmology.setCosmology('planck18')
DC0 = 1.686
w = np.linspace(0, 10, 20001)
_c = np.cumsum(2 * w * erfc(w / np.sqrt(2))); _c /= _c[-1]
W_MED = float(np.interp(0.5, _c, w))


def z_form(M200, zl):
    """Median half-mass formation redshift (M200 in Msol, mass variance from colossus, Planck18)."""
    R = lambda m: peaks.lagrangianR(m * COSMO.h)
    S = lambda m: cosmo.sigma(R(m), 0.0) ** 2
    dS = S(M200 / 2) - S(M200)
    target = DC0 / cosmo.growthFactor(zl) + W_MED * np.sqrt(dS)
    return brentq(lambda z: DC0 / cosmo.growthFactor(z) - target, zl, 50.0)


def t_age(M200, zl):
    if os.environ.get('AGE_MODE') == 'zform':
        zf = float(os.environ.get('Z_FORM', 10.0))
        return max(COSMO.age(zl).value - COSMO.age(zf).value, 0.0)
    return COSMO.age(zl).value - COSMO.age(z_form(M200, zl)).value


if __name__ == '__main__':
    print(f'median omega = {W_MED:.3f}')
    for zl in (0.05, 0.3, 1.0, 2.0, 4.0):
        print(f'z_L {zl}: ' + ' '.join(f'M{m:.0e}: z_f {z_form(m, zl):.2f} t_age {t_age(m, zl):.1f}'
                                       for m in (1e6, 1e8, 1e9, 1e10)))
