#!/usr/bin/env python
"""Does the soliton dominate the lensing of an axion halo at the LIGO lens masses? (Paper II, Section sec:ula:
"the envelope alone is always subcritical, with a mean convergence below 0.13 for M200 up to 1e10 Msun, and whenever
the halo lenses strongly, the soliton accounts for 94-99% of the mass within the Einstein radius".)

Port of the scratch scan claude_scratch_tools/soliton_nfw/profile_scan.py (2026-10-21), unchanged in what it computes.
Axion halo = Schive et al. (2014) soliton + NFW envelope, LIGO benchmark geometry (z_L = 0.052, z_S = 0.108), lens
redshift fixed, flat LCDM (H0 = 70, Om0 = 0.3, colossus):
  soliton   r_c = 1.6 kpc a^(1/2) m22^-1 (M_vir/1e9 Msun)^(-1/3)   (Schive+14 core-halo relation),
            rho = rho_c / [1 + 0.091 (r/r_c)^2]^8, rho_c = 1.9 a^-1 m23^-2 (r_c/kpc)^-4 Msun/pc^3 as in the scratch
            scan (variant 'scratch'), and the physical rho_c = 1.9 m23^-2 (r_c/kpc)^-4 of the 2026-12-04 fix of
            infer_with_fiona.uldm_halo (variant 'physical'), which lowers rho_c by a = 1/(1+z_L) = 0.95,
  envelope  NFW with the Diemer & Joyce (2019) concentration (colossus 'diemer19', mass definition 'vir').
For each (M_vir, m_a) on the grid M_vir = 1e6 ... 1e10 Msun, m_a = 1e-19 ... 1e-15 eV (half-decade steps), the
projected densities are integrated numerically (quad), the Einstein radius xi_E is where the mean convergence of
soliton + NFW is 1, and the soliton fraction is M_sol,2D(<xi_E) / M_2D(<xi_E). The envelope alone is
characterised by its largest mean convergence on the radial grid (1e-4 r_c to 3 r_s,NFW).

The halo mass is M_vir, as in the scratch scan. The paper quotes it as M200. At these masses and z_L = 0.05,
M_vir is 10-13% above M200c for the same halo (colossus, diemer19 concentration), which does not change the
conclusions.

Writes data/paper/cdm_ula/soliton_dominance.json (one row per grid point). About 8 min on one core (two variants):
  srun -p test -c 2 --mem=4G -t 30 python scripts/9_ula/soliton_dominance.py
"""
import json

import numpy as np
from colossus.cosmology import cosmology
from colossus.halo import concentration, profile_nfw
from scipy.integrate import quad, cumulative_trapezoid

from infer_with_fiona import paths

OUT = paths.DATA_DIR / 'paper' / 'cdm_ula' / 'soliton_dominance.json'
cosmo = cosmology.setCosmology('flat70', {'flat': True, 'H0': 70.0, 'Om0': 0.3, 'Ob0': 0.0486, 'sigma8': 0.8159,
                                          'ns': 0.9667})
G = 4.30091e-3          # pc Msun^-1 (km/s)^2
C_KMS = 299792.458
zL, zS = 0.052, 0.108
DA = lambda z1, z2: (cosmo.comovingDistance(z1, z2) / cosmo.h) / (1 + z2) * 1e6   # pc, flat
DL, DS, DLS = DA(0, zL), DA(0, zS), DA(zL, zS)
SIGCRIT = C_KMS ** 2 * DS / (4 * np.pi * G * DL * DLS)                            # Msun / pc^2
a = 1 / (1 + zL)
M_VIR = [1e6, 1e7, 1e8, 1e9, 1e10]
M22 = 10 ** np.arange(3, 7.01, 0.5)                                               # m_a / 1e-22 eV = 1e3 ... 1e7


def soliton(m22, mvir, variant='scratch'):
    rc = 1.6e3 * a ** 0.5 / m22 * (mvir / 1e9) ** (-1 / 3)                        # pc (Schive+14)
    rho_c = 1.9 / (10 * m22) ** 2 / (rc / 1e3) ** 4                                  # Msun / pc^3 (m in 1e-23 eV)
    if variant == 'scratch':
        rho_c /= a                                                                   # the scan's comoving factor
    return rc, (lambda r: rho_c / (1 + 0.091 * (r / rc) ** 2) ** 8)


def nfw(mvir):
    c = concentration.concentration(mvir * cosmo.h, 'vir', zL, model='diemer19')
    p = profile_nfw.NFWProfile(M=mvir * cosmo.h, c=c, z=zL, mdef='vir')
    rhos, rs = p.par['rhos'] * cosmo.h ** 2 / 1e9, p.par['rs'] / cosmo.h * 1e3       # Msun/pc^3, pc
    return c, rs, (lambda r: rhos / ((r / rs) * (1 + r / rs) ** 2))


def sigma(rho, R, rmax):
    return np.array([2 * quad(lambda z: rho(np.hypot(Ri, z)), 0, rmax, limit=200, points=[Ri])[0] for Ri in R])


def einstein(R, Sig):
    M = cumulative_trapezoid(2 * np.pi * R * Sig, R, initial=0) + np.pi * R[0] ** 2 * Sig[0]
    kbar = M / (np.pi * R ** 2 * SIGCRIT)
    if kbar[0] < 1:
        return np.nan, M
    i = np.where(kbar < 1)[0]
    return (np.nan if len(i) == 0 else np.interp(1, kbar[i[0]:i[0] - 2:-1], R[i[0]:i[0] - 2:-1])), M


def scan(variant):
    rows = []
    print(f'z_L = {zL}, z_S = {zS}: D_L = {DL / 1e6:.0f} Mpc, Sigma_crit = {SIGCRIT:.3g} Msun/pc^2')
    for mvir in M_VIR:
        c, rs, rho_n = nfw(mvir)
        for m22 in M22:
            rc, rho_s = soliton(m22, mvir, variant)
            R = np.geomspace(1e-4 * rc, 3 * rs, 500)
            Ss, Sn = sigma(rho_s, R, 50 * rc), sigma(rho_n, R, 10 * rs * c)
            RE, M = einstein(R, Ss + Sn)
            _, Msol = einstein(R, Ss)
            _, Mn = einstein(R, Sn)
            kn = float(np.max(Mn / (np.pi * R ** 2 * SIGCRIT)))                  # envelope alone: max mean convergence
            row = dict(M_vir=mvir, m_a=float(m22 * 1e-22), c=float(c), rs_nfw_pc=float(rs), rc_pc=float(rc),
                       kbar_env_max=kn, strong=bool(np.isfinite(RE)))
            if np.isfinite(RE):
                row.update(xiE_pc=float(RE), M_Lz=float((1 + zL) * np.interp(RE, R, M)),
                           f_sol=float(np.interp(RE, R, Msol) / np.interp(RE, R, M)), rc_over_xiE=float(rc / RE))
                msg = (f'xi_E = {RE:.3g} pc, M_Lz = {row["M_Lz"]:.3g}, soliton fraction {row["f_sol"]:.3f}, '
                       f'r_c/xi_E = {rc / RE:.2g}')
            else:
                msg = f'subcritical (max mean kappa {np.max(M / (np.pi * R ** 2 * SIGCRIT)):.2g})'
            print(f'M_vir {mvir:.0e}  c {c:5.1f} | m_a {m22 * 1e-22:.0e} eV: r_c {rc:9.3g} pc | envelope max mean kappa '
                  f'{kn:.3g} | {msg}', flush=True)
            rows.append(row)
    return rows


if __name__ == '__main__':
    res = dict(z_L=zL, z_S=zS, note='port of claude_scratch_tools/soliton_nfw/profile_scan.py, halo mass is M_vir')
    for variant in ('scratch', 'physical'):
        print(f'== rho_c variant: {variant}')
        rows = scan(variant)
        res[variant] = rows
        s = [r['f_sol'] for r in rows if r['strong']]
        print(f'envelope alone: max mean convergence {max(r["kbar_env_max"] for r in rows):.3f} (M_vir <= 1e10)')
        print(f'strong lenses: {len(s)} of {len(rows)}, soliton fraction within xi_E {min(s):.3f}-{max(s):.3f}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT)
