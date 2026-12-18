"""Paper II, Section sec:sidm (cored SIDM halos from the CIS lens): the coefficient of Eq. sidm_sigma, the mean
relative velocity <v>, the halo ages t_age, and the CIS mass-scan core-size limits translated into sigma/m with the
lens redshift marginalized (Eq. pzL).

1. Eq. sidm_sigma: sigma/m = 4 pi G (x_c xi_0)^2 / (sigma_v^2 <v> t_age), xi_0^2 = 4 G M_Lz d_eff / c^2,
   sigma_v^2 = xi_0 c^2 / (4 pi (1+z_L) d_eff), <v> = 4 sigma_v / sqrt(pi). At M_Lz = 100 Msun, d_eff = 0.1 Gpc,
   z_L = 0, x_c = 1 and t_age = 9 Gyr this gives the coefficient (paper: 4.3e-6 cm^2/g). The exponents 1/4, 7/4 and
   3/2 are checked numerically. <v> ~ 4 km/s (M_Lz/100)^(1/4) is evaluated at T23's conservative z_L for the source
   at d_L = 500 Mpc.
2. t_age: the EPS median half-mass formation time of scripts/8_populations/halo_age.py for M200 = 1e6-1e10 Msun at
   z_L = 0.05 and 1 (paper: ~9 and 3 Gyr).
3. The z_L-marginalized limits (paper: sigma/m <~ 1.5e-6 at M_Lz = 100 and 1.4e-8 at 1000 Msun, <v> ~ 4-7 km/s).
   This is the code of the former notebook 04 (commit 94f7f9c, cells 9, 11 and 15, which printed these numbers),
   unchanged: T23's lens-redshift distribution (their Eq. 69) with T23's SIS relation M_vir(M_Lz, z_L), the Tinker08
   mass function, and the flat cosmology of infer_with_fiona.dm_conversions (H0 = 70, Om = 0.3). Each posterior
   sample gets its own z_L (rng seed 20261020, same draw order), and the limit is the 95% quantile of sigma/m for a
   prior flat in sigma/m (each sample weighted by x_c). The plain 95% quantile (prior flat in x_c) is printed too.
   <v> is the median over P(z_L) at the injected M_Lz.

Inputs (committed): results/posteriors/fiona/CIS_glworia_repro_mlz{30,100,300,1000}_xc0.02_y0.3_..._0.npz
  python paper/paper2/numbers_sidm_cis.py
"""
import os
import sys
import numpy as np
from scipy.constants import G as G_SI, c as C_SI

from infer_with_fiona import paths, posteriors
from infer_with_fiona import dm_conversions as D

MSUN, GPC_M, GYR_S = 1.98847e30, 3.0856775814913673e25, 3.15576e16
T_AGE_LIGO = 9.0
XC_TRUE, Y_TRUE = 0.02, 0.3
SCAN = [30, 100, 300, 1000]
H0, OM = 70.0, 0.3
SEED = 20261020
# values in paper2_dm_constraints.tex (Section sec:sidm), for the check below
PAPER = dict(coef=4.3e-6, v100=4.0, t_age_005=9.0, t_age_1=3.0, s100=1.5e-6, s1000=1.4e-8, v_range=(4, 7))


def _cosmo():
    from colossus.cosmology import cosmology
    return cosmology.setCosmology('paper_flat70', {'flat': True, 'H0': H0, 'Om0': OM, 'Ob0': 0.0486,
                                                   'sigma8': 0.8159, 'ns': 0.9667})


def m_vir(mlz, zl, deff):
    # T23's SIS relation between the lens mass and the virial mass (their Eq. A11, h = 0.7)
    return (mlz * (6.5e17 * deff ** -3) ** (1 / 3) / (2 * (1 + zl) ** 2)) ** 0.75


def v_sigma(xc, mlz, zl, deff_gpc, t_age_gyr):
    """<v> [km/s] and sigma/m [cm^2/g] from the core-formation condition on the CIS profile (paper Eq. sidm_sigma)."""
    deff = np.asarray(deff_gpc) * GPC_M
    xi0 = np.sqrt(4 * G_SI * mlz * MSUN * deff / C_SI ** 2)
    sv = np.sqrt(xi0 * C_SI ** 2 / (4 * np.pi * (1 + zl) * deff))
    v = 4 / np.sqrt(np.pi) * sv
    return v / 1e3, 4 * np.pi * G_SI * (np.asarray(xc) * xi0) ** 2 / (sv ** 2 * v * t_age_gyr * GYR_S) * 10.0


class LensRedshift:
    """T23's lens-redshift distribution (their Eq. 69) for a source at z_s, tabulated against M_Lz (notebook 04)."""

    def __init__(self, z_s, logm_min, logm_max, rng, n_m=70, n_z=300):
        self.cosmo = _cosmo()
        self.rng = rng
        self.zs = z_s
        self.z = np.linspace(1e-3, z_s - 1e-3, n_z)
        self.deff = np.array([D.d_eff_Gpc(float(z), z_s) for z in self.z])
        self.logm = np.linspace(logm_min, logm_max, n_m)
        cdf = []
        for lm in self.logm:
            p = self.pdf(10 ** lm)
            c = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(self.z))])
            cdf.append(c / c[-1])
        self.cdf = np.array(cdf)

    def pdf(self, mlz):
        from colossus.lss import mass_function
        mv = m_vir(mlz, self.z, self.deff)
        dndlnM = np.array([mass_function.massFunction(m * self.cosmo.h, z, mdef='200c', model='tinker08',
                                                      q_out='dndlnM') for m, z in zip(mv, self.z)])
        xi0_sq = 4 * G_SI * mlz * MSUN * self.deff * GPC_M / C_SI ** 2
        Hz = np.sqrt(OM * (1 + self.z) ** 3 + 1 - OM)
        p = xi0_sq * (1 + self.z) ** 2 / Hz * 0.75 * mv / mlz * dndlnM * self.cosmo.h ** 3 / mv
        return p / np.trapezoid(p, self.z)

    def draw(self, mlz):
        mlz = np.atleast_1d(mlz)
        i = np.clip(np.round(np.interp(np.log10(mlz), self.logm, np.arange(len(self.logm)))).astype(int),
                    0, len(self.logm) - 1)
        return np.array([np.interp(u, self.cdf[ii], self.z) for u, ii in zip(self.rng.uniform(size=len(mlz)), i)])

    def v_and_sigma_over_m(self, xc, mlz, zl, t_age_gyr):
        return v_sigma(xc, mlz, zl, np.interp(zl, self.z, self.deff), t_age_gyr)


def coefficient():
    """sigma/m at x_c = 1, M_Lz = 100, d_eff = 0.1 Gpc, z_L = 0, t_age = 9 Gyr, and the numerical exponents."""
    s0 = float(v_sigma(1.0, 100.0, 0.0, 0.1, 9.0)[1])
    e_m = np.log(float(v_sigma(1.0, 1000.0, 0.0, 0.1, 9.0)[1]) / s0) / np.log(10)
    e_d = np.log(float(v_sigma(1.0, 100.0, 0.0, 1.0, 9.0)[1]) / s0) / np.log(10)
    e_z = np.log(float(v_sigma(1.0, 100.0, 1.0, 0.1, 9.0)[1]) / s0) / np.log(2)
    zs = D.z_source(500.0); zl = D.zL_pessimistic(zs)
    v100 = float(v_sigma(0.0, 100.0, zl, D.d_eff_Gpc(zl, zs), 9.0)[0])
    return dict(coef=s0, exp_M=e_m, exp_deff=e_d, exp_1pz=e_z, v100=v100, zl=zl, deff=D.d_eff_Gpc(zl, zs))


def ages():
    sys.path.insert(0, str(paths.REPO_ROOT / 'scripts' / '8_populations'))
    import halo_age as HA
    return {zl: [HA.t_age(m, zl) for m in (1e6, 1e8, 1e9, 1e10)] for zl in (0.05, 1.0)}


def zl_marginalized_limits():
    """The notebook-04 cells: per-sample z_L draws, flat-sigma and flat-x_c 95% upper limits, <v> at each M_Lz."""
    rng = np.random.default_rng(SEED)
    z_S = D.z_source(500.0)
    Z = LensRedshift(z_S, -1.2, np.log10(2000) + 0.6, rng)
    SIG, rows = {}, []
    for m in SCAN:                                                        # notebook cell 11 (same draw order)
        s, _ = posteriors.load_fiona(posteriors.fiona_label('CIS', Y_TRUE, XC_TRUE, mlz=m))
        mlz = np.asarray(s['MLz'])
        SIG[m] = Z.v_and_sigma_over_m(np.maximum(s['lp'], 1e-6), mlz, Z.draw(mlz), T_AGE_LIGO)[1]
        v_t, s_t = Z.v_and_sigma_over_m(XC_TRUE, float(m), Z.draw(np.full(20000, float(m))), T_AGE_LIGO)
        rows.append(dict(MLz=m, v=np.median(v_t), xc_ul=np.percentile(s['lp'], 95),
                         s_ul_flatxc=np.percentile(SIG[m], 95), s_inj=np.median(s_t)))
    for r in rows:                                                        # notebook cell 15: flat-sigma 95% UL
        s, _ = posteriors.load_fiona(posteriors.fiona_label('CIS', Y_TRUE, XC_TRUE, mlz=r['MLz']))
        xs = np.asarray(s['lp']); sg = np.asarray(SIG[r['MLz']])
        o = np.argsort(sg); c = np.cumsum(xs[o])
        r['s_ul'] = np.interp(0.95 * c[-1], c, sg[o])
    return rows


def _rnd(x, nd):
    return float(f'{x:.{nd - 1}e}')


def make(verbose=True):
    co = coefficient()
    ag = ages()
    rows = zl_marginalized_limits()
    R = {r['MLz']: r for r in rows}
    checks = {
        'coefficient 4.3e-6 cm^2/g': _rnd(co['coef'], 2) == PAPER['coef'],
        'exponents 1/4, 7/4, 3/2': np.allclose([co['exp_M'], co['exp_deff'], co['exp_1pz']], [0.25, 1.75, 1.5],
                                               atol=1e-9),
        '<v> ~ 4 km/s at 100 Msun': round(co['v100']) == PAPER['v100'],
        't_age ~ 9 Gyr at z_L 0.05': min(ag[0.05]) <= PAPER['t_age_005'] <= max(ag[0.05]),
        't_age ~ 3 Gyr at z_L 1': min(ag[1.0]) <= PAPER['t_age_1'] <= max(ag[1.0]),
        'sigma/m < 1.5e-6 at 100 Msun': _rnd(R[100]['s_ul'], 2) == PAPER['s100'],
        'sigma/m < 1.4e-8 at 1000 Msun': _rnd(R[1000]['s_ul'], 2) == PAPER['s1000'],
        '<v> ~ 4-7 km/s': (round(R[100]['v']), round(R[1000]['v'])) == PAPER['v_range'],
    }
    if verbose:
        print(f'Eq. sidm_sigma: sigma/m = {co["coef"]:.3g} cm^2/g x_c^2 (M_Lz/100)^{co["exp_M"]:.3f} '
              f'(d_eff/0.1 Gpc)^{co["exp_deff"]:.3f} (1+z_L)^{co["exp_1pz"]:.3f} (9 Gyr/t_age)  (paper: 4.3e-6, 1/4, 7/4, 3/2)')
        print(f'<v> at M_Lz = 100 Msun, z_L = {co["zl"]:.4f} (d_eff = {co["deff"]:.4f} Gpc): {co["v100"]:.2f} km/s '
              f'(paper: ~4 km/s)')
        for zl, t in ag.items():
            print(f't_age at z_L = {zl:g} for M200 = 1e6, 1e8, 1e9, 1e10 Msun: ' + ', '.join(f'{x:.1f}' for x in t)
                  + ' Gyr' + (' (paper: ~9 Gyr)' if zl < 0.5 else ' (paper: ~3 Gyr)'))
        print(' M_Lz   <v> [km/s]   x_c 95% UL   sigma/m 95% UL: flat sigma (text) / flat x_c   injected [cm^2/g]')
        for r in rows:
            print(f'{r["MLz"]:5d}   {r["v"]:8.2f}   {r["xc_ul"]:10.3f}   {r["s_ul"]:14.3g} / {r["s_ul_flatxc"]:9.3g}'
                  f'      {r["s_inj"]:.3g}')
        print(f'z_L marginalized: sigma/m < {R[100]["s_ul"]:.2g} at 100 and {R[1000]["s_ul"]:.2g} at 1000 Msun, '
              f'<v> {R[100]["v"]:.1f}-{R[1000]["v"]:.1f} km/s (paper: 1.5e-6, 1.4e-8, 4-7 km/s)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return dict(coef=co, ages=ag, rows=rows), all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
