"""Source populations for population-averaged lensing rates (following Guo & Lu 2022, arXiv 2207.00325, and
Caliskan et al. 2023, arXiv 2307.06990).

All sources are returned as dict(m1z, m2z, z, snr, w): detector-frame component masses [Msol], source redshift,
SNR, and a weight (events per year for the LIGO forecast, 1 per observed event for GWTC, detected events per
4-yr mission for the LISA grid).

LIGO, observed:  gwtc_events()       GWOSC cumulative GWTC list (median m1, m2 source frame, z, network SNR), BBHs.
LIGO, forecast:  ligo_forecast(psd)  Madau-Dickinson merger rate (alpha 2.7, beta 2.9, z_p 1.9, as Caliskan+23
                 "Lensing or luck?"), normalized to R(z=0.2) = R02 Gpc^-3 yr^-1 (GWTC-3: 17.9-44), GWTC-3 power law +
                 peak masses (median hyperparameters), Finn (1996) orientation factor, single detector rho > 8
                 (as Guo & Lu). rho = rho_max(m1z, m2z, d_L) Theta / 4 with rho_max for a face-on, overhead source.
LISA, grid:      lisa_grid(model)    Caliskan+23 model-agnostic grid (M_tot,z x z_S), weighted to the detected numbers
                 per seed model (popIII 282, Q3_d 32, Q3_nod 474 in 4 yr, Klein+16) -- placeholder until the catalogs
                 are available; the shape of the weights over (M, z_S) is set in lisa_grid. Not used by the paper.
LISA, catalogs:  lisa_catalog(model) the Klein+16 catalogs as Caliskan+23 (lisa_catalog.py), used by the paper.

Inputs, all in data/paper/populations/ ($POP_DATA overrides):
  gwtc_cumulative.json      GWOSC event API, cumulative GWTC list (https://gwosc.org/eventapi/json/GWTC/), snapshot of
                            2026-12-03 with 391 events (the live list has grown since; use the shipped snapshot)
  rho_max_{o4,aplus}.npz    rho_max_table() cache (made on first use if missing)
  lisa_catalog_<model>.npz  lisa_catalog.py
"""
import json, os
import numpy as np
from astropy.cosmology import Planck18 as COSMO
import astropy.units as u

from infer_with_fiona import paths
DATA = os.environ.get('POP_DATA', str(paths.DATA_DIR / 'paper' / 'populations'))
R02 = float(os.environ.get('R02', 28.0))          # BBH rate at z = 0.2 [Gpc^-3 yr^-1], GWTC-3 range 17.9-44
PLP = dict(alpha=3.4, beta_q=1.1, mmin=5.1, mmax=86.9, lam=0.039, mu=33.7, sig=3.6, dm=4.8)   # GWTC-3 PP medians


def gwtc_events(min_m2=3.0, min_pastro=0.5):
    d = json.load(open(f'{DATA}/gwtc_cumulative.json'))['events']
    ev = [v for v in d.values() if v['mass_1_source'] and v['mass_2_source'] and v['redshift']
          and v['network_matched_filter_snr'] and v['mass_2_source'] > min_m2 and (v['p_astro'] or 1) > min_pastro]
    z = np.array([v['redshift'] for v in ev])
    return dict(name=np.array([v['commonName'] for v in ev]), cat=np.array([v['catalog.shortName'] for v in ev]),
                m1z=np.array([v['mass_1_source'] for v in ev]) * (1 + z),
                m2z=np.array([v['mass_2_source'] for v in ev]) * (1 + z), z=z,
                snr=np.array([v['network_matched_filter_snr'] for v in ev]), w=np.ones(len(ev)))


def md_rate(z, alpha=2.7, beta=2.9, zp=1.9):
    return (1 + z) ** alpha / (1 + ((1 + z) / (1 + zp)) ** (alpha + beta))


def _smooth(m, mmin, dm):
    out = np.zeros_like(m, dtype=float)
    out[m >= mmin + dm] = 1.0
    k = (m > mmin) & (m < mmin + dm)
    mp = m[k] - mmin
    with np.errstate(over='ignore'):
        out[k] = 1.0 / (1.0 + np.exp(dm / mp + dm / (mp - dm)))
    return out


def plp_m1(m, p=PLP):
    pl = np.where((m >= p['mmin']) & (m <= p['mmax']), m ** -p['alpha'], 0.0)
    mg = np.linspace(p['mmin'], p['mmax'], 4000)
    pl /= np.trapezoid(mg ** -p['alpha'], mg)
    g = np.exp(-0.5 * ((m - p['mu']) / p['sig']) ** 2) / (np.sqrt(2 * np.pi) * p['sig'])
    return ((1 - p['lam']) * pl + p['lam'] * g) * _smooth(m, p['mmin'], p['dm'])


def sample_plp(n, rng, p=PLP):
    mg = np.linspace(2.0, 100.0, 20000)
    cdf = np.cumsum(plp_m1(mg, p)); cdf /= cdf[-1]
    m1 = np.interp(rng.random(n), cdf, mg)
    m2 = np.empty(n)
    for i, a in enumerate(m1):                         # p(m2|m1) ~ q^beta_q S(m2), m2 in [2, m1]
        g = np.linspace(2.0, a, 400)
        c = np.cumsum((g / a) ** p['beta_q'] * _smooth(g, p['mmin'], p['dm'])) + 1e-300
        m2[i] = np.interp(rng.random() * c[-1], c, g)
    return m1, m2


def finn_theta(n, rng):
    t = np.linspace(0, 4, 4001)
    cdf = np.cumsum(5 * t * (4 - t) ** 3 / 256); cdf /= cdf[-1]
    return np.interp(rng.random(n), cdf, t)


def rho_max_table(psd='o4', mz=np.geomspace(3, 400, 40)):
    """rho_max(m1z, m2z) at d_L = 1 Gpc for a face-on, overhead source (|h_+|, F_+ = 1), cached to disk."""
    path = f'{DATA}/rho_max_{psd}.npz'
    if os.path.exists(path):
        d = np.load(path); return d['mz'], d['rho']
    from infer_with_fiona.fisher import imrphenomd_pycbc_amplitude, ligo_o4_psd, ligo_aplus_psd
    S_of = {'o4': ligo_o4_psd, 'aplus': ligo_aplus_psd}[psd]
    f = np.arange(10.0, 2048.0, 0.25); S = S_of(f)
    rho = np.zeros((len(mz), len(mz)))
    for i, a in enumerate(mz):
        for j, b in enumerate(mz[:i + 1]):
            h = imrphenomd_pycbc_amplitude(f, a, b, 0.0, 1000.0, 10.0, 2048.0, delta_f=0.25)
            rho[i, j] = rho[j, i] = np.sqrt(4 * np.trapezoid(h ** 2 / S, f))
    np.savez(path, mz=mz, rho=rho)
    return mz, rho


def ligo_forecast(psd='o4', n=200000, zmax=2.5, snr_th=8.0, seed=1):
    from scipy.interpolate import RegularGridInterpolator
    rng = np.random.default_rng(seed)
    zg = np.linspace(1e-4, zmax, 3000)
    pz = md_rate(zg) / (1 + zg) * COSMO.differential_comoving_volume(zg).to(u.Gpc ** 3 / u.sr).value * 4 * np.pi
    norm_yr = R02 / md_rate(0.2) * np.trapezoid(pz, zg)          # all mergers per year (observer frame)
    cdf = np.cumsum(pz); cdf /= cdf[-1]
    z = np.interp(rng.random(n), cdf, zg)
    m1, m2 = sample_plp(n, rng)
    mz, rho = rho_max_table(psd)
    I = RegularGridInterpolator((np.log(mz), np.log(mz)), np.log(rho), bounds_error=False, fill_value=None)
    m1z, m2z = m1 * (1 + z), m2 * (1 + z)
    dl = COSMO.luminosity_distance(z).to(u.Mpc).value
    snr = np.exp(I(np.c_[np.log(m1z), np.log(m2z)])) * (1000.0 / dl) * finn_theta(n, rng) / 4
    k = snr > snr_th
    return dict(m1z=m1z[k], m2z=m2z[k], z=z[k], snr=snr[k], w=np.full(k.sum(), norm_yr / n),
                n_all_per_yr=norm_yr)


LISA_NDET = {'popIII': 282, 'Q3_d': 32, 'Q3_nod': 474}


def lisa_catalog(model='Q3_nod'):
    """Detected LISA events (SNR > 8 over a 4-yr mission) drawn from the Klein et al. (2016) catalogs as Caliskan+23
    (lisa_catalog.py): popIII (light seeds), Q3_d (heavy seeds, delays), Q3_nod (heavy seeds, no delays). snr is the
    last-month SNR, the band of the Delta chi^2 grid; w = expected detected events in 4 yr per drawn event."""
    d = np.load(f'{DATA}/lisa_catalog_{model}.npz')
    k = d['det']
    return dict(m1z=d['m1z'][k], m2z=d['m2z'][k], z=d['z'][k], snr=d['snr_lens'][k], w=d['w'][k])


def lisa_grid(model='Q3_nod', mz=np.geomspace(1e5, 1e8, 4), zs=np.array([1.0, 3.0, 6.0, 10.0])):
    """Placeholder LISA population: uniform weight over the (log M_tot,z, z_S) grid, total = detected events in
    4 yr for the seed model. To be replaced by the Klein+16 catalogs."""
    M, Z = np.meshgrid(mz, zs, indexing='ij')
    w = np.full(M.size, LISA_NDET[model] / M.size)
    return dict(m1z=M.ravel() / 2, m2z=M.ravel() / 2, z=Z.ravel(), snr=np.full(M.size, np.nan), w=w)


if __name__ == '__main__':
    g = gwtc_events()
    print(f'GWTC: {len(g["z"])} BBHs, z median {np.median(g["z"]):.2f}, SNR median {np.median(g["snr"]):.1f}, '
          f'M_tot,z median {np.median(g["m1z"] + g["m2z"]):.0f}')
    for psd in ('o4', 'aplus'):
        F = ligo_forecast(psd)
        print(f'{psd}: {F["w"].sum():.0f} detected/yr (rho>8, single detector) of {F["n_all_per_yr"]:.0f} mergers/yr; '
              f'z median {np.median(F["z"]):.2f} [10-90%: {np.percentile(F["z"], 10):.2f}-{np.percentile(F["z"], 90):.2f}], '
              f'SNR median {np.median(F["snr"]):.1f}, M_tot,z median {np.median(F["m1z"] + F["m2z"]):.0f}')
