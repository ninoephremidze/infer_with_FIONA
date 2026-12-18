"""Detected LISA MBHB events from the Klein et al. (2016) catalogs, the populations of Caliskan et al. (2023):
light seeds (popIII), heavy seeds with delays (Q3_d), heavy seeds without delays (Q3_nod).

Catalogs: https://people.sissa.it/~barausse/catalogs/Klein16_{PopIII,Q3delays,Q3nodelays}.dat.bz2, fetched and converted
to .npy by fetch_klein16.py into $KLEIN16_DIR (default outputs/populations/klein16_catalogs, 407 MB with the downloads,
not shipped). Columns used:
1 z, 2 m1, 3 m2 (source frame, Msun), 23 comoving number density of the row's merger tree [Mpc^-3]. Rate per observed
year: r_i = w_i (dV_c/dz)(dz/dt) / (1+z), Planck 2018; totals 170.6, 8.07, 118.7 /yr against Klein+16 Table 1 175.4,
8.18, 121.8 (the 1-3% difference is the cosmology).

Sampling (Caliskan+23 Sec. IV.2: masses, redshift and coalescence time sampled for a 4-yr mission, zero spins):
N_DRAW mergers per model drawn with probability r_i, coalescence time uniform in [0, 4 yr] after the mission start,
each drawn event carrying weight 4 yr x R_tot / N_DRAW. SNR: IMRPhenomD |h_+|, |h_x| at a random inclination with the sky-averaged LISA PSD (as the
detectability grid; Caliskan+23 use IMRPhenomHM with the full LISA response and random extrinsic angles):
  snr_det  from the frequency at the mission start (Newtonian chirp time t_c) to the IMRPhenomD cutoff: detection, > 8,
  snr_lens from one month before merger to the cutoff: the band of the Delta chi^2 grid (bgo_pop.py), used to rescale it.
Writes $LISA_CATALOG_OUT/lisa_catalog_<model>.npz (all drawn events, with a 'det' mask; default
data/paper/populations, the shipped files, 1.3 MB each).

Inclination: the explicit g(iota) below is the inclination treatment. It needs the PSD WITHOUT the 4/5 inclination
average, so lisa_psd is called with inclination_average=False (the shipped catalogs, 2026-12-06, were made with the
lisa_psd of that date: 20/3 fix, no 4/5). With the default lisa_psd the SNRs would be averaged over the inclination
twice.

  python scripts/8_populations/lisa_catalog.py popIII [N_DRAW]      (NPROC workers, default 4)
"""
import os, sys
import numpy as np
from multiprocessing import Pool

from infer_with_fiona import paths
from infer_with_fiona.fisher import imrphenomd_pycbc_amplitude, lisa_psd, f_1month
from astropy.cosmology import Planck18 as C
import astropy.units as u

FILES = {'popIII': 'Klein16_PopIII', 'Q3_d': 'Klein16_Q3delays', 'Q3_nod': 'Klein16_Q3nodelays'}
KLEIN16_DIR = os.environ.get('KLEIN16_DIR', str(paths.OUTPUTS_DIR / 'populations' / 'klein16_catalogs'))
OUT_DIR = os.environ.get('LISA_CATALOG_OUT', str(paths.DATA_DIR / 'paper' / 'populations'))
T_MIS = 4.0                                    # yr
YR_S, MSUN_S = 3.15576e7, 4.925490947e-6       # s, G Msun / c^3 [s]
SNR_TH = 8.0


def f_at(t_s, mtz, eta):
    """GW frequency a time t_s before merger (leading-order chirp time), detector-frame total mass mtz."""
    mcz = eta ** 0.6 * mtz * MSUN_S
    return (5.0 / (256.0 * t_s * np.pi ** (8.0 / 3.0))) ** 0.375 * mcz ** (-0.625)


def snr(args):
    m1, m2, z, dl, tc = args
    mtz = (m1 + m2) * (1 + z); eta = m1 * m2 / (m1 + m2) ** 2
    f_hi = min(0.2 / (mtz * MSUN_S), 1.0)
    out = []
    for f_lo in (max(f_at(tc * YR_S, mtz, eta), 1e-5), max(f_1month(m1 + m2, eta, z), 1e-5)):
        if f_lo >= f_hi:
            out.append(0.0); continue
        f = np.geomspace(f_lo, f_hi, 1024)
        h = imrphenomd_pycbc_amplitude(f, m1, m2, z, dl, f_lo, f_hi, delta_f=max(f_lo / 20, 1e-8))
        out.append(float(np.sqrt(4 * np.trapezoid(h ** 2 / lisa_psd(f, inclination_average=False), f))))
    return out


if __name__ == '__main__':
    model = sys.argv[1]; n_draw = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    rng = np.random.default_rng(7)
    d = np.load(f'{KLEIN16_DIR}/{FILES[model]}.npy')
    z, m1, m2, w = d[:, 0], d[:, 1], d[:, 2], d[:, -1]
    zg = np.linspace(1e-4, 20.5, 4000)
    k = (C.differential_comoving_volume(zg).to(u.Mpc ** 3 / u.sr).value * 4 * np.pi
         * (C.H(zg) * (1 + zg)).to(1 / u.yr).value / (1 + zg))
    r = w * np.interp(z, zg, k)
    R = r.sum()
    idx = rng.choice(len(r), size=n_draw, p=r / R)
    zz, a, b = z[idx], np.maximum(m1[idx], m2[idx]), np.minimum(m1[idx], m2[idx])
    dl = C.luminosity_distance(np.maximum(zz, 1e-4)).to(u.Mpc).value
    tc = rng.uniform(0, T_MIS, n_draw)
    with Pool(int(os.environ.get('NPROC', 4))) as pool:
        S = np.array(pool.map(snr, zip(a, b, zz, dl, tc), chunksize=50))
    # inclination (2026-12-06): S is 4 int |h+|^2/S_n of the face-on h+ (g = 1). With Robson+19's sky- and polarization-
    # averaged S_n, an event at inclination iota has rho^2 = 4 int (|h+|^2 + |hx|^2)/S_n = g(iota) x S^2,
    # g = (1+c^2)^2/4 + c^2 (c = cos iota uniform: face-on 2, edge-on 1/4, mean 4/5), as Caliskan+23's random angles.
    cosi = rng.uniform(-1, 1, n_draw)
    g = (1 + cosi ** 2) ** 2 / 4 + cosi ** 2
    S = S * np.sqrt(g)[:, None]
    wt = np.full(n_draw, T_MIS * R / n_draw)
    det = S[:, 0] > SNR_TH
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(f'{OUT_DIR}/lisa_catalog_{model}.npz', m1z=a * (1 + zz), m2z=b * (1 + zz), z=zz, tc=tc, snr_det=S[:, 0],
             snr_lens=S[:, 1], cosi=cosi, w=wt, det=det, rate_tot=R, n_draw=n_draw)
    mtz = (a + b) * (1 + zz)
    print(f'{model}: total rate {R:.4g}/yr -> {T_MIS * R:.4g} mergers in {T_MIS:g} yr; detected (SNR > {SNR_TH:g}): '
          f'{wt[det].sum():.4g} (Caliskan+23: {dict(popIII=282, Q3_d=32, Q3_nod=474)[model]})')
    for q, lab in ((det, 'detected'),):
        print(f'  {lab}: z_S median {np.median(zz[q]):.2f} [5-95%: {np.percentile(zz[q], 5):.2f}-{np.percentile(zz[q], 95):.2f}], '
              f'M_tot,z median {np.median(mtz[q]):.3g} [5-95%: {np.percentile(mtz[q], 5):.3g}-{np.percentile(mtz[q], 95):.3g}], '
              f'snr_det median {np.median(S[q, 0]):.3g}, snr_lens median {np.median(S[q, 1]):.3g}')
        inside = q & (mtz >= 1e5) & (mtz <= 1e8) & (zz >= 1) & (zz <= 10)
        print(f'  share of detected events inside the Delta chi^2 grid (M_tot,z 1e5-1e8, z_S 1-10): {wt[inside].sum() / max(wt[q].sum(), 1e-30):.2f}')
