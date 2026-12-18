"""Paper I, Secs. II C and III: the frequency bands of the Fisher-forecast sources in w, and the unlensed LIGO SNRs.

Quoted numbers checked here:
  Sec. II C   the likelihood needs F from w ~ 2e-4 to w ~ 250 (M_Lz = 0.1-2000 Msun over 20-1024 Hz)
  Sec. III    M_Lz ~ c^3/(8 pi G f) ~ 8e3 Msun (f / 1 Hz)^-1
              each band starts at w ~ 0.2-4 and ends at w ~ 20-250 (all nine sources)
              LISA: the band of the lightest binary extends to w = 250, those of the heavier ones end at w ~ 20-40
              LIGO: unlensed SNR from 6 (BNS) to 107 (60+60 Msun)
              LIGO: the bands of the two heaviest binaries end at w ~ 30, those of the three lighter ones at w ~ 50

w = 8 pi G M_Lz f / c^3 with the paired lens mass of each source. The band is the analyzed frequency array of
data/fisher_waveforms.npz (`<det>_<source>_f`, the same band as the Fisher matrices of data/fisher_covariances.npz).
The unlensed SNR is rho^2 = 4 int |h_0|^2 / S_n df = int (h_c / sqrt(f S_n))^2 d ln f with h_c = 2 f |h_0| from the
same file and the Fisher LIGO PSD (infer_with_fiona.fisher.ligo_o4_psd). As a check, the lensed SNR computed the same way
with |F| must reproduce the shipped `<det>_<source>_snr` of data/fisher_covariances.npz.

Approximate values ("w ~ 30") are checked by rounding to one significant digit, or, where the paper groups several
sources under one value, by the stated interval (printed next to each check).

Inputs (committed): data/fisher_waveforms.npz, data/fisher_covariances.npz
  python paper/paper1/numbers_fisher_bands.py
"""
import numpy as np

from infer_with_fiona import paths
from infer_with_fiona.fisher import ligo_o4_psd
from infer_with_fiona.fisher.utils import G_over_c3_Msun

LISA = ['SMBHB_1e4', 'SMBHB_1e5', 'SMBHB_1e6', 'SMBHB_1e7']        # the paper leaves out 10^8+10^8
LIGO = ['BNS', 'NSBH', 'BBH_10', 'BBH_30', 'BBH_60']
SOURCES = [('LISA', s) for s in LISA] + [('LIGO', s) for s in LIGO]
_trapz = getattr(np, 'trapezoid', None) or np.trapz
W_OF = 8 * np.pi * G_over_c3_Msun                                   # w = W_OF * M_Lz[Msun] * f[Hz]
PAPER = dict(w_prior=(2e-4, 250), mlz_coeff=8e3, w_start=(0.2, 4), w_end=(20, 250), lisa_lightest_end=250,
             lisa_heavier_end=(20, 40), ligo_snr_unlensed=(6, 107), ligo_heavy_end=30, ligo_light_end=50)


def sig1(x):
    """x rounded to one significant digit."""
    return float(f'{x:.0e}')


def make(verbose=True):
    """Compute and print the numbers. Returns (bands, summary, ok)."""
    wf = np.load(paths.DATA_DIR / 'fisher_waveforms.npz')
    cv = np.load(paths.FISHER_COVARIANCES)
    bands = {}
    for det, s in SOURCES:
        k = f'{det}_{s}'
        f, hc, aF, mlz = wf[f'{k}_f'], wf[f'{k}_hc'], wf[f'{k}_absF'], float(wf[f'{k}_mlz'])
        assert np.isclose(mlz, float(cv[f'{k}_mlz']), rtol=1e-12)
        w = W_OF * mlz * f
        row = dict(mlz=mlz, w0=float(w[0]), w1=float(w[-1]))
        if det == 'LIGO':
            hn2 = f * ligo_o4_psd(f)
            lnf = np.log(f)
            row['snr_unlensed'] = float(np.sqrt(_trapz(hc ** 2 / hn2, lnf)))
            row['snr_lensed'] = float(np.sqrt(_trapz((hc * aF) ** 2 / hn2, lnf)))
            row['snr_lensed_shipped'] = float(cv[f'{k}_snr'])
        bands[k] = row
    w0 = [b['w0'] for b in bands.values()]
    w1 = [b['w1'] for b in bands.values()]
    lisa_end = [bands[f'LISA_{s}']['w1'] for s in LISA]
    ligo_end = [bands[f'LIGO_{s}']['w1'] for s in LIGO]
    snr_u = [bands[f'LIGO_{s}']['snr_unlensed'] for s in LIGO]
    summ = dict(w_prior=(W_OF * 0.1 * 20.0, W_OF * 2000.0 * 1024.0), mlz_coeff=1 / W_OF,
                w_start=(min(w0), max(w0)), w_end=(min(w1), max(w1)), lisa_lightest_end=lisa_end[0],
                lisa_heavier_end=(min(lisa_end[1:]), max(lisa_end[1:])), ligo_snr_unlensed=(snr_u[0], snr_u[-1]),
                ligo_heavy_end=ligo_end[3:], ligo_light_end=ligo_end[:3])
    lensed_ok = all(np.isclose(bands[f'LIGO_{s}']['snr_lensed'], bands[f'LIGO_{s}']['snr_lensed_shipped'], rtol=2e-3)
                    for s in LIGO)
    checks = {
        'w range of the prior, 2e-4 to 250 (1 digit; 250 as 2.5e2)':
            sig1(summ['w_prior'][0]) == 2e-4 and round(summ['w_prior'][1], -1) == 250,
        'M_Lz ~ 8e3 Msun (f/1 Hz)^-1': sig1(summ['mlz_coeff']) == PAPER['mlz_coeff'],
        'bands start at w ~ 0.2-4': (sig1(summ['w_start'][0]), sig1(summ['w_start'][1])) == PAPER['w_start'],
        'bands end at w ~ 20-250': (sig1(summ['w_end'][0]), round(summ['w_end'][1])) == PAPER['w_end'],
        'LISA lightest binary band extends to w = 250': round(summ['lisa_lightest_end']) == 250,
        'LISA heavier binaries end at w ~ 20-40':
            (sig1(summ['lisa_heavier_end'][0]), sig1(summ['lisa_heavier_end'][1])) == PAPER['lisa_heavier_end'],
        'LIGO unlensed SNR 6 to 107':
            (round(summ['ligo_snr_unlensed'][0]), round(summ['ligo_snr_unlensed'][1])) == PAPER['ligo_snr_unlensed'],
        'LIGO two heaviest end at w ~ 30 (both in [20, 35))': all(20 <= x < 35 for x in summ['ligo_heavy_end']),
        'LIGO three lighter end at w ~ 50 (all in [40, 60))': all(40 <= x < 60 for x in summ['ligo_light_end']),
        'lensed LIGO SNR from |F| reproduces fisher_covariances.npz (0.2%)': lensed_ok,
    }
    if verbose:
        print(f'w of the prior: {summ["w_prior"][0]:.3g} (0.1 Msun, 20 Hz) to {summ["w_prior"][1]:.4g} '
              f'(2000 Msun, 1024 Hz)  (paper: ~2e-4 to ~250)')
        print(f'c^3 / (8 pi G Msun) = {summ["mlz_coeff"]:.4g} s^-1  (paper: ~8e3 Msun (f/1 Hz)^-1)')
        print(' source              M_Lz [Msun]   w start   w end    SNR unlensed / lensed (shipped lensed)')
        for k, b in bands.items():
            snr = (f'   {b["snr_unlensed"]:7.2f} / {b["snr_lensed"]:7.2f} ({b["snr_lensed_shipped"]:.2f})'
                   if 'snr_unlensed' in b else '')
            print(f' {k:18s} {b["mlz"]:11.4g}   {b["w0"]:7.3g}   {b["w1"]:6.4g}{snr}')
        print(f'bands start at w = {summ["w_start"][0]:.3g}-{summ["w_start"][1]:.3g} and end at '
              f'w = {summ["w_end"][0]:.3g}-{summ["w_end"][1]:.4g}  (paper: ~0.2-4 and ~20-250)')
        print(f'LISA: lightest ends at w = {summ["lisa_lightest_end"]:.4g} (paper: 250), heavier at '
              f'{", ".join(f"{x:.3g}" for x in lisa_end[1:])} (paper: ~20-40)')
        print(f'LIGO: unlensed SNR {summ["ligo_snr_unlensed"][0]:.2f} (BNS) to {summ["ligo_snr_unlensed"][1]:.2f} '
              f'(60+60)  (paper: 6 to 107)')
        print(f'LIGO: bands end at w = {", ".join(f"{x:.3g}" for x in ligo_end)} for BNS, NSBH, 10+10, 30+30, 60+60 '
              f'(paper: ~50 for the three lighter, ~30 for the two heaviest)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return bands, summ, all(checks.values())


if __name__ == '__main__':
    _, _, ok = make()
    print('all match paper:', ok)
