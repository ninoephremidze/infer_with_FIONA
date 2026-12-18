"""Paper I, Sec. IV C (pipeline validation against glworia): agreement of the two pipelines over all sampled
parameters, and the offsets of the source parameters from the injection.

Quoted numbers checked here:
  "Across all 14 sampled parameters, the posterior medians differ by at most 0.06 sigma, and the posterior standard
   deviations agree to within 4%. The one exception is x_c in the strongly lensed case, ... 14% wider for glworia."
  "In the strongly lensed case, M_Lz, y, and x_c are recovered within 0.80 sigma, 0.35 sigma, and 0.34 sigma of the
   truth, and the source parameters within 2.1 sigma. The largest offsets, in the phase and the chirp mass, are the
   same in both pipelines."

Definitions (as in DMI/0-fiona_vs_glworia_benchmarks.ipynb, cells 23 and 31, where these numbers were first computed):
M_Lz is taken as log10 M_Lz. Median offset between the pipelines: (med_FIONA - med_glworia) / sigma with
sigma = sqrt((sigma_F^2 + sigma_G^2) / 2), sigma = posterior standard deviation. Width ratio: sigma_G / sigma_F.
Offset from the truth ("bias"): (median - truth) / sigma of that pipeline. The truth is the injection shared by all
runs (infer_with_fiona.posteriors.INJECTION, the sky position in the detector-frame zenith and azimuth). The arrival
time t_H1 has no stored truth and is left out of the offsets (it is included in the pipeline comparison). "Source
parameters" are the 10 remaining non-lens parameters (chirp mass, mass ratio, spins, distance, inclination,
polarization, phase, zenith, azimuth).

The width check is reported but does NOT reproduce the paper's "4%": with the standard deviation, the largest
width offset other than x_c (strong) is 6.5% (log10 M_Lz, strong case) and 5.8% for a_1 (strong). The 68% interval
width gives larger offsets still. The origin notebook (cell 31) states "within 4%" while its own table shows 1.06.

Inputs (committed): results/posteriors/fiona/CIS_glworia_repro_mlz100_*_wtabv4lal_0.npz and
results/posteriors/glworia/MLz_100.0_dL_500.0_y_*_lal_loguniform.npz (the four benchmarks).
  python paper/paper1/numbers_glworia_offsets.py
"""
import numpy as np

from infer_with_fiona import posteriors as P

CASES = {'strong, y = 0.3': (0.3, 0.02), 'weak, y = 1': (1.0, 0.2), 'weak, y = 2': (2.0, 0.2),
         'weak, y = 3': (3.0, 0.2)}
SOURCE = [k for k in P.GW_PARAMS + ['zenith', 'azimuth']]              # parameters with a truth, lens excluded
PAPER = dict(dmed_max=0.06, width_max=0.04, xc_strong_wider=0.14, lens_strong=(0.80, 0.35, 0.34),
             source_max=2.1, largest=('phase', 'chirp_mass'))


def _col(post, k):
    return np.log10(post[k]) if k == 'MLz' else np.asarray(post[k], float)


def _truth(k, y, xc):
    lens = dict(MLz=np.log10(P.INJECTION['MLz']), y=y, lp=xc)
    return lens[k] if k in lens else float(P.INJECTION[k])


def make(verbose=True):
    """Compute and print the numbers. Returns (rows, summary, ok)."""
    rows = []
    for case, (y, xc) in CASES.items():
        a, _ = P.load_fiona(P.fiona_label('CIS', y, xc))
        b, _ = P.load_glworia(P.glworia_name(y, xc))
        for k in P.search_order('CIS'):
            f, g = _col(a, k), _col(b, k)
            sf, sg = f.std(), g.std()
            sig = np.sqrt((sf ** 2 + sg ** 2) / 2)
            w68 = lambda x: np.diff(np.percentile(x, [15.865, 84.135]))[0]
            r = dict(case=case, param=k, dmed=(np.median(f) - np.median(g)) / sig, width=sg / sf,
                     width68=w68(g) / w68(f))
            if k in SOURCE or k in ('MLz', 'y', 'lp'):
                t = _truth(k, y, xc)
                r.update(bias_F=(np.median(f) - t) / sf, bias_G=(np.median(g) - t) / sg)
            rows.append(r)
    strong = [r for r in rows if r['case'].startswith('strong')]
    src = [r for r in strong if r['param'] in SOURCE]
    order = sorted(src, key=lambda r: -abs(r['bias_F']))
    order_g = sorted(src, key=lambda r: -abs(r['bias_G']))
    not_xc = [r for r in rows if not (r['case'].startswith('strong') and r['param'] == 'lp')]
    worst_w = max(not_xc, key=lambda r: abs(r['width'] - 1))
    worst_w_nomlz = max([r for r in not_xc if r['param'] != 'MLz'], key=lambda r: abs(r['width'] - 1))
    xc_s = next(r for r in strong if r['param'] == 'lp')
    lens = {k: next(r for r in strong if r['param'] == k)['bias_F'] for k in ('MLz', 'y', 'lp')}
    summ = dict(dmed_max=max(abs(r['dmed']) for r in rows), width_max=abs(worst_w['width'] - 1),
                width_worst=(worst_w['case'], worst_w['param']), width_max_no_mlz=abs(worst_w_nomlz['width'] - 1),
                width_worst_no_mlz=(worst_w_nomlz['case'], worst_w_nomlz['param']),
                width68_max=max(abs(r['width68'] - 1) for r in not_xc), xc_strong_wider=xc_s['width'] - 1,
                lens_strong=tuple(lens[k] for k in ('MLz', 'y', 'lp')),
                source_max_F=max(abs(r['bias_F']) for r in src), source_max_G=max(abs(r['bias_G']) for r in src),
                largest_F=tuple(r['param'] for r in order[:2]), largest_G=tuple(r['param'] for r in order_g[:2]),
                source_max_all_cases=max(max(abs(r['bias_F']), abs(r['bias_G'])) for r in rows
                                         if r['param'] in SOURCE))
    checks = {
        'medians differ by at most 0.06 sigma': round(summ['dmed_max'], 2) <= PAPER['dmed_max'],
        'standard deviations agree within 4% (except x_c strong)': round(summ['width_max'], 2) <= PAPER['width_max'],
        'x_c (strong) 14% wider for glworia': round(summ['xc_strong_wider'], 2) == PAPER['xc_strong_wider'],
        'strong case M_Lz, y, x_c within 0.80, 0.35, 0.34 sigma':
            tuple(round(abs(v), 2) for v in summ['lens_strong']) == PAPER['lens_strong'],
        'strong case source parameters within 2.1 sigma (both pipelines)':
            round(max(summ['source_max_F'], summ['source_max_G']), 1) <= PAPER['source_max'],
        'largest offsets in phase and chirp mass, same in both pipelines':
            set(summ['largest_F']) == set(PAPER['largest']) == set(summ['largest_G']),
    }
    if verbose:
        print('strongly lensed case (x_c = 0.02, y = 0.3): (median - truth) / sigma')
        print(f'  {"parameter":20s}  FIONA    glworia')
        for r in sorted(src, key=lambda r: -abs(r['bias_F'])):
            print(f'  {r["param"]:20s} {r["bias_F"]:+6.3f}   {r["bias_G"]:+6.3f}')
        print(f'  lens: log10 M_Lz {lens["MLz"]:+.3f}, y {lens["y"]:+.3f}, x_c {lens["lp"]:+.3f} '
              f'(paper: 0.80, 0.35, 0.34)')
        print(f'source parameters within {summ["source_max_F"]:.3f} sigma (FIONA) and {summ["source_max_G"]:.3f} '
              f'sigma (glworia), largest: {", ".join(summ["largest_F"])} / {", ".join(summ["largest_G"])} '
              f'(paper: 2.1 sigma, phase and chirp mass)')
        print(f'  (all four cases: largest source-parameter offset {summ["source_max_all_cases"]:.3f} sigma)')
        print(f'largest |median difference| over 4 cases x 14 parameters: {summ["dmed_max"]:.3f} sigma (paper: 0.06)')
        print(f'x_c (strong): sigma_G / sigma_F = {1 + summ["xc_strong_wider"]:.3f} (paper: 14% wider)')
        print(f'largest width offset otherwise: {summ["width_max"]:.1%} ({", ".join(summ["width_worst"])}); '
              f'without M_Lz {summ["width_max_no_mlz"]:.1%} ({", ".join(summ["width_worst_no_mlz"])}); '
              f'68% interval widths {summ["width68_max"]:.1%}  (paper: within 4%)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return rows, summ, all(checks.values())


if __name__ == '__main__':
    _, _, ok = make()
    print('all match paper:', ok)
