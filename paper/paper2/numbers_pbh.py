"""Paper II, Section sec:pbh (and the PBH numbers of the Abstract, Discussion and Conclusions): every number quoted
for primordial black holes, computed from committed data and checked against the tex.

1. Redshift factor: M_PBH = M_Lz / (1 + z_L) differs from M_Lz by less than z_S = 0.108 (< 11%).
2. Benchmark posteriors (PBH mass scan): 2 sigma (2.275-97.725 percentile) intervals of M_Lz at the injected
   M_Lz = 100 and 1000 Msun.
3. Detection threshold Delta chi^2 = 11.8 (3 sigma, likelihood-ratio test with 2 parameters) and ln 20 ~ 3.
4. Benchmark-like events, f_PBH < 0.04-0.14 for 1e4 events: the band of the earlier version of this paragraph,
   f < 3 / (N tau1) for N = 1e4 copies of the LIGO benchmark (data/pbh_detectability_LIGO.npz,
   scripts/10_pbh_population/tau_pbh.py), with the detection threshold bracketed by the PBH mass scan at y = 0.3
   (Delta chi^2 at M_Lz = 10, not recovered, and at 30 Msun, recovered), strongest bound of each band edge for
   M_PBH >= 100 Msun. The same bound at the paper's current threshold, Delta chi^2 = 11.8, is printed too.
5. Populations: mean tau1 per GWTC event above 1e3 Msun and the ~1/tau1 events per f_PBH a detection needs, mean
   tau1 per LISA event where the bound levels off (M_PBH = 1e6 Msun), from data/paper/pbh/pbh_pop_tau_mean.npz
   (scripts/10_pbh_population/pbh_tau_mean.py). Exact-Poisson bounds (data/paper/populations/pbh_pop_exact.npz,
   as notebook 08): GWTC f < 1 from 2e2 and < 0.5 above 1e3 Msun, O4 no bound, A+ < 0.08, LISA strongest bound over
   1e6-1e10 Msun, and the ratio of the popIII and Q3_nod bounds (Discussion, factor ~30).
6. Comparison with Carr et al. 2026 (data/external_bounds/PBHconstraints, fetched by fetch_pbhconstraints.sh): the
   M_PBH ranges where the Q3_nod bound is below the strongest compiled bound, the largest factor in each, and the
   upper mass ends of the accretion (acc) and Segue 1 tables. The strongest bound is rebuilt from the tables as in
   scripts/10_pbh_population/pbh_pop_exact.py and checked against the shipped 'lit' array.
7. Qualitative LISA statements: y_max of the loudest events (tens of Einstein radii) and f tau1 of the loudest
   popIII events at the bound (approaches unity).

  python paper/paper2/numbers_pbh.py
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from infer_with_fiona import paths
from _posteriors import load

POPS = paths.DATA_DIR / 'paper' / 'populations'
PBH = paths.DATA_DIR / 'paper' / 'pbh'
C26 = Path(os.environ.get('PBHCONSTRAINTS_DIR', str(paths.DATA_DIR / 'external_bounds' / 'PBHconstraints')))
LISA = ['LISA popIII (Klein+16 catalog), 4 yr', 'LISA Q3_d (Klein+16 catalog), 4 yr',
        'LISA Q3_nod (Klein+16 catalog), 4 yr']


def _tau_pbh():
    p = paths.REPO_ROOT / 'scripts' / '10_pbh_population' / 'tau_pbh.py'
    spec = importlib.util.spec_from_file_location('tau_pbh', p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def r(x, nd=1):
    """x rounded to nd significant digits."""
    return float(f'{x:.{nd - 1}e}')


def lit_envelope(MP):
    """Strongest Carr et al. 2026 bound at each M_PBH (as pbh_pop_exact.py) and the upper mass end of each table."""
    lit, ends = np.full_like(MP, np.inf), {}
    for fn in sorted(C26.glob('*.dat')):
        b = np.loadtxt(fn); b = b[np.argsort(b[:, 0])]
        ends[fn.stem] = 10 ** b[:, 0].max()
        if 'hint' in fn.stem.lower() or fn.stem in ('OGLEhc',) or b[:, 0].max() < -1:
            continue
        lit = np.minimum(lit, 10 ** np.interp(np.log10(MP), b[:, 0], b[:, 1], left=np.inf, right=np.inf))
    return lit, ends


def segments(mask):
    """Index ranges [i0, i1] of the runs of True in mask."""
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


def make(verbose=True):
    """Compute and print the numbers. Returns (values, checks): a dict of the computed values and a dict
    label -> matches paper (bool)."""
    v, c = {}, {}
    T = _tau_pbh()
    det = np.load(paths.DATA_DIR / 'pbh_detectability_LIGO.npz')
    DM, DY, DX2, zS = det['M_Lz'], det['y'], det['dchi2'], float(det['z_s'])

    # 1. redshift factor
    v['z_S'] = zS
    c['redshift factor < 11%'] = round(zS, 3) == 0.108 and zS < 0.11

    # 2. benchmark posteriors
    for m, ref in ((100, (41, 128)), (1000, (723, 1154))):
        s, _ = load('PBH', mlz=m)
        q = np.percentile(np.asarray(s['MLz']), [2.275, 97.725])
        v[f'MLz{m}_2sigma'] = q
        c[f'M_Lz = {m}: 2 sigma [{ref[0]}-{ref[1]}]'] = tuple(int(round(x)) for x in q) == ref

    # 3. threshold
    thr = chi2.isf(2 * norm.sf(3), 2)
    v['thr'], v['ln20'] = thr, np.log(20)
    c['Delta chi^2 = 11.8'] = round(thr, 1) == 11.8
    c['ln 20 ~ 3'] = round(np.log(20)) == 3

    # 4. benchmark-like events, N = 1e4
    def dchi2_at(mlz, y):
        row = [np.interp(np.log(y), np.log(DY), np.log(DX2[i])) for i in range(len(DM))]
        return float(np.exp(np.interp(np.log(mlz), np.log(DM), row)))

    MPb = np.geomspace(3.0, DM[-1] / (1 + zS), 60)
    sel = MPb >= 100

    def fbench(t_):
        ym, _ = T.y_max(DY, DX2, t_)
        tau = T.tau1(MPb, DM, ym, zS)
        with np.errstate(divide='ignore'):
            return np.where(tau > 0, 3 / (1e4 * tau), np.inf)

    band = (dchi2_at(10.0, 0.3), dchi2_at(30.0, 0.3))
    v['bench_thr'] = band
    v['bench_f'] = (fbench(band[0])[sel].min(), fbench(band[1])[sel].min())
    f_now = fbench(thr)[sel]
    v['bench_f_thr11.8'] = (f_now.min(), f_now.max())
    c['benchmark-like, 1e4 events: f < 0.04-0.14'] = (r(v['bench_f'][0]), round(v['bench_f'][1], 2)) == (0.04, 0.14)

    # 5. populations
    S = np.load(PBH / 'pbh_pop_tau_mean.npz')
    MP, LAB, TM = S['MP'], list(S['labels']), S['tau_mean']
    E = np.load(POPS / 'pbh_pop_exact.npz')
    assert np.allclose(E['MP'], MP) and list(E['labels']) == LAB
    F = dict(zip(LAB, E['fexact']))
    g = LAB.index('LIGO GWTC observed')
    t_gwtc = TM[g][MP >= 1e3]
    v['GWTC tau1 mean >=1e3'] = (t_gwtc.min(), t_gwtc.max())
    c['GWTC mean tau1 ~ 0.02 above 1e3'] = r(t_gwtc.min()) == r(t_gwtc.max()) == 0.02
    c['detection needs ~ 40 / f_PBH events'] = r(1 / t_gwtc.min()) == r(1 / t_gwtc.max()) == 40
    fg = F['LIGO GWTC observed']
    v['GWTC f<1 from'] = MP[np.argmax(fg < 1)]
    c['GWTC f < 1 from 2e2'] = r(v['GWTC f<1 from']) == 2e2 and np.all(fg[MP >= v['GWTC f<1 from']] < 1)
    v['GWTC f >=1e3'] = fg[MP >= 1e3].max()
    c['GWTC f < 0.5 above 1e3 (also Abstract, Conclusions)'] = r(v['GWTC f >=1e3']) == 0.5
    v['O4 f min'] = F['LIGO O4 forecast, 1 yr'].min()
    c['O4: no bound'] = v['O4 f min'] > 1
    v['A+ f min'] = F['LIGO A+ forecast, 1 yr'].min()
    c['A+ f < 0.08 (also Conclusions)'] = r(v['A+ f min']) == 0.08
    hi = (MP >= 1e6) & (MP <= 1e10)
    v['LISA f'] = [F[k][hi].min() for k in LISA]
    c['LISA levels off at 5e-3, 1e-3, 1.4e-4'] = [r(v['LISA f'][0]), r(v['LISA f'][1]), r(v['LISA f'][2], 2)] == \
        [5e-3, 1e-3, 1.4e-4]
    c['LISA f <~ 1.4e-4 to 5e-3 (Abstract, Conclusions)'] = (r(min(v['LISA f']), 2), r(max(v['LISA f']))) == \
        (1.4e-4, 5e-3)
    with np.errstate(divide='ignore'):       # tau1 = 0 at the lowest masses
        v['LISA tau1 mean 1e6'] = [float(np.exp(np.interp(np.log(1e6), np.log(MP), np.log(TM[LAB.index(k)]))))
                                   for k in LISA]
    v['LISA tau1 mean 1e6-1e10'] = [(TM[LAB.index(k)][hi].min(), TM[LAB.index(k)][hi].max()) for k in LISA]
    t3 = v['LISA tau1 mean 1e6']
    c['LISA mean tau1 per event 3, 100, 45 (at 1e6)'] = [round(t3[0]), r(t3[1]), round(t3[2])] == [3, 100, 45]
    v['popIII/Q3_nod'] = v['LISA f'][0] / v['LISA f'][2]
    c['f_PBH limits differ by ~30 (Discussion)'] = r(v['popIII/Q3_nod']) == 30

    # 6. Carr et al. 2026
    if not (C26 / 'MACHO.dat').exists():
        raise SystemExit(f'{C26}: Carr et al. 2026 tables missing, run: bash data/external_bounds/fetch_pbhconstraints.sh')
    lit, ends = lit_envelope(MP)
    v['lit identical to shipped'] = bool(np.array_equal(lit, E['lit']))
    fq = F['LISA Q3_nod (Klein+16 catalog), 4 yr']
    ratio = lit / fq
    segs = segments((ratio > 1) & (fq < 1))
    v['Carr segments'] = [(MP[a], MP[b], ratio[a:b + 1].max()) for a, b in segs]
    ref = [((1.3e5, 2), (4e6, 1), 8), ((4e8, 1), (4e9, 1), 4)]        # (value, significant digits as written)
    c['Q3_nod beats Carr+26 at 1.3e5-4e6 and 4e8-4e9, by up to 8 and 4 (also Conclusions)'] = (
        len(segs) == 2 and v['lit identical to shipped'] and
        all(r(m0, a[1]) == a[0] and r(m1, b[1]) == b[0] and round(x) == k
            for (m0, m1, x), (a, b, k) in zip(v['Carr segments'], ref)))
    v['acc end'], v['Segue1 end'] = ends['acc'], ends['Segue1']
    c['accretion and Segue 1 not computed above 2e4 and 1e5'] = (r(ends['acc']), r(ends['Segue1'])) == (2e4, 1e5)

    # 7. qualitative LISA statements
    v['ymb_max'] = [float(S['ymb_max'][LAB.index(k)]) for k in LISA]
    v['ft_max'] = [float(S['ft_max'][LAB.index(k)]) for k in LISA]
    c['LISA: tens of Einstein radii for the loudest events'] = 10 <= max(v['ymb_max']) < 100
    c['loudest popIII events at the bound: f tau1 approaches unity'] = 0.3 <= v['ft_max'][0] <= 3

    if verbose:
        print(f'1. z_S = {zS:.4f}: M_Lz/M_PBH - 1 = z_L < {100 * zS:.1f}% (paper: < 11%)')
        for m in (100, 1000):
            q = v[f'MLz{m}_2sigma']
            print(f'2. PBH M_Lz = {m}: 2 sigma [{q[0]:.1f}-{q[1]:.1f}] Msun')
        print(f'3. Delta chi^2 (3 sigma, k = 2) = {thr:.3f} (paper 11.8), ln 20 = {np.log(20):.3f} (paper ~3)')
        print(f'4. benchmark, N = 1e4, M_PBH >= 100: threshold Delta chi^2 {band[0]:.3g} (M_Lz 10) to {band[1]:.3g} '
              f'(M_Lz 30): f < {v["bench_f"][0]:.3g}-{v["bench_f"][1]:.3g} (paper 0.04-0.14). At Delta chi^2 = '
              f'{thr:.1f}: f < {f_now.min():.3g}-{f_now.max():.3g}')
        print(f'5. GWTC mean tau1 above 1e3 Msun {t_gwtc.min():.3g}-{t_gwtc.max():.3g} (paper 0.02), 1/tau1 = '
              f'{1 / t_gwtc.max():.1f}-{1 / t_gwtc.min():.1f} (paper ~40/f_PBH)')
        print(f'   GWTC f < 1 from M_PBH = {v["GWTC f<1 from"]:.3g} (paper 2e2), max f above 1e3 {v["GWTC f >=1e3"]:.3g} '
              f'(paper 0.5), O4 strongest {v["O4 f min"]:.3g} (paper: no bound), A+ strongest {v["A+ f min"]:.3g} '
              f'(paper 0.08)')
        for k, f, t1, (a, b), y, ft in zip(LISA, v['LISA f'], t3, v['LISA tau1 mean 1e6-1e10'], v['ymb_max'],
                                           v['ft_max']):
            print(f'   {k:38s} f < {f:.2g} over 1e6-1e10, mean tau1 at 1e6 {t1:.3g} (1e6-1e10: {a:.3g}-{b:.3g}), '
                  f'loudest y_max {y:.3g}, max f tau1 at the bound {ft:.2g}')
        print('   paper: f < 5e-3, 1e-3, 1.4e-4, mean tau1 3, 100, 45, popIII/Q3_nod = '
              f'{v["popIII/Q3_nod"]:.1f} (paper ~30)')
        print(f'6. strongest Carr+26 bound rebuilt from the tables, identical to pbh_pop_exact.npz["lit"]: '
              f'{v["lit identical to shipped"]}')
        for m0, m1, x in v['Carr segments']:
            print(f'   Q3_nod below all Carr+26 bounds at M_PBH = {m0:.2g}-{m1:.2g} Msun, by up to a factor {x:.2f}')
        print(f'   (paper: 1.3e5-4e6 and 4e8-4e9, factors 8 and 4); accretion table ends at {ends["acc"]:.3g}, '
              f'Segue 1 at {ends["Segue1"]:.3g} Msun (paper: 2e4, 1e5)')
        for name, ok in c.items():
            print(f'  {name}: matches paper: {ok}')
    return v, c


if __name__ == '__main__':
    _, checks = make()
    print('all match paper:', all(checks.values()))
