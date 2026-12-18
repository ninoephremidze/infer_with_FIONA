"""Paper II, Sections sec:mass_scans and sec:ula: the numbers of the LIGO soliton-lens inference and of the soliton
model that no figure or table prints.

  C8   "at 1000 Msun ... gives a 95% upper limit of r_s < 0.65" (95th percentile of r_s, M_Lz = 1000, r_s = 0.5).
  C9   "the same inference with a second noise realization gives a weaker maximum at r_s ~ 0.4, while the upper limit
       barely shifts" (seed 5678 instead of 1234, shipped by scripts/9_ula/ship_seedcheck.py). The maximum is that of
       the reflected Gaussian KDE of r_s used by ula_soliton_ma_density.py (bandwidth 0.04 on [0.01, 1]).
  F1   the coefficient 1.03e-17 eV of Eq. ma_soliton: m_a at M_Lz = 1000 Msun, r_s = 0.5, d_eff = 0.1 Gpc, z_L = 0,
       without the factor 1 - (1 + r_s^-2)^-6.5 (Eqs. msol, msol_lens, M_sol r_c = 2.2e8 Msun kpc m22^-2).
  F2   "the envelope alone is always subcritical, with a mean convergence below 0.13 for M200 up to 1e10 Msun, and
       whenever the halo lenses strongly, the soliton accounts for 94-99% of the mass within the Einstein radius"
       (data/paper/cdm_ula/soliton_dominance.json from scripts/9_ula/soliton_dominance.py).
  F3   the injected soliton in a cored NFW envelope (Laroche et al. 2022, infer_with_fiona.uldm_halo): "m_a ~ 1e-17 eV,
       M200 ~ 4e8 Msun, for which the soliton holds ~98% of the mass within the Einstein radius".
  F4   "Fitting it with the soliton-only model recovers M_Lz, y, and r_s to within 0.1 sigma of the soliton-only
       injection" ((median_injULANFW - median_ULA) / std_ULA, M_Lz in log10), and "ln B = -0.6" between the fits with
       and without the envelope.
  F10  "A likelihood-ratio test ... gives a similar m_a > 9.9e-18 eV at the median lens mass and redshift, and the
       unknown lens redshift shifts it by about +-12%". Port of DMI/0-ula_resolvable_pe.ipynb cell 14: the r_s
       likelihood is the reflected KDE of the posterior (flat prior), its 95% limit is where L/L_max = exp(-3.84/2)
       above the peak, mapped to m_a with 4000 posterior M_Lz draws and z_L drawn from P(z_L): the median gives the
       limit, the 16th and 84th percentiles the z_L shift (mean of the two relative shifts).
  F11  "Inferences with an injected r_s = 0.1 and 0.3 at the same lens mass ... give m_a > 9.1e-18 eV" (Bayesian 95%
       lower limit, the conversion of ula_soliton_ma_density.py, on the r_s = 0.1 and 0.3 posteriors).

Conversion (M_Lz, r_s, z_L) -> m_a and P(z_L): ula_soliton_ma_density.py (imported), with the same random sequence
(default_rng(11): 4000 KDE draws, then the per-sample z_L of the Bayesian limit).

Inputs (committed): results/posteriors/fiona/ULA_..._mlz1000_rs{0.1,0.3,0.5}_..._0.npz, ..._rs0.5_..._seed5678_0.npz,
..._rs0.5_..._injULANFW_0.npz, ULANFW_..._mlz1000_rs0.5_..._0.npz, data/paper/cdm_ula/soliton_dominance.json.
  python paper/paper2/numbers_ula_soliton.py          (about 20 s, F3 solves for the halo)
"""
import json

import numpy as np

from infer_with_fiona import paths, posteriors as P
from infer_with_fiona.fisher.utils import G_SI, M_sun_kg, Mpc_m, c_SI
import ula_soliton_ma_density as S
from _posteriors import label, load

LO, HI, BW = 0.01, 1.0, 0.04                      # r_s prior range and KDE bandwidth (ula_soliton_ma_density.py)
THR = np.exp(-3.84 / 2)                           # 95% one-parameter likelihood-ratio threshold
SEED2 = label('ULA', 0.5, mlz=1000)[:-2] + '_seed5678_0'      # second noise realization (scripts/9_ula/ship_seedcheck.py)
trapz = getattr(np, 'trapezoid', None) or np.trapz
# values in paper2_dm_constraints.tex, for the checks below
PAPER = dict(rs95=0.65, seed_peak=0.4, coef=1.03e-17, env_kbar=0.13, f_sol=(94, 99), inj_ma=1e-17, inj_M200=4e8,
             inj_fsol=98, refit=0.1, lnB=-0.6, lrt=9.9e-18, lrt_zl=12, rs01_03=9.1e-18)


def kde(x):
    r = np.linspace(LO, HI, 400)
    k = sum(np.exp(-0.5 * ((r[:, None] - xx[None, :]) / BW) ** 2).sum(1) for xx in (x, 2 * LO - x, 2 * HI - x))
    return r, k / k.max()


def limits(s):
    """(likelihood-ratio limit, its z_L 16-84% range, Bayesian 95% lower limit, r_s at the LRT threshold) [eV]."""
    x = s['lp']
    rng = np.random.default_rng(11)
    r, Lr = kde(x)
    i_pk = int(np.argmax(Lr))
    j = i_pk + int(np.argmax(Lr[i_pk:] < THR))
    r_lim = np.interp(THR, [Lr[j], Lr[j - 1]], [r[j], r[j - 1]])
    idx = rng.integers(0, len(x), 4000); zl = S.draw_zl(len(idx), rng)
    lma = np.log10(S.m_a(s['MLz'][idx][None, :], r[:, None], zl[None, :]))
    q16, q50, q84 = np.percentile(lma, [16, 50, 84], axis=1)
    lrt = 10 ** np.interp(r_lim, r, q50)
    rng_zl = (10 ** np.interp(r_lim, r, q16), 10 ** np.interp(r_lim, r, q84))
    bayes = np.percentile(S.m_a(s['MLz'], x, S.draw_zl(len(x), rng)), 5)
    return lrt, rng_zl, bayes, r_lim


def coefficient():
    """m_a [eV] at M_Lz = 1000, r_s = 0.5, d_eff = 0.1 Gpc, z_L = 0, without 1 - (1 + r_s^-2)^-6.5."""
    xi0_kpc = np.sqrt(4 * G_SI * 1000 * M_sun_kg * 0.1e3 * Mpc_m / c_SI ** 2) / (Mpc_m / 1e3)
    rc = np.sqrt(0.091) * 0.5 * xi0_kpc
    return 1e-22 * np.sqrt(2.2e8 / (1000 * rc))


def make(verbose=True):
    """Compute and print the numbers. Returns (values, ok)."""
    out = lambda *a: print(*a) if verbose else None
    v = {}
    s5, _ = load('ULA', 0.5, mlz=1000)
    sB, _ = P.load_fiona(SEED2)
    # C8, C9
    v['rs95'], v['rs95_seed2'] = np.percentile(s5['lp'], 95), np.percentile(sB['lp'], 95)
    (r, L1), (_, L2) = kde(s5['lp']), kde(sB['lp'])
    v['peak'], v['peak_seed2'] = r[np.argmax(L1)], r[np.argmax(L2)]
    v['peak_dens'], v['peak_dens_seed2'] = 1 / trapz(L1, r), 1 / trapz(L2, r)   # peak of the normalized density
    out(f'r_s posterior, M_Lz = 1000, r_s = 0.5: 95% upper limit {v["rs95"]:.4f} (paper 0.65); second noise '
        f'realization (seed 5678): {v["rs95_seed2"]:.4f}')
    out(f'  KDE maximum at r_s = {v["peak"]:.3f} (density {v["peak_dens"]:.2f}), seed 5678 at r_s = '
        f'{v["peak_seed2"]:.3f} (density {v["peak_dens_seed2"]:.2f}) (paper: weaker maximum at ~0.4)')
    # F1
    v['coef'] = coefficient()
    out(f'coefficient of Eq. ma_soliton: {v["coef"]:.4g} eV (paper 1.03e-17)')
    # F2
    sd = json.load(open(paths.DATA_DIR / 'paper' / 'cdm_ula' / 'soliton_dominance.json'))
    for var in ('scratch', 'physical'):
        rows = sd[var]
        kb = max(x['kbar_env_max'] for x in rows)
        kb_1e16 = max(x['kbar_env_max'] for x in rows if x['m_a'] <= 3.2e-16)
        fs = [x['f_sol'] for x in rows if x['strong']]
        v[f'env_{var}'], v[f'fsol_{var}'] = kb, (min(fs), max(fs))
        out(f'soliton + NFW (rho_c {var}): envelope alone max mean convergence {kb:.3f} for M_vir <= 1e10 '
            f'({kb_1e16:.3f} for m_a <= 3e-16 eV), soliton share of M(<xi_E) {100 * min(fs):.1f}-{100 * max(fs):.1f}% '
            f'in {len(fs)} strong lenses of {len(rows)} (paper: below 0.13, 94-99%)')
    # F3
    from infer_with_fiona import uldm_halo as UH
    zl, zs = UH.ligo_redshifts()
    h = UH.halo_for_soliton(1000.0, 0.5, zl, zs)
    v['inj'] = (h['m_a'], h['M200'], h['f_sol_E'])
    out(f'ULANFW injection (M_Lz = 1000, r_s = 0.5, z_L = {zl:.3f}): m_a = {h["m_a"]:.3g} eV, M200 = {h["M200"]:.3g} '
        f'Msun, soliton share of M(<xi_E) {100 * h["f_sol_E"]:.1f}% (paper: ~1e-17 eV, ~4e8, ~98%)')
    # F4
    sI, iI = load('ULA', 0.5, mlz=1000, inj='injULANFW')
    sN, iN = load('ULANFW', 0.5, mlz=1000)
    tr = {'MLz': np.log10, 'y': lambda a: a, 'lp': lambda a: a}
    v['refit'] = {k: (np.median(f(sI[k])) - np.median(f(s5[k]))) / np.std(f(s5[k])) for k, f in tr.items()}
    v['lnB'] = iN['log_evidence'] - iI['log_evidence']
    out('soliton-only fit of the ULANFW injection vs the soliton-only injection: '
        + ', '.join(f'{k} {x:+.3f} sigma' for k, x in v['refit'].items()) + f' (paper: within 0.1); '
        f'ln B (with - without envelope) = {v["lnB"]:.2f} (paper -0.6)')
    # F10, F11
    lrt, zr, bayes, rl = limits(s5)
    v['lrt'], v['lrt_zl'] = lrt, 100 * 0.5 * ((lrt - zr[0]) + (zr[1] - lrt)) / lrt
    out(f'likelihood-ratio limit (M_Lz = 1000, r_s = 0.5): L/L_max = {THR:.3f} at r_s = {rl:.3f}, m_a > {lrt:.3e} eV, '
        f'z_L 68% range {zr[0]:.3e}-{zr[1]:.3e} ({100 * (zr[0] / lrt - 1):+.1f}%, {100 * (zr[1] / lrt - 1):+.1f}%, '
        f'mean {v["lrt_zl"]:.1f}%); Bayesian {bayes:.3e} (paper 9.9e-18, +-12%, 8.8e-18)')
    v['rs01_03'] = {}
    for rs in (0.1, 0.3):
        lrt_, _, bayes_, _ = limits(load('ULA', rs, mlz=1000)[0])
        v['rs01_03'][rs] = bayes_
        out(f'injected r_s = {rs}: Bayesian 95% lower limit m_a > {bayes_:.3e} eV, likelihood ratio {lrt_:.3e} eV '
            f'(paper: 9.1e-18)')

    checks = {
        'r_s < 0.65 (95%)': round(v['rs95'], 2) == PAPER['rs95'],
        'second realization: weaker maximum at r_s ~ 0.4': round(v['peak_seed2'], 1) == PAPER['seed_peak']
                                                           and v['peak_dens_seed2'] < v['peak_dens'],
        'second realization: upper limit barely shifts': abs(v['rs95_seed2'] - v['rs95']) <= 0.05,
        'coefficient 1.03e-17': float(f'{v["coef"]:.2e}') == PAPER['coef'],
        # strictly, 0.134 is not below 0.13 (it rounds to 0.13)
        'envelope mean convergence below 0.13': v['env_scratch'] < PAPER['env_kbar'],
        'soliton 94-99% within xi_E': tuple(round(100 * x) for x in v['fsol_scratch']) == PAPER['f_sol'],
        'ULANFW injection m_a ~ 1e-17': float(f'{v["inj"][0]:.0e}') == PAPER['inj_ma'],
        'ULANFW injection M200 ~ 4e8': float(f'{v["inj"][1]:.0e}') == PAPER['inj_M200'],
        'ULANFW injection soliton ~98%': round(100 * v['inj'][2]) == PAPER['inj_fsol'],
        'soliton-only fit within 0.1 sigma': all(abs(x) <= PAPER['refit'] for x in v['refit'].values()),
        'ln B = -0.6': round(v['lnB'], 1) == PAPER['lnB'],
        'likelihood-ratio limit 9.9e-18': float(f'{v["lrt"]:.1e}') == PAPER['lrt'],
        'z_L shifts it by about +-12%': round(v['lrt_zl']) == PAPER['lrt_zl'],
        # current posteriors give 9.0e-18 for both (the pre-fix value of 2026-10-23 was 9.19e-18 for r_s = 0.1)
        'r_s = 0.1 and 0.3 give m_a > 9.1e-18': all(float(f'{x:.1e}') == PAPER['rs01_03']
                                                     for x in v['rs01_03'].values()),
    }
    for name, ok in checks.items():
        out(f'  {name}: matches paper: {ok}')
    return v, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
