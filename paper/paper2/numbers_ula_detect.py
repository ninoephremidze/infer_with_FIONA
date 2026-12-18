"""Paper II, Section sec:ula: the numbers of the LISA soliton Fisher forecast and of the axion-halo detectability study
that Figs. ula_probes_lisa and ula_detect do not print.

  F13  "solitons are resolved from M_Lz ~ 4e5 Msun for the 1e4+1e4 and 1e5+1e5 binaries, 2e6 Msun for the 1e6+1e6
       binary, and 7e7 Msun for the 1e7+1e7 binary": smallest M_Lz of the Fisher grid with r_s > 2 sigma(r_s) at
       y = 0.3 for any r_s (the rule of ula_probes_lisa.py).
  F16  LIGO: "passes the 3 sigma threshold from M200 ~ 3e6 Msun for m_a = 1e-16 eV, 7e6 for 1e-17, 1e8 for 1e-18, and
       3e9 for 1e-19": the crossing of Delta chi^2 = 16.3 by the largest Delta chi^2 over 0.3 <= b/xi_0 <= 3 (the
       curve of Fig. ula_detect a), interpolated linearly in (ln M200, ln Delta chi^2) between the last undetected
       and the first detected grid node. The first detected node is also printed.
  F17  "For m_a = 1e-19-1e-17 eV it peaks at (1.6-4.6)e3 ... and levels off at ~1.3e3 for the heaviest halos, which
       are detected out to b_max ~ 2.0-2.4 xi_0" (heaviest halo: M200 = 3.2e10, the tau cut).
  F18  "at m_a = 1e-20 eV only halos of 3e10 Msun are detected, within 0.3 xi_0 of the line of sight ... at
       m_a = 1e-15 eV only halos above 3e9 Msun are detected, inside b = xi_0, and no halo is detected at 1e-14 eV".
  F22  LISA 1e6+1e6: "solitons are detected from M200 ~ 3e7 and 6e8 Msun out to b_max ~ 9-10 xi_0" for m_a = 1e-19
       and 1e-20 eV (largest b_max with M200 <= 3.2e10, the 1e-19 file with b_max beyond the 10 xi_0 grid edge).

Inputs (committed): data/paper/ula_lisa_fisher/fisher_soliton_LISA_mbbh{1e4..1e7}.npz,
data/paper/ula_detect/final_{BBH_30,SMBHB_1e6}_<m_a>[_bext].npz (scripts/9_ula/README.md).
  python paper/paper2/numbers_ula_detect.py
"""
import numpy as np

from infer_with_fiona import paths
import ula_detect as U
import ula_probes_lisa as Q

THR = U.THR                                        # 16.3, 3 sigma for four lens parameters
M_TAU = U.M_TAU_MAX                                # 3.2e10
# values in paper2_dm_constraints.tex, for the checks below
PAPER = dict(resolved={'1e4': 4e5, '1e5': 4e5, '1e6': 2e6, '1e7': 7e7},
             onset={'1e-16': 3e6, '1e-17': 7e6, '1e-18': 1e8, '1e-19': 3e9},
             peak=(1.6e3, 4.6e3), level=1.3e3, bmax_heavy=(2.0, 2.4), ma20=(3e10, 0.3), ma15=(3e9, 1.0),
             lisa_onset={'1e-19': 3e7, '1e-20': 6e8}, lisa_bmax=(9, 10))


def max_dchi2(R, pre='ula'):
    """Largest Delta chi^2 over 0.3 <= b/xi_0 <= 3 per M200 (as ula_detect.bmaxval)."""
    bx = R['b_xi0']; kb = (bx >= 0.299) & (bx <= 3.001)
    lo, hi, s = R[pre + '__lo'][:, kb], R[pre + '__hi'][:, kb], R[pre + '__src'][:, kb]
    v = np.where(np.isin(s, ['F', 'G']), lo, np.where(np.isin(s, ['D', 'U']), np.sqrt(np.abs(lo * hi)), np.nan))
    ok = np.isfinite(v).all(1)
    with np.errstate(all='ignore'):
        return np.where(ok, np.nanmax(np.where(np.isfinite(v), v, -np.inf), 1), np.nan)


def onset(M, m):
    """(first detected node, interpolated crossing of THR) in M200."""
    j = np.where(m >= THR)[0]
    if not len(j):
        return np.nan, np.nan
    i = j[0]
    if i == 0 or not (np.isfinite(m[i - 1]) and m[i - 1] > 0):
        return M[i], np.nan
    x = np.exp(np.interp(np.log(THR), np.log(m[i - 1:i + 1]), np.log(M[i - 1:i + 1])))
    return M[i], x


def _one(x):
    return float(f'{x:.0e}')


def make(verbose=True):
    """Compute and print the numbers. Returns (values, ok)."""
    out = lambda *a: print(*a) if verbose else None
    v = dict(resolved={}, onset={}, peak={}, level={}, bmax_heavy={}, lisa={})
    # F13
    for mb in Q.MB:
        G = np.load(Q.HERE / f'fisher_soliton_LISA_mbbh{mb}.npz')
        MS, RS, k = G['M_Lz'], G['r_s'], list(G['y']).index(0.3)
        res = [M for i, M in enumerate(MS) for j, rs in enumerate(RS)
               if np.isfinite(np.sqrt(G['cov'][i, j, k][2, 2])) and rs > 2 * np.sqrt(G['cov'][i, j, k][2, 2])]
        v['resolved'][mb] = min(res)
    out('LISA soliton resolved (r_s > 2 sigma, y = 0.3) from M_Lz = '
        + ', '.join(f'{v["resolved"][mb]:.2g} ({mb})' for mb in Q.MB) + ' (paper: 4e5, 4e5, 2e6, 7e7)')
    # F16-F18 (LIGO)
    for ma in U.MAS:
        R = dict(np.load(U._final('BBH_30', ma))); M = R['M200']; m = max_dchi2(R)
        node, x = onset(M, m)
        det = (m >= THR) & (M <= M_TAU * 1.01)
        bm = R['ula__bmax'][0]
        v['onset'][ma] = (node, x)
        v['peak'][ma], v['level'][ma] = np.nanmax(m), m[-1]
        v['bmax_heavy'][ma] = bm[-1]
        v.setdefault('det', {})[ma] = (M[det], bm[det])
        out(f'LIGO m_a = {ma}: 3 sigma from M200 = {x:.2g} (interpolated), first detected node {node:.2g}; '
            f'max Delta chi^2 {np.nanmax(m):.3g} at {M[np.nanargmax(m)]:.2g}, {m[-1]:.3g} at {M[-1]:.2g} '
            f'(b_max {bm[-1]:.2f} xi_0); detected: '
            + (', '.join(f'{a:.2g} (b_max {b:.2f})' for a, b in zip(M[det], bm[det])) or 'none'))
    # F22 (LISA)
    for ma in ('1e-19', '1e-20'):
        R = dict(np.load(U._final('SMBHB_1e6', ma))); M = R['M200']; m = max_dchi2(R)
        node, _ = onset(M, m)
        bm = R['ula__bmax'][0]; k = M <= M_TAU * 1.01
        v['lisa'][ma] = (node, bm[k].max())
        out(f'LISA 1e6 m_a = {ma}: detected from M200 = {node:.2g} (first node with a soliton solution: '
            f'{M[np.argmax(R["exists"])]:.2g}), largest b_max {bm[k].max():.2f} xi_0 for M200 <= 3.2e10')

    d20, d15 = v['det']['1e-20'], v['det']['1e-15']
    pk = [v['peak'][m] for m in ('1e-19', '1e-18', '1e-17')]
    lv = [v['level'][m] for m in ('1e-19', '1e-18', '1e-17')]
    bh = [v['bmax_heavy'][m] for m in ('1e-19', '1e-18', '1e-17')]
    checks = {
        'LISA resolved from 4e5, 4e5, 2e6, 7e7': all(_one(v['resolved'][mb]) == PAPER['resolved'][mb] for mb in Q.MB),
        'LIGO 3 sigma from 3e6, 7e6, 1e8, 3e9 (interpolated)': all(_one(v['onset'][m][1]) == PAPER['onset'][m]
                                                                  for m in PAPER['onset']),
        'peaks (1.6-4.6)e3': (float(f'{min(pk):.1e}'), float(f'{max(pk):.1e}')) == PAPER['peak'],
        'levels off at ~1.3e3': all(float(f'{x:.1e}') == PAPER['level'] for x in lv),
        'heaviest halos b_max ~ 2.0-2.4 xi_0': (round(min(bh), 1), round(max(bh), 1)) == PAPER['bmax_heavy'],
        '1e-20: only 3e10 halos, within 0.3 xi_0': len(d20[0]) == 1 and _one(d20[0][0]) == PAPER['ma20'][0]
                                                    and round(d20[1][0], 1) <= PAPER['ma20'][1],
        '1e-15: only above 3e9': _one(d15[0].min()) == PAPER['ma15'][0],
        # b_max reaches 1.8 xi_0 at 3.2e10 Msun (0.83 at 1e10), so "inside b = xi_0" holds only up to ~1e10
        '1e-15: inside b = xi_0': d15[1].max() <= PAPER['ma15'][1],
        'none at 1e-14': len(v['det']['1e-14'][0]) == 0,
        'LISA detected from 3e7 (1e-19) and 6e8 (1e-20)': all(_one(v['lisa'][m][0]) == PAPER['lisa_onset'][m]
                                                              for m in PAPER['lisa_onset']),
        'LISA b_max ~ 9-10 xi_0': all(PAPER['lisa_bmax'][0] - 0.5 <= v['lisa'][m][1] <= PAPER['lisa_bmax'][1] + 1.0
                                       for m in v['lisa']),
    }
    for name, ok in checks.items():
        out(f'  {name}: matches paper: {ok}')
    return v, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
