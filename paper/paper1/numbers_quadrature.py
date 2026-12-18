"""Paper I, App. B (convergence of the quadrature schedule): the numbers describing how the Gauss-Legendre node
schedule n(w) of the CIS lens was derived.

Quoted numbers checked here:
  "66 CIS lenses ... (x_c in {0.001, 0.01, 0.05, 0.2, 0.5, 1} and eleven values of y between 0.1 and 5) at 122
   frequencies between w = 2e-4 and w = 254 ... n = 250 x 2^k nodes up to n = 1,024,000, ... certifying it against
   n = 512,000"
  "the tier boundaries are moved by 15-25% toward the more conservative side after a check on an independent set of
   frequencies"
  "a floor of ~500 set by the resolution of the window edge"
  "The measured requirement is about twice our analytic estimate of each condition."

The derivation itself (scripts/2_convergence/derive_quadrature_schedule.py --n-ref 1024000 --w-high-ext, Slurm job
48174280, hours on a 112-core node, plus the independent check, job 48182125) is NOT rerun here, and its raw
output (gl_schedule_v4_raw.npz and the summary json) no longer exists (scratch purge). Its committed result is
the schedule itself, src/infer_with_fiona/quadrature/schedule_cis.py: the measured tiers TIERS_MEASURED (lower w edge,
node count, before the margin) and the margins MARGIN_RISING / MARGIN_FALLING set after the independent check. The
numbers below are computed from those, from the grid definitions of the derivation script (lens grid read from
derive_quadrature_schedule.py, w grid rebuilt with its make_w_values logic for --w-high-ext and the default seed), and
from its first-principles model n_model(w, y, eps) (copied here from the script).

"Twice the analytic estimate": a tier with n nodes holds until the requirement exceeds n, so at the tier edge where
the requirement reaches n (the upper edge on the rising branch, n growing with w, and the lower edge on the falling
branch at low w) the measured requirement is n. There we compare n with the model at the most demanding lens of the
grid (y = 5, eps = 1e-3), excluding the floor tier and the top tier (which ends at the end of the grid, w = 254,
not where its requirement is reached). The floor tier itself (500 nodes, against a model window condition
of 64 ln(1e3) = 442) is reported separately: 500 is the smallest node count of the 250 x 2^k ladder above it.

Inputs (committed): src/infer_with_fiona/quadrature/schedule_cis.py, scripts/2_convergence/derive_quadrature_schedule.py
  python paper/paper1/numbers_quadrature.py
"""
import re

import numpy as np

from infer_with_fiona import paths
from infer_with_fiona.fisher.utils import G_over_c3_Msun
from infer_with_fiona.quadrature import schedule_cis as S

DERIVE = paths.REPO_ROOT / 'scripts' / '2_convergence' / 'derive_quadrature_schedule.py'
EPS = 1e-3
PAPER = dict(n_lens=66, n_xc=6, n_y=11, n_w=122, w_lo=2e-4, w_hi=254, n_ref=1024000, n_cert=512000,
             margin=(0.15, 0.25), floor=500, model_ratio=2)


def lens_grid():
    """The production (non --quick) x_c and y grids of the derivation script."""
    src = DERIVE.read_text()
    xc = re.findall(r'^\s+XC = np\.array\((\[[^\]]*\])\)', src, re.M)[-1]
    y = re.findall(r'^\s+Y = np\.array\((\[[^\]]*\])\)', src, re.M)[-1]
    return np.array(eval(xc)), np.array(eval(y))


def w_values(seed=20260924):
    """make_w_values() of the derivation script with --w-high-ext (copied)."""
    w_of = lambda M, f: 8.0 * np.pi * G_over_c3_Msun * M * f
    w_log = np.logspace(np.log10(2e-4), np.log10(10.0), 37, endpoint=False)
    rng = np.random.default_rng(seed)
    edges = np.arange(10.0, 100.0 + 1e-9, 3.0)
    w_lin = edges[:-1] + rng.uniform(0.0, 3.0, len(edges) - 1)
    e2 = np.arange(100.0, 253.0 + 1e-9, 3.0)
    parts = [w_log, w_lin, [w_of(0.1, 20.0), w_of(1.0, 20.0), 100.0],
             e2[:-1] + rng.uniform(0.0, 3.0, len(e2) - 1), [w_of(2000.0, 1024.0)]]
    return np.unique(np.concatenate(parts))


def n_model(w, y, eps):
    """First-principles node count of derive_quadrature_schedule.py (copied): max of the window-edge, smoothing and
    taper-tail conditions."""
    c = (2.0 / np.pi) * np.log(1.0 / eps)
    x_img = 1.0 + y
    n_window = 64.0 * np.log(1.0 / eps)
    n_smooth = (32.0 / 9.0) * w * (x_img + c / w) ** 2
    X_tail = (4.0 / 3.0) * (x_img + 0.5 * np.log(np.maximum(w * x_img / eps, 1.0)))
    n_tail = 2.0 * w * X_tail ** 2
    return np.maximum(n_window, np.maximum(n_smooth, n_tail)), n_window


def make(verbose=True):
    """Compute and print the numbers. Returns (summary, ok)."""
    xc, y = lens_grid()
    W = w_values()
    n_ladder = [250 * 2 ** k for k in range(20) if 250 * 2 ** k <= PAPER['n_ref']]
    T = list(S.TIERS_MEASURED)
    w_prior_min = 8 * np.pi * G_over_c3_Msun * 0.1 * 20.0
    in_prior = [(lo, n) for lo, n in T if lo >= w_prior_min or lo == 0.0]
    floor = min(n for lo, n in T[1:])
    # requirement = n at the edge where it is reached: upper edge on the rising branch, lower edge on the falling one
    ratios = []
    for i in range(1, len(T)):
        lo, n = T[i]
        if n == floor or i + 1 == len(T):      # the floor, and the top tier (its upper edge is the end of the grid)
            continue
        hi = T[i + 1][0]
        rising = n > T[i - 1][1]
        w_edge = hi if rising else lo
        ratios.append((w_edge, n, n / n_model(w_edge, y.max(), EPS)[0], 'rising' if rising else 'falling'))
    r = np.array([x[2] for x in ratios])
    floor_model = n_model(1.0, y.max(), EPS)[1]
    summ = dict(n_xc=len(xc), n_y=len(y), n_lens=len(xc) * len(y), n_w=len(W), w_lo=W.min(), w_hi=W.max(),
                n_ref=n_ladder[-1], n_cert=n_ladder[-2], margin=(S.MARGIN_RISING - 1, S.MARGIN_FALLING - 1),
                floor=floor, floor_model=floor_model, ratio_median=float(np.median(r)), ratio_range=(r.min(), r.max()))
    checks = {
        '66 lenses (6 x_c x 11 y)': (summ['n_lens'], summ['n_xc'], summ['n_y']) == (66, 6, 11),
        '122 frequencies between w = 2e-4 and 254':
            summ['n_w'] == 122 and float(f'{summ["w_lo"]:.0e}') == 2e-4 and round(summ['w_hi']) == 254,
        'n = 250 x 2^k up to 1,024,000, certified against 512,000':
            (summ['n_ref'], summ['n_cert']) == (PAPER['n_ref'], PAPER['n_cert']),
        'tier edges moved by 15-25%': tuple(round(m, 2) for m in summ['margin']) == PAPER['margin'],
        'floor of ~500 nodes': summ['floor'] == PAPER['floor'],
        'measured requirement about twice the analytic estimate (median ratio rounds to 2)':
            round(summ['ratio_median']) == PAPER['model_ratio'],
    }
    if verbose:
        print(f'lens grid: x_c = {xc.tolist()}, y = {y.tolist()} -> {summ["n_lens"]} lenses (paper: 66)')
        print(f'w grid: {summ["n_w"]} values in [{summ["w_lo"]:.3g}, {summ["w_hi"]:.4g}] (paper: 122 in [2e-4, 254])')
        print(f'node ladder: {n_ladder[0]} ... {summ["n_cert"]}, {summ["n_ref"]} (paper: up to 1,024,000, '
              f'certified against 512,000)')
        print(f'margins after the independent check: rising-branch edges / {S.MARGIN_RISING}, falling-branch edges x '
              f'{S.MARGIN_FALLING} -> {summ["margin"][0]:.0%}-{summ["margin"][1]:.0%} (paper: 15-25%)')
        print(f'tiers inside the prior (w >= {w_prior_min:.3g}): '
              + ', '.join(f'{n}' for _, n in in_prior[1:]))
        print(f'floor: {summ["floor"]} nodes (paper: ~500); model window condition 64 ln(1/eps) = '
              f'{summ["floor_model"]:.0f}')
        print('measured n / model n(w, y = 5, eps = 1e-3) where the requirement reaches each tier:')
        for w_edge, n, q, br in ratios:
            print(f'   w = {w_edge:9.4g}  n = {n:7d}  ratio {q:4.2f}  ({br})')
        print(f'median ratio {summ["ratio_median"]:.2f}, range {summ["ratio_range"][0]:.2f}-'
              f'{summ["ratio_range"][1]:.2f} (paper: about twice)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
