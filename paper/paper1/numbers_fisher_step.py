"""Paper I, Sec. III A: "The remainder [of the parameter derivatives] are evaluated as central finite differences via
FIONA, with step size eps ~ 2e-5, for which the forecasts are converged to within 1%."

Input: data/paper/paper1/fisher_step_convergence.json, written by scripts/1_fisher/fisher_step_convergence.py, which
recomputes the Fisher matrix of every forecast source (LISA 10^4-10^7, the five LIGO binaries) exactly as
scripts/1_fisher/fisher_forecasts.py does, at the paper's setting (eps = 2e-5, 1024 frequencies) and with the step
halved and doubled (1e-5, 4e-5), quartered (5e-6), and on 256 and 2048 frequencies.

Checks: the paper's setting reproduces the shipped covariances (data/fisher_covariances.npz), and halving or doubling
the step changes no sigma(ln M_Lz), sigma(y), sigma(x_c) by more than 1%. The other settings are printed for reference.

  python paper/paper1/numbers_fisher_step.py
"""
import json

import numpy as np

from infer_with_fiona import paths

IN = paths.DATA_DIR / 'paper' / 'paper1' / 'fisher_step_convergence.json'
PAPER = dict(eps=2e-5, n_f=1024, tol=0.01)


def make(verbose=True):
    """Compute and print the numbers. Returns (summary, ok)."""
    d = json.load(open(IN))
    shipped = np.load(paths.FISHER_COVARIANCES)
    dev = {}            # (eps, n_f) -> max relative change of any sigma over all sources
    repro = 0.0
    per_src = {}
    for key, s in d['sources'].items():
        rows = {(r['eps'], r['n_f']): np.array(r['sigma']) for r in s['rows']}
        base = rows[(PAPER['eps'], PAPER['n_f'])]
        ref = np.sqrt(np.diag(shipped[f'{key}_cov']))
        repro = max(repro, float(np.max(np.abs(base / ref - 1))))
        per_src[key] = {}
        for k, sig in rows.items():
            if k == (PAPER['eps'], PAPER['n_f']):
                continue
            x = float(np.max(np.abs(sig / base - 1)))
            per_src[key][k] = x
            dev[k] = max(dev.get(k, 0.0), x)
    step2 = max(dev[(1e-5, 1024)], dev[(4e-5, 1024)])
    summ = dict(reproduces_shipped=repro, max_change=dev, step_factor2=step2, per_source=per_src)
    checks = {
        'paper setting reproduces data/fisher_covariances.npz (to 1e-6)': repro < 1e-6,
        'eps ~ 2e-5 converged to within 1% (step halved and doubled)': step2 < PAPER['tol'],
    }
    if verbose:
        ks = sorted(dev)
        print('largest relative change of sigma(ln M_Lz, y, x_c) against eps = 2e-5, n_f = 1024:')
        print(f'  {"source":16s}' + ''.join(f'  eps {e:.0e} n_f {n:<5d}' for e, n in ks))
        for key, v in per_src.items():
            print(f'  {key:16s}' + ''.join(f'  {100 * v[k]:17.3f}%' for k in ks))
        print(f'  {"all sources":16s}' + ''.join(f'  {100 * dev[k]:17.3f}%' for k in ks))
        print(f'paper setting vs shipped covariances: max relative difference {repro:.1e}')
        print(f'step halved or doubled: max change {100 * step2:.3f}% (paper: converged to within 1%)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)
