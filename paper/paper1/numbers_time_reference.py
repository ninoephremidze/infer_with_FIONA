"""Paper I, App. A (sampling): the time shift carried by F when it keeps the absolute Fermat potential.

Quoted numbers:
  "If F carries the absolute Fermat potential of the first image, the entire lensed signal is shifted by
   4 G M_Lz phi_m(y, l) / c^3 ... the lens-dependent shift spans ~200 ms across the prior, comparable to the full
   width of the arrival-time prior +-0.1 s."                                                       (checked here)
  "We found that this degeneracy increases the number of likelihood evaluations per nested-sampling iteration by a
   factor of three to four."                                                                    (NOT checked, see below)

The shift is dt = 4 G M_Lz phi_min(y, x_c) / c^3, with phi_min the Fermat potential of the first-arriving image in
FIONA's convention (infer_with_fiona.amplification.phi_min_image, the phase that HybridF removes with
time_reference='min_image'). It is evaluated over the inference prior: log-uniform M_Lz in [0.1, 2000] Msun, x_c in
[0, 1] and y in [0.1, 5] outside the caustic band (table.cis_prior_masked). Its extremes lie at the prior corners
(largest M_Lz and y, smallest x_c, where phi_min = -(y + 1/2) as for the singular isothermal sphere), so a grid of
51 x 99 (x_c, y) points finds them.

The factor of three to four was measured (2026-09-28) on the dead points of the superseded runs with the absolute time
reference (label ..._uniform_wtabv4_0, Slurm jobs 48904411-14) against those with the first-image reference
(..._uniform_wtabv4tmin_0, jobs 49029033-37), in a scratch notebook (analyze_sampler_efficiency.ipynb). Their bilby output and
logs were removed by the scratch purge. It is recorded in src/infer_with_fiona/amplification.py ("~3.5-4x more
likelihood calls per iteration"). Reproducing it means rerunning a benchmark with --time-reference absolute
(scripts/4_inference/run_inference_cis.py, about a day on a 112-core node), which is not done here.

  python paper/paper1/numbers_time_reference.py
"""
import numpy as np

from infer_with_fiona import table as FWT
from infer_with_fiona.amplification import phi_min_image
from infer_with_fiona.fisher.utils import G_over_c3_Msun

MLZ = (0.1, 2000.0)
PAPER = dict(span_ms=200, h1_prior_ms=200)


def make(verbose=True):
    """Compute and print the numbers. Returns (summary, ok)."""
    xs, ys = np.linspace(0.0, 1.0, 51), np.linspace(0.1, 5.0, 99)
    phi = np.full((len(xs), len(ys)), np.nan)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if not FWT.cis_prior_masked(x, y):
                phi[i, j] = phi_min_image(x, y)
    t = 4 * G_over_c3_Msun * 1e3                                        # ms per (Msun x unit of phi)
    dt = np.array([t * m * phi for m in MLZ])                          # (2, n_xc, n_y), phi < 0
    lo, hi = np.nanmin(dt), np.nanmax(dt)
    i, j = np.unravel_index(np.nanargmin(phi), phi.shape)
    summ = dict(dt_min_ms=lo, dt_max_ms=hi, span_ms=hi - lo, phi_min=(np.nanmin(phi), np.nanmax(phi)),
                at=(xs[i], ys[j]))
    checks = {'time shift spans ~200 ms across the prior': float(f'{summ["span_ms"]:.0e}') == PAPER['span_ms']}
    if verbose:
        print(f'phi_min over the prior (outside the caustic band): {summ["phi_min"][0]:.3f} (x_c = {summ["at"][0]:g}, '
              f'y = {summ["at"][1]:g}) to {summ["phi_min"][1]:.3f}')
        print(f'dt = 4 G M_Lz phi_min / c^3 over M_Lz = {MLZ[0]:g}-{MLZ[1]:g} Msun: {lo:.1f} to {hi:.3f} ms, '
              f'span {summ["span_ms"]:.0f} ms (paper: ~200 ms; arrival-time prior +-0.1 s = 200 ms wide)')
        print('likelihood evaluations per iteration x3-4 with the absolute reference: NOT CHECKED (runs purged)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok, '(the x3-4 evaluation count is not checked)')
