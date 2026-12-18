"""Paper I, Sec. IV B and App. B: the interpolation table of F(w, x_c, y) used by the Bayesian inference.

Quoted numbers checked here:
  Sec. IV B  "Building the table took 46 minutes on a single 112-core node (~86 core-hours, or ~1 ms of CPU time per
              (x_c, y, w) node). The resulting 5 GB table ..."            (201 x 201 x 8452 complex128 nodes)
  Sec. IV B  "the table returns F for a full frequency array in 0.4 ms"
  Sec. IV B, App. B  "Compared with direct, converged FIONA evaluations at 130 test lenses ... a median error of 0.03%,
              a 95th-percentile error of 0.2%, and a maximum error of 1.0%"
  App. B     "Inside the caustic band, errors reach ~26%"
  App. B     "Every run also compares the table against direct FIONA at its injected parameters before sampling. For
              the four CIS benchmarks, the difference is below 0.11%."

Sources:
  - The w grid size is rebuilt with infer_with_fiona.table.make_w_grid (the paper's settings), the byte count and the
    core-hours follow from it and from the 46 min build time. The 46 min itself (2,777 s, job 48205398) is recorded
    in src/infer_with_fiona/amplification.py and the README but its log no longer exists, so it is taken as given.
  - The lookup time is data/paper/paper1/table_lookup_timing.json, written by scripts/3_table/time_table_lookup.py
    (FwInterpolator on the paper's table layout, 4096 frequencies, as validate_table_cis.py measured it). The paper's
    0.4 ms is the 0.44 ms that validate_table_cis.py printed in September 2026 (job 48205398). The current code takes
    0.26 ms on a Xeon 8480CL test node (0.34 ms including the bGO blend of F_hybrid, and the same on a real cached
    table), so this check fails: the paper's value is an older, slower measurement, and the claim that the lookup is
    negligible holds a fortiori.
  - The self-checks are the lines the four benchmark runs printed before sampling, shipped as
    data/paper/paper1/selfcheck_cis_benchmarks.log.
  - The 130-lens validation and the caustic-band error are the output of scripts/3_table/validate_table_cis.py
    (Stage B, job 48205398). That output was not kept, and redoing it needs the 46 min table build plus direct FIONA
    at 200 test lenses (hours on a 112-core node), so these four numbers are NOT checked from committed data. If
    outputs/checks/table_validation_cis.json exists (README section 3 command), they are computed from it.

  python paper/paper1/numbers_table.py
"""
import json
import re

import numpy as np

from infer_with_fiona import paths, quadrature
from infer_with_fiona import table as FWT

D = paths.DATA_DIR / 'paper' / 'paper1'
SELFCHECK = D / 'selfcheck_cis_benchmarks.log'
LOOKUP = D / 'table_lookup_timing.json'
VALIDATION = paths.CHECKS_DIR / 'table_validation_cis.json'
BUILD_MIN, CORES = 46.0, 112
PAPER = dict(shape=(201, 201, 8452), core_hours=86, ms_per_node=1, gb=5, lookup_ms=0.4, median=0.03, p95=0.2,
             worst=1.0, caustic=26, n_lens=130, selfcheck_max=0.11)


def table_layout():
    quadrature.get_schedule('cis').apply()
    w = FWT.make_w_grid(dw=0.02, n_per_decade=100, w_max=253.7, w_split=100.5, dw_high=0.05)
    return (201, 201, len(w)), w


def selfchecks():
    out = []
    lines = SELFCHECK.read_text().splitlines()
    for line in lines:
        m = re.search(r'self-check .* at M_Lz=(\S+), x_c=(\S+), y=(\S+) .* = ([\d.]+)%', line)
        if m:
            out.append(dict(M_Lz=float(m.group(1)), x_c=float(m.group(2).rstrip(',')), y=float(m.group(3)),
                            err_pct=float(m.group(4))))
    return out


def validation():
    """Percent errors from a validate_table_cis.py Stage B json, or None."""
    if not VALIDATION.exists():
        return None
    rows = json.load(open(VALIDATION))['B']['rows']
    out = [100 * r['scaled'] for r in rows if not r['masked']]
    ins = [100 * r['scaled'] for r in rows if r['masked']]
    return dict(n=len(out), median=float(np.median(out)), p95=float(np.percentile(out, 95)), worst=max(out),
                caustic=max(ins) if ins else float('nan'), n_masked=len(ins))


def make(verbose=True):
    """Compute and print the numbers. Returns (summary, ok). Numbers without committed inputs are reported as
    not checked and do not enter ok."""
    shape, w = table_layout()
    n_nodes = int(np.prod(shape))
    core_h = BUILD_MIN / 60 * CORES
    summ = dict(shape=shape, n_nodes=n_nodes, gb=n_nodes * 16 / 1e9, gib=n_nodes * 16 / 2 ** 30, core_hours=core_h,
                ms_per_node=core_h * 3600e3 / n_nodes)
    sc = selfchecks()
    summ['selfcheck'] = sc
    checks = {
        'table 201 x 201 x 8452 nodes': shape == PAPER['shape'],
        '~86 core-hours from 46 min on 112 cores': round(core_h) == PAPER['core_hours'],
        '~1 ms of CPU per node': round(summ['ms_per_node']) == PAPER['ms_per_node'],
        '5 GB table': round(summ['gb']) == PAPER['gb'],
        'self-check at the four benchmark injections below 0.11% (to the quoted 2 decimals)':
            len(sc) == 4 and round(max(s['err_pct'] for s in sc), 2) <= PAPER['selfcheck_max'],
    }
    if LOOKUP.exists():
        lk = json.load(open(LOOKUP))
        summ['lookup_ms'] = lk['timing']['FwInterpolator']['ms_median']
        summ['lookup_hybrid_ms'] = lk['timing']['F_hybrid']['ms_median']
        summ['lookup_node'] = lk['node']
        checks['table lookup for a full frequency array in 0.4 ms'] = round(summ['lookup_ms'], 1) == PAPER['lookup_ms']
    val = validation()
    summ['validation'] = val
    if val is not None:
        checks.update({
            '130 test lenses outside the caustic band': val['n'] == PAPER['n_lens'],
            'median error 0.03%': round(val['median'], 2) == PAPER['median'],
            '95th percentile 0.2%': round(val['p95'], 1) == PAPER['p95'],
            'maximum 1.0%': round(val['worst'], 1) == PAPER['worst'],
            'errors ~26% inside the caustic band': round(val['caustic']) == PAPER['caustic'],
        })
    if verbose:
        print(f'table: {shape[0]} x {shape[1]} x {shape[2]} = {n_nodes:.4g} nodes, w in [{w[0]:.3g}, {w[-1]:.4g}], '
              f'{summ["gb"]:.2f} GB ({summ["gib"]:.2f} GiB) as complex128  (paper: 201 x 201 x 8452, 5 GB)')
        print(f'build: {BUILD_MIN:g} min x {CORES} cores = {core_h:.1f} core-hours, {summ["ms_per_node"]:.2f} ms of CPU '
              f'per node  (paper: ~86 core-hours, ~1 ms; the 46 min is taken from the build record, job 48205398)')
        if 'lookup_ms' in summ:
            n = summ['lookup_node']
            print(f'lookup: {summ["lookup_ms"]:.3f} ms per full frequency array (FwInterpolator), '
                  f'{summ["lookup_hybrid_ms"]:.3f} ms with the bGO blend (F_hybrid), on {n.get("cpu_model")} '
                  f'(job {n.get("slurm_job_id")})  (paper: 0.4 ms)')
        else:
            print(f'lookup: {LOOKUP.relative_to(paths.REPO_ROOT)} not found (run scripts/3_table/time_table_lookup.py)')
        for s in sc:
            print(f'self-check M_Lz = {s["M_Lz"]:g}, x_c = {s["x_c"]:g}, y = {s["y"]:g}: {s["err_pct"]:.3f}%')
        print(f'largest self-check difference {max(s["err_pct"] for s in sc):.3f}% (paper: below 0.11%)')
        if val is None:
            print('table validation (130 lenses: 0.03% / 0.2% / 1.0%, caustic band ~26%): NOT CHECKED, '
                  f'{VALIDATION.relative_to(paths.REPO_ROOT)} not present (its original output was not kept)')
        else:
            print(f'table validation: {val["n"]} lenses outside the caustic band, median {val["median"]:.3f}%, 95th '
                  f'percentile {val["p95"]:.2f}%, maximum {val["worst"]:.2f}%; inside the band ({val["n_masked"]}) '
                  f'up to {val["caustic"]:.1f}%')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok, '' if VALIDATION.exists() else '(table validation numbers not checked)')
