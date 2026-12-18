#!/usr/bin/env python
"""Time one table lookup of F for a full frequency array (Paper I, Sec. IV B: "Once built, the table returns F for a
full frequency array in 0.4 ms").

The lookup is FwInterpolator.__call__ of infer_with_fiona.table on the paper's CIS table layout: 201 x 201 nodes in
(x_c, y) and 8452 nodes in w (100 per decade below w = 1, dw = 0.02 up to 100.5, 0.05 up to 253.7, plus the nodes at
the quadrature-schedule breakpoints), complex128, with the geometric-optics sum added back at the queried (x_c, y)
(go_w_ref = 1). It is queried, as in validate_table_cis.py (which measured the paper's 0.44 ms, job 48205398), at
x_c = 0.3, y = 1.0 on bilby's frequency array of the benchmark runs (4 s at 2048 Hz: 4096 frequencies from 0.25 Hz to
1024 Hz) for M_Lz = 100 Msun. The full production call (table.F_hybrid, which also blends in the bGO sum above
w_s(x_c, y) using data/bgo_switch/cis.npz) is timed too.

The cost of a lookup does not depend on the tabulated values, so by default the table is filled with a constant
instead of being built (building it takes 46 min on 112 cores). Pass --table-cache DIR/KEY to time a real cached
table directory (table.npy, xc_grid.npy, y_grid.npy, w_grid.npy, as written by table.save_table) instead.

  srun -p test -c 4 --mem=24G -t 20 python scripts/3_table/time_table_lookup.py \\
      --out data/paper/paper1/table_lookup_timing.json

Single-threaded numpy, so the result does not depend on the number of cores.
"""
import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np

from infer_with_fiona import paths, quadrature
from infer_with_fiona import table as FWT

N_GRID, W_MAX, W_SPLIT, DW, DW_HIGH, NPD = 201, 253.7, 100.5, 0.02, 0.05, 100


def cpu_model():
    try:
        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        return next((l.split(':', 1)[1].strip() for l in out.splitlines() if l.startswith('Model name')), '')
    except OSError:
        return ''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(paths.CHECKS_DIR / 'table_lookup_timing.json'))
    ap.add_argument('--table-cache', default=None, metavar='DIR', help='a cached table directory to time instead')
    ap.add_argument('--calls', type=int, default=200, help='lookups per timing block')
    ap.add_argument('--blocks', type=int, default=10)
    args = ap.parse_args()

    quadrature.get_schedule('cis').apply()           # the w grid has extra nodes at this schedule's breakpoints
    if args.table_cache:
        d = args.table_cache
        xc_grid, y_grid, w_grid = (np.load(os.path.join(d, f'{n}.npy')) for n in ('xc_grid', 'y_grid', 'w_grid'))
        table = np.load(os.path.join(d, 'table.npy'), mmap_mode='r')
        source = 'cached table ' + os.path.basename(os.path.normpath(d))
    else:
        xc_grid = np.linspace(1.0e-6, 1.0, N_GRID)
        y_grid = np.linspace(0.1, 5.0, N_GRID)
        w_grid = FWT.make_w_grid(dw=DW, n_per_decade=NPD, w_max=W_MAX, w_split=W_SPLIT, dw_high=DW_HIGH)
        table = np.full((N_GRID, N_GRID, len(w_grid)), 1.0 + 0.0j)
        source = 'constant-filled table of the paper layout'
    interp = FWT.FwInterpolator(xc_grid, y_grid, w_grid, table)
    interp.go_w_ref = 1.0
    switch = FWT.BgoSwitch(str(paths.BGO_SWITCH['CIS']), eps=1e-3)
    f_all = np.arange(4097) * 0.25                    # bilby: duration 4 s, sampling 2048 Hz
    w_q = FWT.w_of(100.0, f_all[1:])
    print(f'{source}: shape {table.shape} ({table.nbytes / 2 ** 30:.2f} GiB), query {len(w_q)} frequencies, '
          f'w <= {w_q.max():.3g}', flush=True)

    res = {}
    for name, fn in (('FwInterpolator', lambda: interp(w_q, 0.3, 1.0)),
                     ('F_hybrid', lambda: FWT.F_hybrid(w_q, 0.3, 1.0, interp, switch))):
        fn()                                          # warm-up
        blocks = []
        for _ in range(args.blocks):
            t0 = time.perf_counter()
            for _ in range(args.calls):
                fn()
            blocks.append((time.perf_counter() - t0) / args.calls)
        res[name] = dict(ms_per_call_blocks=[1e3 * b for b in blocks], ms_median=1e3 * float(np.median(blocks)),
                         ms_min=1e3 * float(np.min(blocks)))
        print(f'{name:15s}: {res[name]["ms_median"]:.3f} ms per lookup (median of {args.blocks} blocks of '
              f'{args.calls}; min {res[name]["ms_min"]:.3f} ms)', flush=True)
    info = dict(host=platform.node(), cpu_model=cpu_model(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                slurm_partition=os.environ.get('SLURM_JOB_PARTITION'), numpy=np.__version__)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(node=info, source=source, table_shape=list(table.shape), n_freq=len(w_q), x_c=0.3, y=1.0,
                       M_Lz=100.0, date=time.strftime('%Y-%m-%d'), timing=res), fh, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
