#!/usr/bin/env python
"""Wall time of one Fisher evaluation of Paper I, Sec. III: F and its derivatives in (ln M_Lz, y, x_c) for one lens
mass, on the full band of each forecast source (1024 log-spaced frequencies, finite-difference step 2e-5), for one
source position (y = 0.3) and for 100 source positions batched into the same call.

This is the measurement behind "a Fisher forecast for one lens mass takes 3-15 s on a single 112-core node, and
evaluating 100 source positions in the same call takes only 22-29 s" (Sec. III intro and Conclusions) and the
abstract's "O(10) seconds on 112 CPU cores". The paper's numbers were measured on 2026-11-13 on one exclusive
112-core Intel Xeon Platinum 8480CL (Sapphire Rapids) node (Slurm job 60303847). That log ships as
data/paper/paper1/fisher_timing_paper_60303847.log and is read by paper/paper1/numbers_fisher_timing.py.

Each source keeps its own band in w (the forecast bands of Sec. III, from data/fisher_waveforms.npz, rounded as in
the paper's measurement) and its paired lens mass from data/fisher_covariances.npz. The bGO blend is on, as in the
forecasts. One untimed warm-up call on 16 frequencies precedes each timed call, so that the worker pool and the
Gauss-Legendre rules are loaded. Wall times depend on the node: run it on a whole 112-core node with nothing else on it.

  srun -p test -N 1 -c 112 --exclusive --mem=200G -t 60 \\
      python scripts/1_fisher/fisher_timing.py --out data/paper/paper1/fisher_timing_test_node.json

Output: one line per (source, n_y) on stdout, and a JSON file with the times and the node (CPU model, cores).
"""
import argparse
import json
import os
import platform
import subprocess
import time

import finufft  # noqa: F401 -- before any FIONA import
import numpy as np

from infer_with_fiona import paths, quadrature

# Band of each forecast source in w = 8 pi G M_Lz f / c^3 (Sec. III). These are the end points of the *_f arrays of
# data/fisher_waveforms.npz at the paired lens mass, rounded as in the paper's measurement
# (paper/paper1/numbers_fisher_bands.py prints the unrounded values).
W_BANDS = {'LISA_SMBHB_1e4': (0.81, 250), 'LISA_SMBHB_1e5': (0.17, 41.3), 'LISA_SMBHB_1e6': (0.44, 22.1),
           'LISA_SMBHB_1e7': (4.2, 21.2), 'LIGO_BNS': (0.43, 43.2), 'LIGO_NSBH': (0.55, 54.8),
           'LIGO_BBH_10': (0.43, 42.9), 'LIGO_BBH_30': (0.46, 28.5), 'LIGO_BBH_60': (0.80, 24.7)}
N_F, EPS, XC, Y = 1024, 2e-5, 0.01, 0.3


def node_info():
    cpu = ''
    try:
        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        cpu = next((l.split(':', 1)[1].strip() for l in out.splitlines() if l.startswith('Model name')), '')
    except OSError:
        pass
    return dict(host=platform.node(), cpu_model=cpu, cpus_on_node=os.environ.get('SLURM_CPUS_ON_NODE'),
                os_cpu_count=os.cpu_count(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                slurm_partition=os.environ.get('SLURM_JOB_PARTITION'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(paths.CHECKS_DIR / 'fisher_timing.json'))
    ap.add_argument('--n-workers', type=int, default=int(os.environ.get('SLURM_CPUS_ON_NODE', 8)))
    ap.add_argument('--repeats', type=int, default=2, help='timed calls per (source, n_y); the first is the '
                    "paper's single measurement, the minimum is also recorded")
    args = ap.parse_args()

    quadrature.get_schedule('cis').apply()
    from infer_with_fiona.fisher.lensing import compute_F_and_derivatives
    from infer_with_fiona.fisher.utils import G_over_c3_Msun

    cov = np.load(paths.FISHER_COVARIANCES)
    info = node_info()
    print(f"node {info['host']}: {info['cpu_model']}, {info['cpus_on_node']} CPUs allocated, "
          f"{args.n_workers} FIONA workers", flush=True)
    rows = []
    for key, (w0, w1) in W_BANDS.items():
        mlz = float(cov[f'{key}_mlz'])
        f = np.geomspace(w0, w1, N_F) / (8 * np.pi * G_over_c3_Msun * mlz)
        for ny in (1, 100):
            ys = np.array([Y]) if ny == 1 else np.linspace(0.1, 1.0, 100)
            compute_F_and_derivatives(mlz, ys, XC, f[:16], lens_model='CIS', n_workers=args.n_workers)  # warm-up
            t = []
            for _ in range(args.repeats):
                t0 = time.time()
                compute_F_and_derivatives(mlz, ys, XC, f, lens_model='CIS', n_workers=args.n_workers,
                                          eps_logM=EPS, eps_y=EPS, eps_xc=EPS)
                t.append(time.time() - t0)
            rows.append(dict(source=key, n_y=ny, M_Lz=mlz, w_band=[w0, w1], seconds=t))
            print(f'{key:16s} n_y {ny:3d}: {t[0]:.1f} s (min of {len(t)}: {min(t):.1f} s)', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(dict(node=info, n_f=N_F, eps=EPS, x_c=XC, n_workers=args.n_workers,
                       date=time.strftime('%Y-%m-%d'), rows=rows), fh, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
