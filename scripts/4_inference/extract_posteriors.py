#!/usr/bin/env python
"""Equal-weight posterior samples of FIONA lal runs, as one small npz per run.

Two modes:

  default   cache every run under outputs/runs/<lens>_glworia_repro/ (matching the optional glob pattern) into
            outputs/posteriors/<label>.npz, for the 0-all_*_results notebooks. A run is read from its final
            result.json if it exists, otherwise from the latest dynesty checkpoint (dead points,
            importance-resampled to equal weights). Loading a checkpoint takes minutes and up to ~10 GB, so this
            runs as a Slurm job (slurm/extract_posteriors.sh) with one process per run.
  --ship    extract the finished runs the papers use (SHIPPED below) into results/posteriors/fiona/<label>.npz,
            the committed samples read by infer_with_fiona.posteriors.load_fiona(label) and the paper/ scripts.
            Only final result.json files are read, and info has no timestamps, so the arrays are reproducible.

Each npz holds the sampled parameters (float64, equal weights, the bilby posterior samples) and 'info', a json
string with status, ESS, log_evidence, log_evidence_err, log_noise_evidence and log_bayes_factor.

Run: sbatch slurm/extract_posteriors.sh [pattern]          (cache mode)
     srun -p test -c 4 --mem=32G -t 60 python scripts/4_inference/extract_posteriors.py --ship
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from infer_with_fiona import paths

BASE = paths.RUNS_DIR
CACHE = paths.OUTPUTS_DIR / 'posteriors'
SHIP = paths.POSTERIORS_DIR / 'fiona'
GW = ['mass_ratio', 'chirp_mass', 'luminosity_distance', 'theta_jn', 'psi', 'phase', 'a_1', 'a_2']
# Sampled lens parameters ('lp' is x_c for CIS, r_s for ULA/ULANFW, kappa for NFW, xi_core for SIDM).
# PBH fixes lp (point-lens softening), NONE (unlensed fit) fixes M_Lz, y and lp.
LENS_ORDER = dict(CIS=['MLz', 'y', 'lp'], ULA=['MLz', 'y', 'lp'], PBH=['MLz', 'y'], NFW=['MLz', 'y', 'lp'],
                  SIDM=['MLz', 'y', 'lp'], ULANFW=['MLz', 'y', 'lp'], NONE=[])

_T = '_y0.3_high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal'
SHIPPED = (
    # ULA soliton, r_s = 0.5 mass scan (Paper II mass_scan_grid_noCIS, lens_posteriors_2x2 (c),
    # ula_soliton_ma_density, tab:dm_constraints) and r_s = 0.3 at M_Lz = 1000 (no paper figure)
    [f'ULA_glworia_repro_mlz{m}_rs0.5{_T}_0' for m in (3, 10, 30, 100, 200, 300, 500, 1000)]
    + [f'ULA_glworia_repro_mlz1000_rs0.3{_T}_0']
    # soliton in a cored NFW envelope (injected, M_Lz = 1000, r_s = 0.5) fit with and without the envelope
    + [f'ULANFW_glworia_repro_mlz1000_rs0.5{_T}_0', f'ULA_glworia_repro_mlz1000_rs0.5{_T}_injULANFW_0']
    # NFW kappa = 8 mass scan (mass_scan_grid_noCIS, lens_posteriors_2x2 (a), tab:dm_constraints)
    + [f'NFW_glworia_repro_mlz{m}_kappa8{_T}_0' for m in (3, 10, 30, 100, 300, 1000)]
    # collapsed SIDM (G26) mass scans, xi_core = 0 and 1 (mass_scan_grid_noCIS, lens_posteriors_2x2 (b))
    + [f'SIDM_glworia_repro_mlz{m}_xi{xi}{_T}_0' for xi in (0, 1) for m in (3, 10, 30, 100, 300, 1000)]
    # model comparison on an injected collapsed halo, M_Lz = 100 (tab:sidm_mc)
    + [f'{g}_glworia_repro_mlz100{s}{_T}_injSIDMxi{xi}_0' for xi in (0, 1)
       for g, s in (('NONE', ''), ('PBH', ''), ('NFW', '_kappa8'), ('SIDM', f'_xi{xi}'))]
)


def extract(d, out=CACHE, ship=False):
    lens, label = d.parent.name.split('_')[0], d.name
    order = GW + LENS_ORDER[lens] + ['H1_time', 'zenith', 'azimuth']
    t0 = time.time()
    res_json = d / f'{label}_result.json'
    if res_json.exists():
        r = json.load(open(res_json))
        post = {k: np.asarray(r['posterior']['content'][k], float) for k in order}
        info = dict(status='final', iterations=r.get('num_likelihood_evaluations'), dlogz=float('nan'),
                    ESS=len(post['chirp_mass']), log_evidence=r['log_evidence'],
                    log_evidence_err=r.get('log_evidence_err'), log_noise_evidence=r.get('log_noise_evidence'),
                    log_bayes_factor=r.get('log_bayes_factor'))
        if not ship:
            info['file_mtime'] = res_json.stat().st_mtime
    elif ship:
        return f'{label}: SKIPPED (no result.json, --ship reads finished runs only)'
    else:
        import dill
        from dynesty.utils import resample_equal
        pk = d / f'{label}_resume.pickle'
        for attempt in range(5):  # the checkpoint can be mid-write
            try:
                with open(pk, 'rb') as f:
                    obj = dill.load(f)
                break
            except Exception as e:
                print(f'{label}: retry ({e!r})', flush=True); time.sleep(60)
        else:
            return f'{label}: FAILED to read checkpoint'
        sampler = next(o for o in (obj if isinstance(obj, tuple) else (obj,)) if hasattr(o, 'results'))
        res = sampler.results
        w = np.exp(res.logwt - res.logz[-1]); w /= w.sum()
        eq = resample_equal(res.samples, w, rstate=np.random.default_rng(0))
        logl_max = np.max(sampler.live_logl) if hasattr(sampler, 'live_logl') else np.max(res.logl)
        post = {k: eq[:, i] for i, k in enumerate(order)}
        info = dict(status='in progress', iterations=int(len(res.logl)),
                    dlogz=float(np.logaddexp(0, logl_max + res.logvol[-1] - res.logz[-1])),
                    ESS=float(1.0 / np.sum(w ** 2)), log_evidence=float(res.logz[-1]),
                    log_evidence_err=float(res.logzerr[-1]), file_mtime=pk.stat().st_mtime)
    if not ship:
        info['extracted'] = time.time()
    np.savez(out / f'{label}.npz', info=json.dumps(info), **post)
    err = info.get('log_evidence_err')
    return (f'{label}: {info["status"]}, {len(post["chirp_mass"])} samples, '
            f'lnZ {info["log_evidence"]:.3f} +- {float("nan") if err is None else err:.3f}, {time.time() - t0:.0f} s')


def _extract_cache(d):
    return extract(d)


def _extract_ship(d):
    return extract(d, SHIP, ship=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pattern', nargs='?', default='*', help='glob on the run label (default: all)')
    ap.add_argument('--ship', action='store_true', help='extract the SHIPPED runs into results/posteriors/fiona/')
    ap.add_argument('--processes', type=int, default=None,
                    help='(default: one per run, at most the number of CPUs available)')
    args = ap.parse_args()
    if args.ship:
        out, fn = SHIP, _extract_ship
        dirs = [BASE / f'{lab.split("_")[0]}_glworia_repro' / lab for lab in SHIPPED
                if Path(lab).match(args.pattern)]
    else:
        out, fn = CACHE, _extract_cache
        dirs = sorted(d for lens in LENS_ORDER for d in (BASE / f'{lens}_glworia_repro').glob(f'{lens}_*lal_0')
                      if d.is_dir() and Path(d.name).match(args.pattern))
    out.mkdir(parents=True, exist_ok=True)
    nproc = args.processes or max(1, min(len(dirs), len(os.sched_getaffinity(0))))
    print(f'{len(dirs)} runs, {nproc} processes -> {out}', flush=True)
    with Pool(nproc) as p:
        for msg in p.imap_unordered(fn, dirs):
            print(msg, flush=True)
