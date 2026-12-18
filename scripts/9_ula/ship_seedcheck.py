#!/usr/bin/env python
"""Ship the second-noise-realization ULA run (Paper II, Section sec:mass_scans: "the same inference with a second noise
realization gives a weaker maximum at r_s ~ 0.4, while the upper limit barely shifts").

The run is the r_s^ULA = 0.5, M_Lz = 1000 Msun, y = 0.3 soliton inference of the mass scan, with the noise seed 5678
instead of 1234 (Slurm job 58580134, finished 2026-11-09):

  python scripts/4_inference/run_inference_ula_pbh.py --lens ULA --m-lz-fid 1000 --shape-fid 0.5 --seed 5678 \
      --output-dir outputs/runs/ULA_noise_seed_check --out-label <LABEL below>
  (all other settings as the shipped seed-1234 run, 47.9 h on 112 cores)

This script extracts its final result.json with the --ship mode of scripts/4_inference/extract_posteriors.py
(equal-weight bilby posterior samples, info without timestamps), into
results/posteriors/fiona/ULA_glworia_repro_mlz1000_rs0.5_y0.3_high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal_seed5678_0.npz
(about 0.8 MB). Reading the 42 MB result.json takes a few seconds.

  python scripts/9_ula/ship_seedcheck.py
"""
import importlib.util

from infer_with_fiona import paths

LABEL = 'ULA_glworia_repro_mlz1000_rs0.5_y0.3_high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal_seed5678_0'
RUN = paths.RUNS_DIR / 'ULA_noise_seed_check' / LABEL


def _extract_module():
    spec = importlib.util.spec_from_file_location(
        'extract_posteriors', paths.REPO_ROOT / 'scripts' / '4_inference' / 'extract_posteriors.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == '__main__':
    E = _extract_module()
    E.SHIP.mkdir(parents=True, exist_ok=True)
    # extract() takes the lens from the parent folder name ('ULA_noise_seed_check' -> 'ULA')
    print(E.extract(RUN, E.SHIP, ship=True))
