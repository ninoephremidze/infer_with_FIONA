"""Paper I, appendix Figs. cis_full_strong, cis_full_weak_y1, cis_full_weak_y2, cis_full_weak_y3: full 14-parameter
posteriors of FIONA (coloured) and glworia (gray) for the four C24 CIS benchmarks.

Inputs (committed): results/posteriors/fiona/CIS_glworia_repro_mlz100_*_0.npz and
results/posteriors/glworia/MLz_100.0_dL_500.0_*_lal_loguniform.npz
(scripts/4_inference/run_inference_cis.py and glworia_comparison/, extracted with scripts/4_inference/extract_posteriors.py).
Writes outputs/figures/paper/cis_full_{strong,weak_y1,weak_y2,weak_y3}.png.

Runs scripts/5_figures/plot_cis_full_corners.py --paper-names (the plotting code lives there).
"""
import subprocess
import sys

from infer_with_fiona import paths

subprocess.run([sys.executable, str(paths.REPO_ROOT / 'scripts' / '5_figures' / 'plot_cis_full_corners.py'),
                '--paper-names', '--out-dir', str(paths.FIGURES_DIR / 'paper')], check=True)
