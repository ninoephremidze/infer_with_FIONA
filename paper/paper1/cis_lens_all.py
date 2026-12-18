"""Paper I, Fig. cis_lens_all (fig:bayesian_cis): lens-parameter posteriors (x_c, y, log10 M_Lz) of the four C24 CIS
benchmarks, FIONA (filled) against glworia (gray), tiled 2x2 with panel labels (a)-(d):
(a) strong, x_c = 0.02, y = 0.3   (b) x_c = 0.2, y = 1   (c) x_c = 0.2, y = 2   (d) x_c = 0.2, y = 3.

Inputs (committed): results/posteriors/fiona/CIS_glworia_repro_mlz100_*_0.npz and
results/posteriors/glworia/MLz_100.0_dL_500.0_*_lal_loguniform.npz.
Step 1 runs scripts/5_figures/plot_cis_lens_corners.py, which writes the four panels to
outputs/figures/paper/cis_lens_panels/lensing_corner_fiona_lal_loguniformMLz_<case>.png.
Step 2 tiles them (60-px gap, 300 dpi) into outputs/figures/paper/cis_lens_all.png.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mi
import matplotlib.pyplot as plt

from infer_with_fiona import paths

FIG0 = paths.FIGURES_DIR / 'paper'


def make(out_dir=FIG0):
    """Draw the four panels and the tiled figure into out_dir and return the path of cis_lens_all.png."""
    FIG = Path(out_dir)
    PANELS = FIG / 'cis_lens_panels'
    subprocess.run([sys.executable, str(paths.REPO_ROOT / 'scripts' / '5_figures' / 'plot_cis_lens_corners.py'),
                    '--out-dir', str(PANELS)], check=True)

    stem = str(PANELS / 'lensing_corner_fiona_lal_loguniformMLz_')
    names = [[stem + 'xc0.02_y0.3.png', stem + 'xc0.2_y1.png'], [stem + 'xc0.2_y2.png', stem + 'xc0.2_y3.png']]
    gap = 60
    tiles = [[mi.imread(n)[..., :3] for n in row] for row in names]
    h, w = tiles[0][0].shape[:2]
    H, W = 2 * h + gap, 2 * w + gap
    canvas = np.ones((H, W, 3))
    for i in range(2):
        for j in range(2):
            canvas[i * (h + gap):i * (h + gap) + h, j * (w + gap):j * (w + gap) + w] = tiles[i][j]
    dpi = 300
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(canvas, interpolation='none'); ax.axis('off')
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ax.text(j * (w + gap) + 0.02 * w, i * (h + gap) + 0.02 * h, f'({"abcd"[k]})', fontsize=22, va='top')
    fig.savefig(str(FIG / 'cis_lens_all.png'), dpi=dpi)
    plt.close(fig)
    print('wrote', FIG / 'cis_lens_all.png')
    return str(FIG / 'cis_lens_all.png')


if __name__ == '__main__':
    make()
