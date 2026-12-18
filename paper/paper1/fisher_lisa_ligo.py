"""Paper I, Figs. fisher_lisa and fisher_ligo: Fisher-forecast 1- and 2-sigma ellipses of (ln M_Lz, y, x_c) for the CIS
(y = 0.3, x_c = 0.01, w = 10 at f_*), each source at its native lensed SNR, without the 10^8+10^8 binary.

Input (committed): data/fisher_covariances.npz, from
  python scripts/1_fisher/fisher_forecasts.py compute     (cluster node, FIONA, current lisa_psd)
Writes outputs/figures/paper/fisher_{lisa,ligo}.png.

Runs scripts/1_fisher/fisher_forecasts.py plot --native --exclude SMBHB_1e8 (the plotting code lives there).
"""
import subprocess
import sys

from infer_with_fiona import paths

FIG = paths.FIGURES_DIR / 'paper'


def make(out_dir=FIG):
    """Draw both figures into out_dir and return the paths of the two PNGs (LISA, LIGO)."""
    subprocess.run([sys.executable, str(paths.REPO_ROOT / 'scripts' / '1_fisher' / 'fisher_forecasts.py'), 'plot',
                    '--native', '--exclude', 'SMBHB_1e8', '--out-dir', str(out_dir)], check=True)
    return [f'{out_dir}/fisher_lisa.png', f'{out_dir}/fisher_ligo.png']


if __name__ == '__main__':
    make()
