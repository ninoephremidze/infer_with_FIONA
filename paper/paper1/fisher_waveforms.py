"""Paper I, Fig. fisher_waveforms: lensed and unlensed strain of the Fisher-forecast sources against the noise.

Input (committed): data/fisher_waveforms.npz, written by
  python scripts/5_figures/plot_fisher_waveforms.py compute     (cluster node, FIONA)
which takes the lens masses from data/fisher_covariances.npz (scripts/1_fisher/fisher_forecasts.py compute).
Writes outputs/figures/paper/fisher_waveforms.{png,pdf}.

The plotting code lives in scripts/5_figures/plot_fisher_waveforms.py. The paper leaves out the 10^8+10^8 binary.
"""
import importlib.util

from infer_with_fiona import paths

FIG = paths.FIGURES_DIR / 'paper'


def make(out_dir=FIG):
    """Draw the figure into out_dir and return the path of the PNG."""
    spec = importlib.util.spec_from_file_location(
        'plot_fisher_waveforms', paths.REPO_ROOT / 'scripts' / '5_figures' / 'plot_fisher_waveforms.py')
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    W.plot(drop=('SMBHB_1e8',), out_dir=str(out_dir), stem='fisher_waveforms')
    return f'{out_dir}/fisher_waveforms.png'


if __name__ == '__main__':
    make()
