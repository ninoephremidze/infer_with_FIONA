"""Fig. cdm_nfw_fisher (Paper II). The figure code lives in paper/paper2/cdm_nfw_fisher.py (single source of truth).
This wrapper only runs it. Output: outputs/figures/paper/cdm_nfw_fisher.{png,pdf}.

Earlier versions of this script took TAG ('' or '_native') for figures made from pre-IMR post files that are
no longer shipped. The paper uses the full-band, native-SNR results (the former TAG=_imr), which is now the only case.
"""
import runpy
from infer_with_fiona import paths

runpy.run_path(str(paths.REPO_ROOT / 'paper' / 'paper2' / 'cdm_nfw_fisher.py'), run_name='__main__')
