"""Shared helper for the notebooks: import the paper figure scripts in paper/paper1/ and paper/paper2/ as modules.

    import _paper
    m = _paper.load('cis_lens_all')     # paper/paper1/cis_lens_all.py or paper/paper2/cis_lens_all.py
    pngs = m.make()
    _paper.show(pngs)
    pngs = _paper.make('cis_lens_all')  # the same, with the scripts' progress messages (absolute paths) silenced

Importing this module puts the repository's src/ on sys.path and on PYTHONPATH (so that paper scripts which run
the plotting code in a subprocess find the package too), without needing an installed package.
"""
import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'src'
PAPER = REPO / 'paper'

for _d in (SRC, PAPER / 'paper2'):          # paper/paper2 holds _posteriors.py and _lit_bounds.py, imported by its scripts
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
_pp = os.environ.get('PYTHONPATH', '')
if str(SRC) not in _pp.split(os.pathsep):
    os.environ['PYTHONPATH'] = str(SRC) + (os.pathsep + _pp if _pp else '')

_cache = {}


def find(name):
    """Path of the paper script paper/paper1/<name>.py or paper/paper2/<name>.py."""
    for sub in ('paper1', 'paper2'):
        p = PAPER / sub / f'{name}.py'
        if p.exists():
            return p
    raise FileNotFoundError(f'no paper script {name}.py in {PAPER}/paper1 or {PAPER}/paper2')


def load(name, reload=False):
    """Import paper/paper{1,2}/<name>.py as a module (cached) and return it."""
    if name in _cache and not reload:
        return _cache[name]
    path = find(name)
    spec = importlib.util.spec_from_file_location(f'paper_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _cache[name] = mod
    return mod


@contextlib.contextmanager
def quiet():
    """Silence standard output, also that of subprocesses (fd 1). Warnings and errors (stderr) still show."""
    sys.stdout.flush()
    saved, null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
        os.close(null)


def make(name, *args, verbose=False, **kwargs):
    """load(name).make(*args, **kwargs), with its printed progress silenced unless verbose."""
    mod = load(name)
    if verbose:
        return mod.make(*args, **kwargs)
    with quiet():
        return mod.make(*args, **kwargs)


def show(pngs, width=700, max_px=1400):
    """Display one PNG or a list of PNGs inline at `width` screen pixels.

    The paper PNGs are drawn at 150-300 dpi (up to ~5000 px wide). To keep the saved notebooks small, images wider
    than `max_px` are downsampled to `max_px` for display only. The files on disk are left untouched.
    """
    import io
    from IPython.display import Image, display
    from PIL import Image as PILImage
    if isinstance(pngs, (str, os.PathLike)):
        pngs = [pngs]
    for p in pngs:
        im = PILImage.open(p)
        if max_px and im.width > max_px:
            im = im.convert('RGB').resize((max_px, round(im.height * max_px / im.width)), PILImage.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, 'PNG', optimize=True)
            display(Image(data=buf.getvalue(), width=width))
        else:
            display(Image(filename=str(p), width=width))
