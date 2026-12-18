"""Paper II, Fig. lens_posteriors_2x2 (fig:bayesian_lenses): lens-parameter posteriors of the LIGO benchmark, y = 0.3.

  (a) NFW, kappa = 8, M_Lz = 1000 Msun     (b) collapsed SIDM (G26), xi_core = 0, M_Lz = 100 Msun
  (c) ULA soliton, r_s^ULA = 0.5, M_Lz = 1000 Msun     (d) PBH, M_Lz = 100 Msun
Black lines and squares: injected values. Contours at 68% and 95%.

Inputs (committed, results/posteriors/fiona/):
  NFW_glworia_repro_mlz1000_kappa8_y0.3_..._0.npz, SIDM_glworia_repro_mlz100_xi0_y0.3_..._0.npz,
  ULA_glworia_repro_mlz1000_rs0.5_y0.3_..._0.npz, PBH_glworia_repro_mlz100_y0.3_..._0.npz
Writes the four panels to outputs/figures/paper/lens_posteriors_2x2_panels/ and the composite to
outputs/figures/paper/lens_posteriors_2x2.png.

Ports of the scratch plot_nfw_corner.py, plot_sidm_corner.py (XI=0), plot_ula_rs05_corner.py (with the
r_s -> r_s^ULA relabel of relabel.py, Fisher overlay off as in the paper) and plot_pbh_corner_small.py, and of
compose_2x2.py. The panels keep their pixel scale: all posterior squares are 379 px at 200 dpi (the 2-parameter PBH
corner is drawn on a canvas 379/524 of the 7.2-in one).
"""
from pathlib import Path

import corner
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from _posteriors import FIG, LENS_FIG_IN, BINS_1D, CORNER_STYLE as STYLE, load

PANELS = FIG / 'lens_posteriors_2x2_panels'
XI = 0
LABEL_M = r'$\log_{10}(M_{Lz}/M_\odot)$'


def corner_panel(s, labels, col, rng, truth, out, lim=None, size=LENS_FIG_IN, extra=None):
    fig = plt.figure(figsize=(size, size))
    fig = corner.corner(s, labels=labels, color=col, fill_contours=True, range=rng, fig=fig,
                        label_kwargs=dict(fontsize=15), hist_kwargs=dict(density=True, lw=1.8, color=col), **STYLE)
    n = s.shape[1]
    A = np.array(fig.axes).reshape(n, n)
    for i in range(n):
        A[i, i].hist(s[:, i], bins=BINS_1D, range=rng[i], density=True, histtype='stepfilled', color=col,
                     alpha=0.25, lw=0)
        A[i, i].set_ylim(0, 1.05 * max(pp.get_xy()[:, 1].max() for pp in A[i, i].patches))
    if lim is not None:
        for i in range(n):
            for j in range(i + 1):
                A[i, j].set_xlim(lim[j])
                if j < i:
                    A[i, j].set_ylim(lim[i])
    if extra is not None:
        extra(A)
    corner.overplot_lines(fig, truth, color='black', lw=1.2)
    corner.overplot_points(fig, [truth], marker='s', color='black', ms=6)
    fig.savefig(out, bbox_inches='tight', dpi=200)
    plt.close(fig)


def make(out_dir=None):
    """Draw the four panels into <out_dir>/lens_posteriors_2x2_panels/ and the composite into
    <out_dir>/lens_posteriors_2x2.png (default out_dir outputs/figures/paper/). Returns (PNG path, canvas size)."""
    out = FIG if out_dir is None else Path(out_dir)
    panels_dir = out / PANELS.name
    panels_dir.mkdir(parents=True, exist_ok=True)

    # (a) NFW, kappa = 8, M_Lz = 1000: axes end at the prior edges kappa = 10 and M_Lz = 2000 Msun
    post, _ = load('NFW', 8, mlz=1000)
    s = np.column_stack([post['lp'], post['y'], np.log10(post['MLz'])])
    rng = [(a.min(), a.max()) for a in s.T]
    PAD = 0.3                                                     # fraction of the sample range
    lim = [(s[:, 0].min() - PAD * np.ptp(s[:, 0]), 10.0),
           (s[:, 1].min() - PAD * np.ptp(s[:, 1]), s[:, 1].max() + PAD * np.ptp(s[:, 1])),
           (s[:, 2].min() - PAD * np.ptp(s[:, 2]), np.log10(2000.0))]
    corner_panel(s, [r'$\kappa$', r'$y$', LABEL_M], 'tab:pink', rng, [8.0, 0.3, 3.0], panels_dir / 'nfw_lens.png', lim)

    # (b) collapsed SIDM, xi_core = XI, M_Lz = 100: xi_core axis = prior [0, 1]
    post, _ = load('SIDM', XI, mlz=100)
    s = np.column_stack([post['lp'], post['y'], np.log10(post['MLz'])])
    rng = [(0.0, 1.0)] + [(a.min(), a.max()) for a in s.T[1:]]
    PAD = 0.15
    lim = [(0.0, 1.0)] + [(a.min() - PAD * np.ptp(a), a.max() + PAD * np.ptp(a)) for a in s.T[1:]]
    corner_panel(s, [r'$\xi_{\rm core}$', r'$y$', LABEL_M], 'tab:blue', rng, [float(XI), 0.3, 2.0],
                 panels_dir / f'sidm_lens_xi{XI}.png', lim, extra=lambda A: A[2, 0].set_xticks([0.25, 0.5, 0.75]))

    # (c) ULA soliton, r_s^ULA = 0.5, M_Lz = 1000: r_s axis = prior [0, 1] (no axis limits beyond the ranges)
    post, _ = load('ULA', 0.5, mlz=1000)
    s = np.column_stack([post['lp'], post['y'], np.log10(post['MLz'])])
    rng = [(0.0, 1.0), (s[:, 1].min(), s[:, 1].max()), (s[:, 2].min(), s[:, 2].max())]
    corner_panel(s, [r'$r_s^{\rm ULA}$', r'$y$', LABEL_M], 'tab:purple', rng, [0.5, 0.3, np.log10(1000.0)],
                 panels_dir / 'ula_lens.png')

    # (d) PBH, M_Lz = 100, on a canvas 379/524 of the 7.2-in one
    post, _ = load('PBH', mlz=100)
    s = np.column_stack([post['y'], np.log10(post['MLz'])])
    rng = [(a.min(), a.max()) for a in s.T]
    corner_panel(s, [r'$y$', LABEL_M], 'tab:brown', rng, [0.3, 2.0], panels_dir / 'pbh_lens_small.png',
                 size=LENS_FIG_IN * 379.0 / 524.0)

    # composite, in the order of the mass-scan grid
    panels = [(panels_dir / 'nfw_lens.png', '(a) NFW'), (panels_dir / f'sidm_lens_xi{XI}.png', '(b) Collapsed SIDM'),
              (panels_dir / 'ula_lens.png', '(c) ULA'), (panels_dir / 'pbh_lens_small.png', '(d) PBH')]
    ims = [Image.open(f).convert('RGB') for f, _ in panels]
    C = max(max(im.width, im.height) for im in ims[:3]); GAP = 40
    W = 2 * C + GAP; canvas = Image.new('RGB', (W, W), 'white')
    pos = []
    for k, im in enumerate(ims):
        r, c = divmod(k, 2); x0, y0 = c * (C + GAP), r * (C + GAP)
        if k == 3:   # centre the smaller PBH corner in its cell
            x, y = x0 + (C - im.width) // 2, y0 + (C - im.height) // 2
        else:        # top-left aligned
            x, y = x0, y0
        canvas.paste(im, (x, y)); pos.append((x0, y0))
    fig = plt.figure(figsize=(W / 200, W / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(np.asarray(canvas)); ax.axis('off')
    for (x0, y0), (_, t) in zip(pos, panels):
        ax.text(x0 + C - 15, y0 + 15, t, ha='right', va='top', fontsize=20)
    fig.savefig(out / 'lens_posteriors_2x2.png', dpi=200)
    plt.close(fig)
    return out / 'lens_posteriors_2x2.png', canvas.size


if __name__ == '__main__':
    print('wrote', *make())
