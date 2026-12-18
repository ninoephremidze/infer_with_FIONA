"""Population version of plot_measure.py: forecast two-sided measurements of sigma/m from the number and the lens
masses of LISA events lensed by collapsed SIDM halos over a 4-yr mission, for the Klein+16 seed models
(forecast_measure_pop.py): 68% (bars) and 95% (thin bars) Asimov intervals, 'rate+mass' likelihood, at the tau-weighted
median <v> of the lensing halos (pop_rate.py), for true sigma/m = 50, 300 cm^2/g (dotted lines),
xi_core = 0 (solid, filled) and 1 (dashed, open), one panel. Gray band: sigma/m = 1e2-1e4 cm^2/g favored by flux ratios (Gilman, Petraki+26, at ~10 km/s; velocity not shown).

Paper II, Fig. sidm_collapse_sigma_measure_population. Inputs (committed, data/paper/populations/):
forecast_measure_pop.npz (scripts/8_populations/forecast_measure_pop.py) and pop_rate_LISA_xi{0,1}.npz (pop_rate.py,
slimmed). Writes outputs/figures/paper/sidm_collapse_sigma_measure_population.{png,pdf}. See paper/README.md."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase


class VBar(HandlerBase):
    """Legend handle: a vertical bar, thick (68%) or thin with end caps (95%), as drawn in the panels."""
    def __init__(self, lw, caps):
        super().__init__(); self.lw, self.caps = lw, caps

    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        x = xd + w / 2
        a = [Line2D([x, x], [yd - 0.15 * h, yd + 1.15 * h], color='k', lw=self.lw, solid_capstyle='butt', transform=trans)]
        if self.caps:
            a += [Line2D([x - 0.18 * w, x + 0.18 * w], [y, y], color='k', lw=0.8, transform=trans)
                  for y in (yd - 0.15 * h, yd + 1.15 * h)]
        return a

from infer_with_fiona import paths
D = paths.DATA_DIR / 'paper' / 'populations'
os.makedirs(paths.FIGURES_DIR / 'paper', exist_ok=True)
OUT = str(paths.FIGURES_DIR / 'paper' / 'sidm_collapse_sigma_measure_population')
PUB = {'font.size': 7, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
       'xtick.top': True, 'ytick.right': True}
POPS = [('popIII', 'light seeds (popIII)', 'navy'), ('Q3_nod', 'heavy seeds, no delays (Q3_nod)', 'teal'),
        ('Q3_d', 'heavy seeds, delays (Q3_d)', 'darkgoldenrod')]          # as sidm_probes_population
F = np.load(D / 'forecast_measure_pop.npz')
R = {xi: np.load(D / f'pop_rate_LISA_xi{xi}.npz') for xi in (0, 1)}


def vmed(xi, model, st):
    P = R[xi]; k = [k for k in P.files if k.startswith(model + ' ') and k.endswith('__v_med')][0]
    return float(np.exp(np.interp(np.log(st), np.log(P['SM']), np.log(P[k]))))


def make():
    """Draw the figure, write the PNG and PDF, and return the matplotlib figure."""
    with plt.rc_context(PUB):
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        ax.axhspan(100, 1e4, color='0.85', alpha=0.6, lw=0, zorder=0)        # sigma/m favored by flux ratios (at ~10 km/s)
        for st in (50, 300):
            ax.axhline(st, color='0.6', lw=0.6, ls=':')
            for xi, ls, mfc in ((0, '-', None), (1, '--', 'white')):
                for ib, (model, lab, col) in enumerate(POPS):
                    q = F[f'{model}_xi{xi}_s{st:g}_rate_mass'][:5]                   # Asimov 2.5, 16, 50, 84, 97.5
                    v = vmed(xi, model, st) * (0.985, 1.0, 1.015)[ib]                # small offset for clarity
                    ax.plot([v, v], [q[0], q[4]], color=col, lw=0.7, ls=ls)
                    ax.plot([v, v], [q[0], q[4]], ls='none', marker='_', color=col, ms=4, mew=0.8)
                    ax.plot([v, v], [q[1], q[3]], color=col, lw=2.2, solid_capstyle='butt', alpha=1.0 if xi == 0 else 0.45)
                    ax.plot(v, q[2], 'o', color=col, ms=2.8, mew=0.8, mfc=mfc or col)
        ax.set(xscale='log', yscale='log', xlim=(38, 52), ylim=(5, 1e5), xlabel=r'$\langle v\rangle$ [km s$^{-1}$]',
               ylabel=r'$\sigma/m$ [cm$^2$ g$^{-1}$]')
        ax.set_xticks([40, 45, 50]); ax.set_xticklabels(['40', '45', '50']); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        hs = [Line2D([], [], color=c, lw=2) for _, _, c in POPS]
        labs = [f'LISA {l}' for _, l, _ in POPS]
        h68, h95 = Line2D([], []), Line2D([], [])
        hs += [Line2D([], [], color='k', lw=1.4, ls='-', marker='o', ms=2.8),
               Line2D([], [], color='k', lw=1.0, ls='--', marker='o', ms=2.8, mfc='white'),
               h68, h95, Line2D([], [], color='0.6', ls=':', lw=0.8), plt.Rectangle((0, 0), 1, 1, facecolor='0.85', alpha=0.6, lw=0)]
        labs += [r'$\xi_{\rm core}=0$', r'$\xi_{\rm core}=1$', '68% interval', '95% interval', r'true $\sigma/m$',
                 'favored by flux ratios']
        fig.legend(hs, labs, handler_map={h68: VBar(2.2, False), h95: VBar(0.7, True)}, frameon=False, loc='upper center',
                   ncol=2, bbox_to_anchor=(0.55, 1.22), handlelength=1.8, columnspacing=1.0)
        fig.tight_layout()
        fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
    print('wrote', OUT + '.png')
    return fig


if __name__ == '__main__':
    make()
