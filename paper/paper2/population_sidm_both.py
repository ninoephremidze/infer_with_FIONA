"""Combined LIGO + LISA population figure for lensing by collapsed SIDM halos (trial; plot_ligo_population.py and
plot_lisa_population.py are the separate versions). (a) tau per event at sigma/m = 1e2 cm^2/g, xi_core = 0, against z_S
(log): GWTC events (points), O4/A+ forecasts and LISA seed models (median and 16-84% of events in equal-count z_S bins).
(b) N_lens against sigma/m, xi_core = 0 (solid) and 1 (dashed).

Paper II, Fig. population_sidm_both. Inputs (committed, data/paper/populations/): pop_rate_{LIGO,LISA}_xi{0,1}.npz
(scripts/8_populations/pop_rate.py, slimmed by slim_pop_rate.py: panel (a) uses the source grid at sigma/m = 1e2 only),
and via scripts/8_populations/populations.py gwtc_cumulative.json, rho_max_{o4,aplus}.npz and lisa_catalog_*.npz.
Writes outputs/figures/paper/population_sidm_both.{png,pdf}. See paper/README.md."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from infer_with_fiona import paths
sys.path.insert(0, str(paths.REPO_ROOT / 'scripts' / '8_populations'))
import pop_rate as PR
import populations as P

D = paths.DATA_DIR / 'paper' / 'populations'
os.makedirs(paths.FIGURES_DIR / 'paper', exist_ok=True)
OUT = str(paths.FIGURES_DIR / 'paper' / 'population_sidm_both')
STAU, SMIN, SMAX, ZGRID_LIGO = 1e2, 0.7, 1e3, 1.2
LIGO = [('GWTC observed', 'LIGO GWTC (273 observed)', 'salmon'), ('O4 forecast, 1 yr', 'LIGO O4, 1 yr (46)', '0.45'),
        ('A+ forecast, 1 yr', 'LIGO A+, 1 yr (750)', 'k')]           # LIGO in greys, LISA in colour
LISA = [('popIII', 'LISA light seeds, popIII (211)', 'navy'), ('Q3_nod', 'LISA heavy seeds, no delays, Q3_nod (473)', 'teal'),
        ('Q3_d', 'LISA heavy seeds, delays, Q3_d (32)', 'darkgoldenrod')]
KEY = '{} (Klein+16 catalog), 4 yr'
R = {(d, xi): np.load(D / f'pop_rate_{d}_xi{xi}.npz') for d in ('LIGO', 'LISA') for xi in (0, 1)}
SM = R[('LIGO', 0)]['SM']
assert np.allclose(R[('LIGO', 0)]['SM_grid'], SM[int(np.argmin(abs(SM - STAU)))])   # slim grid: SM axis cut to STAU
IT = 0
grid = lambda d: {k[5:]: R[(d, 0)][k] for k in R[(d, 0)].files if k.startswith('grid_')}
pops = {'GWTC observed': P.gwtc_events(), 'O4 forecast, 1 yr': P.ligo_forecast('o4'),
        'A+ forecast, 1 yr': P.ligo_forecast('aplus')}
pops.update({m: P.lisa_catalog(m) for m, _, _ in LISA})
tau = {}
for k, Q in pops.items():
    G = grid('LISA' if k in dict((m, 0) for m, _, _ in LISA) else 'LIGO')
    tau[k] = PR.event_tau(G, Q['m1z'] + Q['m2z'], Q['z'], Q['snr'])[0][:, IT]


def wpct(x, w, q):
    i = np.argsort(x); c = np.cumsum(w[i]); c /= c[-1]
    return np.interp(np.asarray(q) / 100, c, x[i])


def band(ax, z, t, w, col, lab, nb=10, zmax=None):
    if zmax is not None:
        k = z <= zmax; z, t, w = z[k], t[k], w[k]
    e = wpct(z, w, np.linspace(0, 100, nb + 1)); e[-1] += 1e-9
    k = np.digitize(z, e) - 1
    zc, q = [], []
    for i in range(nb):
        s = k == i
        if s.sum() >= 5:
            zc.append(wpct(z[s], w[s], 50)); q.append(wpct(t[s], w[s], [16, 50, 84]))
    q = np.array(q)
    ax.fill_between(zc, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
    ax.plot(zc, q[:, 1], color=col, lw=1.4, label=lab)


def make():
    """Draw the figure, write the PNG and PDF, and return the matplotlib figure."""
    with plt.rc_context({'font.size': 7, 'axes.labelsize': 8, 'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True}):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
        for k, lab, col in LIGO:
            Q = pops[k]
            if k.startswith('GWTC'):
                a1.scatter(Q['z'], tau[k], s=4, color=col, lw=0, alpha=0.6, label=lab)
            else:
                band(a1, Q['z'], tau[k], np.ones_like(Q['z']), col, lab, nb=6 if 'O4' in k else 10, zmax=ZGRID_LIGO)
        for m, lab, col in LISA:
            band(a1, pops[m]['z'], tau[m], pops[m]['w'], col, lab)
        a1.set(xscale='log', yscale='log', xlim=(0.04, 25), xlabel=r'source redshift $z_S$',
               ylabel=r'$\tau$ per event at $\sigma/m=10^2\,$cm$^2\,$g$^{-1}$')
        a1.text(0.04, 0.95, r'(a) $\xi_{\rm core}=0$', transform=a1.transAxes, va='top')
        a1.text(0.09, 3e-5, 'LIGO', fontsize=8, ha='center', color='0.3')
        a1.text(1.0, 1.5e-3, 'LISA', fontsize=8, ha='center', color='0.3')
        for (d, lst) in (('LIGO', LIGO), ('LISA', LISA)):
            for k, lab, col in lst:
                key = k if d == 'LIGO' else KEY.format(k)
                for xi, ls in ((0, '-'), (1, '--')):
                    a2.plot(SM, R[(d, xi)][key + '__N'], color=col, ls=ls, lw=(1.5 if d == 'LISA' else 1.3) if xi == 0 else 0.8)
        a2.axhline(3, color='0.4', lw=0.9, ls=':')
        a2.text(0.8, 4.0, r'$N_{\rm lens}=3$', color='0.4', fontsize=7, va='bottom')
        a2.set(xscale='log', yscale='log', xlim=(SMIN, SMAX), ylim=(1e-5, 5e2), xlabel=r'$\sigma/m$ [cm$^2$ g$^{-1}$]',
               ylabel=r'expected lensed events $N_{\rm lens}$')
        a2.text(0.04, 0.95, '(b)', transform=a2.transAxes, va='top')
        a2.legend([plt.Line2D([], [], color='0.4', lw=1.5, ls='-'), plt.Line2D([], [], color='0.4', lw=0.8, ls='--')],
                  [r'$\xi_{\rm core}=0$', r'$\xi_{\rm core}=1$'], loc='lower right', fontsize=6.5, frameon=False)
        h, l = a1.get_legend_handles_labels()
        fig.tight_layout()
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=2, fontsize=6.5, frameon=False)
        fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
    print('wrote', OUT + '.png')
    return fig


if __name__ == '__main__':
    make()
