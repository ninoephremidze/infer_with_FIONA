"""Paper II, Section sec:ula, last paragraph: expected numbers of lensed events by ULA halos (soliton in a cored NFW
envelope) in a four-year LISA mission, for the three seed models of the Klein+16 catalogs, at m_a = 1e-20, 1e-19 and
1e-18 eV, compared with the 3 events needed for a 95% exclusion, and the LIGO optical depth per event.

  N_lens = sum_i w_i [1 - exp(-tau_i)] over the detected events of each catalog (scripts/8_populations/pop_tau.py).

Inputs (committed):
  data/paper/populations/pop_tau_ula{1e-20,1e-19,1e-18}_LISA.npz   pop_tau.py ula LISA <m_a> (18 kB each)
  data/paper/ula_detect/final_BBH_30_<m_a>[_bext].npz                LIGO tau per event (as Fig. ula_detect (c))
Upstream: the bgo_pop.py grids with LENS=ula (data/paper/populations/bgo_pop_ula_LISA.tar.gz), see pop_tau.py.
  python paper/paper2/numbers_ula_population.py
"""
import os

import numpy as np

from infer_with_fiona import paths

POP = paths.DATA_DIR / 'paper' / 'populations'
ULA = paths.DATA_DIR / 'paper' / 'ula_detect'
MAS = ['1e-20', '1e-19', '1e-18']
MODELS = ['popIII', 'Q3_d', 'Q3_nod']
LIGO_MAS = ['1e-20', '1e-19', '1e-18', '1e-17', '1e-16', '1e-15', '1e-14']
# values in paper2_dm_constraints.tex (Section sec:ula), for the check below
PAPER = dict(Q3_nod={'1e-20': 0.35, '1e-19': 0.44, '1e-18': 0.02}, others_below=0.08, n_excl=3, tau_ligo=1e-9)


def _lab(model):
    return f'{model} (Klein+16 catalog), 4 yr'


def load():
    """N_lens[m_a][model], n_events[model], mean tau[m_a][model] from the pop_tau.py outputs."""
    N, n, tau = {}, {}, {}
    for ma in MAS:
        d = np.load(POP / f'pop_tau_ula{ma}_LISA.npz')
        N[ma] = {m: float(d[f'{_lab(m)}__N_lens']) for m in MODELS}
        tau[ma] = {m: float(d[f'{_lab(m)}__tau_mean']) for m in MODELS}
        n.update({m: float(d[f'{_lab(m)}__n_events']) for m in MODELS})
    return N, n, tau


def ligo_tau():
    """LIGO benchmark tau per event (one-z_L estimate) per m_a, as in Fig. ula_detect (c)."""
    out = {}
    for ma in LIGO_MAS:
        p = ULA / f'final_BBH_30_{ma}_bext.npz'
        p = p if os.path.exists(p) else ULA / f'final_BBH_30_{ma}.npz'
        out[ma] = float(np.load(p)['ula__tau'][0])
    return out


def make(verbose=True):
    """Compute and print the numbers. Returns (N, n_events, ok)."""
    N, n, tau = load()
    tl = ligo_tau()
    n_excl = -np.log(0.05)                                   # Poisson: P(0 | N) < 5% for N > 3.0
    most = max(n, key=n.get)
    others = max(N[ma][m] for ma in MAS for m in MODELS if m != 'Q3_nod')
    checks = {
        'Q3_nod is the most numerous model': most == 'Q3_nod',
        'Q3_nod N_lens 0.35, 0.44, 0.02': all(round(N[ma]['Q3_nod'], 2) == PAPER['Q3_nod'][ma] for ma in MAS),
        'other models below 0.08': others < PAPER['others_below'],
        '3 events for a 95% exclusion': round(n_excl) == PAPER['n_excl'],
        'all N_lens far below 3': max(N[ma][m] for ma in MAS for m in MODELS) < 0.2 * n_excl,
        'LIGO tau ~ 1e-9 at most': round(np.log10(max(tl.values()))) == np.log10(PAPER['tau_ligo']),
    }
    if verbose:
        print('Expected lensed events by ULA halos in a four-year LISA mission (Klein+16 catalogs)')
        print('m_a [eV]  ' + ''.join(f'{m:>18s}' for m in MODELS))
        print('events    ' + ''.join(f'{n[m]:18.0f}' for m in MODELS))
        for ma in MAS:
            print(f'{ma:8s}  ' + ''.join(f'{N[ma][m]:18.3g}' for m in MODELS)
                  + '   mean tau ' + ', '.join(f'{tau[ma][m]:.1e}' for m in MODELS))
        q = ', '.join(f'{N[ma]["Q3_nod"]:.2f}' for ma in MAS)
        print(f'Q3_nod: {q} for m_a = {", ".join(MAS)} eV (paper: 0.35, 0.44, 0.02)')
        print(f'other two models: at most {others:.3f} (paper: fewer than 0.08)')
        print(f'events needed for a 95% exclusion: -ln 0.05 = {n_excl:.2f} (paper: three)')
        print('LIGO benchmark tau per event: ' + ', '.join(f'{ma}: {t:.2g}' for ma, t in tl.items())
              + ' (paper: ~1e-9)')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return N, n, all(checks.values())


if __name__ == '__main__':
    _, _, ok = make()
    print('all match paper:', ok)
