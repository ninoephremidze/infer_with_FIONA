"""Copy the arrays of pop_rate.py's output that the paper figures read into small compressed files.

  python scripts/8_populations/slim_pop_rate.py      reads $POP_OUT_DIR/pop_rate_{LIGO,LISA}_xi{0,1}.npz
                                                     (default outputs/populations, 12-14 MB each)
                                                     writes data/paper/populations/pop_rate_{LIGO,LISA}_xi{0,1}.npz

Kept: SM, and per population label <k>: <k>__N, __v_lo, __v_hi, __v_med, __n_events, __sig_lim, __v_lim,
__tau_mean_all. For xi_core = 0 also the source grid at the single sigma/m of Fig. population_sidm_both panel (a)
(STAU = 1e2 cm^2/g, the SM node closest to it): grid_MS, grid_ZS, grid_T and grid_V with the SM axis cut to that node
(SM_grid holds its value), which is all pop_rate.event_tau needs for that panel.
"""
import os
import numpy as np
from infer_with_fiona import paths

SRC = os.environ.get('POP_OUT_DIR', str(paths.OUTPUTS_DIR / 'populations'))
DST = os.environ.get('POP_SLIM_OUT', str(paths.DATA_DIR / 'paper' / 'populations'))
STAU = 1e2
PER_POP = ('N', 'v_lo', 'v_hi', 'v_med', 'n_events', 'sig_lim', 'v_lim', 'tau_mean_all')

if __name__ == '__main__':
    os.makedirs(DST, exist_ok=True)
    for det in ('LIGO', 'LISA'):
        for xi in (0, 1):
            R = np.load(f'{SRC}/pop_rate_{det}_xi{xi}.npz')
            SM = R['SM']
            out = dict(SM=SM)
            labels = sorted({k[:-3] for k in R.files if k.endswith('__N')})
            for lab in labels:
                for q in PER_POP:
                    out[f'{lab}__{q}'] = R[f'{lab}__{q}']
            if xi == 0:
                it = int(np.argmin(abs(SM - STAU)))
                out.update(SM_grid=SM[it:it + 1], grid_MS=R['grid_MS'], grid_ZS=R['grid_ZS'],
                           grid_T=R['grid_T'][..., it:it + 1], grid_V=R['grid_V'][..., it:it + 1])
            fn = f'{DST}/pop_rate_{det}_xi{xi}.npz'
            np.savez_compressed(fn, **out)
            print(f'{fn}: {len(labels)} populations, {os.path.getsize(fn) / 1e3:.0f} kB')
