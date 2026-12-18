"""Copy the pop_rate.py outputs that the population checks of Paper II need (paper/paper2/numbers_sidm_population.py)
into small compressed files in data/paper/sidm/.

  python scripts/8_populations/slim_pop_checks.py
      reads $POP_OUT_DIR/pop_rate_{LIGO,LISA}_xi{0,1}.npz            (pop_rate.py --pop, defaults)
            $POP_OUT_DIR/pop_rate_LISA_xi{0,1}_mcut1e10.npz           (M_TAU_MAX=1e10 OUT_TAG=_mcut1e10 pop_rate.py LISA <xi> --pop)
      writes data/paper/sidm/pop_rate_grid_{LIGO,LISA}_xi{0,1}.npz    SM, RHO, grid_MS, grid_ZS, grid_T (full arrays):
                                                                      all that pop_rate.event_tau needs for tau per event
             data/paper/sidm/pop_rate_mcut1e10_LISA.npz               per population: <label>__sig_lim, __v_lim, __N, SM
$POP_OUT_DIR defaults to outputs/populations, $POP_CHECK_OUT to data/paper/sidm.
"""
import os
import numpy as np
from infer_with_fiona import paths

SRC = os.environ.get('POP_OUT_DIR', str(paths.OUTPUTS_DIR / 'populations'))
DST = os.environ.get('POP_CHECK_OUT', str(paths.DATA_DIR / 'paper' / 'sidm'))

if __name__ == '__main__':
    os.makedirs(DST, exist_ok=True)
    for det in ('LIGO', 'LISA'):
        for xi in (0, 1):
            R = np.load(f'{SRC}/pop_rate_{det}_xi{xi}.npz')
            fn = f'{DST}/pop_rate_grid_{det}_xi{xi}.npz'
            np.savez_compressed(fn, SM=R['SM'], RHO=R['RHO'], grid_MS=R['grid_MS'], grid_ZS=R['grid_ZS'],
                                grid_T=R['grid_T'])
            print(f'{fn}: {os.path.getsize(fn) / 1e6:.2f} MB')
    out = {}
    for xi in (0, 1):
        R = np.load(f'{SRC}/pop_rate_LISA_xi{xi}_mcut1e10.npz')
        out[f'xi{xi}__SM'] = R['SM']
        for lab in sorted({k[:-3] for k in R.files if k.endswith('__N')}):
            for q in ('sig_lim', 'v_lim', 'N'):
                out[f'xi{xi}__{lab}__{q}'] = R[f'{lab}__{q}']
    fn = f'{DST}/pop_rate_mcut1e10_LISA.npz'
    np.savez_compressed(fn, **out)
    print(f'{fn}: {os.path.getsize(fn) / 1e3:.0f} kB')
