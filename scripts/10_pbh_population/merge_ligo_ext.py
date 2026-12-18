"""Merge the LIGO PBH grid extension ($PBH_POP_DIR/pbh_dchi2_LIGO_M*_z*_ext.npz, MASS_EXT=1: M_Lz 1.3e5-1e11) into the original
grids (M_Lz 1-1e5). Originals are copied to $PBH_POP_DIR/before_ext/ first. Checks that y grid and SNR normalization agree and
that Delta chi^2 is continuous across the join (both ends deep in geometric optics)."""
import glob, os, shutil
import numpy as np
from infer_with_fiona import paths
POP = os.environ.get('PBH_POP_DIR', str(paths.OUTPUTS_DIR / 'pbh_population' / 'pop'))
os.makedirs(f'{POP}/before_ext', exist_ok=True)
for e in sorted(glob.glob(f'{POP}/pbh_dchi2_LIGO_M*_z*_ext.npz')):
    o = e.replace('_ext.npz', '.npz')
    A, B = dict(np.load(o)), dict(np.load(e))
    assert np.allclose(A['y'], B['y']) and np.isclose(float(A['snr']), float(B['snr']))
    assert not np.isnan(B['dchi2']).any(), f'{e}: extension incomplete'
    if A['M_Lz'].max() > 1.01e5:
        print('already merged:', os.path.basename(o)); continue
    jump = np.nanmax(np.abs(np.log(B['dchi2'][0] / A['dchi2'][-1])))
    shutil.copy(o, f'{POP}/before_ext/' + os.path.basename(o))
    np.savez(o, M_Lz=np.r_[A['M_Lz'], B['M_Lz']], y=A['y'], dchi2=np.r_[A['dchi2'], B['dchi2']],
             rho_L=np.r_[A['rho_L'], B['rho_L']], z_s=A['z_s'], snr=A['snr'])
    print(f'merged {os.path.basename(o)}: M_Lz {A["M_Lz"][0]:.3g}-{B["M_Lz"][-1]:.3g}, max |ln| jump at join {jump:.3f}, '
          f'dchi2(y=1) at 1e5 / 1e8 / 1e11: ' + ' '.join(
              f'{np.interp(1.0, A["y"], d):.3g}' for d in (A['dchi2'][-1], B['dchi2'][np.argmin(abs(B["M_Lz"] - 1e8))],
                                                             B['dchi2'][-1])))
