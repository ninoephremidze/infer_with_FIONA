"""Share of the optical depth from (z_L, M200) cells where detection still reaches the b = 20 xi_0 cap of pop_rate.py
(B_OK), per LISA grid source and SNR (Paper II, Sec. sidm_collapse: capping b_max at 20 xi_0 underestimates tau by up
to about 20% for the loudest LISA sources). For each grid source (M_tot,z, z_S), xi_core and rho in pop_rate.RHO:
b_max at the grid nodes (largest b with rho^2 d_det >= THR, M200 <= M_TAU_MAX), weight dn/dlnM (xi_0 (1+z_L))^2
b_max^2 summed over the cells, and the share of the cells whose b_max is the last node b = 20 xi_0. All halos
collapsed (as tau_all). Ported from the check of 2026-12-06 (claude_scratch_tools/sidm_population, A9); the
population weighting (tau per event at sigma/m = 1e6, i.e. all collapsed) is in paper/paper2/numbers_sidm_population.py.

  python scripts/8_populations/pop_cap_share.py
      reads the bgo_pop.py grids in $POP_DIR (default outputs/populations/bgo_pop: tar xzf
      data/paper/populations/bgo_pop.tar.gz -C outputs/populations), writes $POP_CHECK_OUT/pop_cap_share_LISA.npz
      (default data/paper/sidm/) with MS, ZS, RHO and share_xi{0,1}[nM, nZ, nRho]. About a minute.
"""
import os
import sys
import numpy as np
from colossus.lss import mass_function

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pop_rate as PR                                                     # noqa: E402
from infer_with_fiona import paths                                        # noqa: E402

MS = [1e4, 1e5, 1e6, 1e7, 1e8]
ZS = [1, 3, 6, 10, 15, 20]
DST = os.environ.get('POP_CHECK_OUT', str(paths.DATA_DIR / 'paper' / 'sidm'))


def cap_share(m, zs, xi):
    S = PR.load_source('LISA', m, zs, xi)
    M = S[0]['M200']; bx = S[0]['b_xi0']; kb = bx <= PR.B_OK; bx = bx[kb]
    D = np.nan_to_num(np.array([s['d_det'] for s in S])[..., kb])
    ok = np.array([s['done'] for s in S]) & (M[None, :] <= PR.M_TAU_MAX)
    dn = np.array([mass_function.massFunction(M * PR.COSMO.h, float(s['z_L']), mdef='200c', model='tinker08',
                                              q_out='dndlnM') for s in S])
    g = np.array([(s['xi0_pc'] * (1 + float(s['z_L']))) ** 2 for s in S])
    out = []
    for rho in PR.RHO:
        det = (D * rho ** 2 >= PR.THR) & ok[..., None]
        kmax = np.where(det.any(-1), det.shape[-1] - 1 - np.argmax(det[..., ::-1], -1), -1)
        bm = np.where(kmax >= 0, bx[np.clip(kmax, 0, None)], 0.)          # b_max at the grid nodes
        w = np.nan_to_num(dn * g * bm ** 2)
        out.append(w[kmax == len(bx) - 1].sum() / max(w.sum(), 1e-300))
    return np.array(out)


if __name__ == '__main__':
    res = dict(MS=np.array(MS), ZS=np.array(ZS, float), RHO=PR.RHO)
    for xi in (0, 1):
        res[f'share_xi{xi}'] = np.array([[cap_share(m, zs, xi) for zs in ZS] for m in MS])
        print(f'xi_core {xi}: largest share over the grid sources and SNRs {res[f"share_xi{xi}"].max():.2f}')
    os.makedirs(DST, exist_ok=True)
    fn = f'{DST}/pop_cap_share_LISA.npz'
    np.savez_compressed(fn, **res)
    print('wrote', fn)
