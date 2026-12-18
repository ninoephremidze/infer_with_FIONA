"""tau per unit f_PBH (paper Eq. pbh_tau, notebook 04 cell 15) from a Delta chi^2(M_Lz, y) grid:
tau1(M_PBH) = (3/2) Om_DM H0^2/c int dz (1+z)^2 D_L D_LS / (D_S H(z)) y_max^2(M_PBH (1+z)), y_max from a threshold."""
import sys, numpy as np
from colossus.cosmology import cosmology
H0, OM = 70.0, 0.3
cosmo = cosmology.setCosmology('paper_flat70', {'flat': True, 'H0': H0, 'Om0': OM, 'Ob0': 0.0486, 'sigma8': 0.8159, 'ns': 0.9667})
OM_DM, C_KMS = OM - 0.0486, 299792.458


def y_max(DY, DX2, thr):
    out = np.zeros(DX2.shape[0]); edge = np.zeros(DX2.shape[0], bool)
    for i in range(DX2.shape[0]):
        k = np.where(DX2[i] >= thr)[0]
        if not len(k): continue
        k = k.max()
        if k == len(DY) - 1: out[i] = DY[-1]; edge[i] = True; continue
        a, b = np.log(DX2[i, k]), np.log(DX2[i, k + 1])
        out[i] = np.exp(np.log(DY[k]) + (np.log(thr) - a) / (b - a) * np.log(DY[k + 1] / DY[k]))
    return out, edge


def tau1(m_pbh, DM, ym, z_S):
    z = np.linspace(1e-4, z_S, 600)[:-1]
    chi, chi_s = cosmo.comovingDistance(0.0, z) / cosmo.h, cosmo.comovingDistance(0.0, z_S) / cosmo.h
    dl, ds, dls = chi / (1 + z), chi_s / (1 + z_S), (chi_s - chi) / (1 + z_S)
    res = []
    for mp in m_pbh:
        y2 = np.nan_to_num(np.interp(np.log(mp * (1 + z)), np.log(DM), ym ** 2, left=np.nan, right=np.nan))
        res.append(1.5 * OM_DM * H0 ** 2 / C_KMS * np.trapezoid((1 + z) ** 2 * dl * dls / ds / cosmo.Hz(z) * y2, z))
    return np.array(res)


if __name__ == '__main__':
    d = np.load(sys.argv[1]); DM, DY, DX2 = d['M_Lz'], d['y'], d['dchi2']; zS = float(d['z_s'])
    MP = [1, 3, 10, 30, 100, 300, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
    for thr in [float(t) for t in sys.argv[2:]]:
        ym, edge = y_max(DY, DX2, thr)
        t = tau1(MP, DM, ym, zS)
        print(f'thr {thr:6.3g}:', ' '.join(f'M{m:g}={v:.2g}' for m, v in zip(MP, t)), '| y_max at grid edge for M_Lz >=',
              f'{DM[edge].min():.3g}' if edge.any() else '-')
