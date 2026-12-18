"""Extended post-processing of the collapsed-SIDM detectability scan: FIONA (post_collapse.py output, unchanged) where
it converged, bGO (bgo_collapse.py, all images kept) elsewhere where w'max >= W_BGO, on the grid of the bGO runs
(LIGO M200 1e2-10^10.5, LISA 1e3-1e11). tau over M200 <= M_TAU_MAX = 3.2e10 Msun, the range of the paper's CDM
optical depth. Writes post/post_collapse_<NAME>_xi<XI>.npz with the keys rate_bound.py / forecast_measure.py read,
plus src ('F' FIONA, 'G' bGO, '-' none) and, on the overlap (FIONA converged, w'max >= W_BGO), the bGO b_max for
validation (val__<crit>).

  python scripts/7_sidm_collapse/post_ext.py SMBHB_1e5 0
      reads data/sidm_collapse/post_collapse_<NAME>_xi<XI>.npz and $COLLAPSE_BGO/bgo_<NAME>_xi<XI>_z{0..4}.npz
      (default outputs/sidm_collapse/bgo), writes $COLLAPSE_POST_EXT/post_collapse_<NAME>_xi<XI>.npz
      (default data/paper/sidm_collapse_ext, the shipped input of paper/paper2/sidm_collapse_detect_psdfix.py)

LISA_RHO2_SCALE: only for bgo LISA files made with the lisa_psd of 2026-12-04 to 2026-12-17 (20/3 fix, no 4/5
inclination average), such as the paper's (2026-12-05): set LISA_RHO2_SCALE=0.8. bgo files made with the current
lisa_psd (4/5 included) need no rescale: leave it unset. The FIONA post (post_collapse.py) is already on the current
normalisation (PSD_RESCALE=5.333333333333333 for pre-2026-12-04 raw scans).
"""
import os, sys, glob
import numpy as np
NAME, XI = sys.argv[1], int(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__))
from infer_with_fiona import paths
BGO = os.environ.get('COLLAPSE_BGO', str(paths.OUTPUTS_DIR / 'sidm_collapse' / 'bgo'))
OUT = os.environ.get('COLLAPSE_POST_EXT', str(paths.DATA_DIR / 'paper' / 'sidm_collapse_ext'))
sys.path.insert(0, os.path.join(HERE, '..', '6_cdm_halos'))
sys.argv = sys.argv[:1]
import fiona_cdm_rate_post as CP
from colossus.cosmology import cosmology
from colossus.lss import mass_function
from astropy.cosmology import Planck18 as COSMO
cosmology.setCosmology('planck18')
W_BGO = float(os.environ.get('W_BGO', 100.0))
M_TAU_MAX = float(os.environ.get('M_TAU_MAX', 3.2e10))
B_OK = 20.0
V = 1                                                    # bGO variant: all images kept

P = dict(np.load(f'{paths.DATA_DIR}/sidm_collapse/post_collapse_{NAME}_xi{XI}.npz'))
BG = [dict(np.load(f'{BGO}/bgo_{NAME}_xi{XI}_z{z}.npz', allow_pickle=True)) for z in range(5)]
M = BG[0]['M200']; zl = np.array([float(b['z_L']) for b in BG]); bx = BG[0]['b_xi0']
assert np.allclose(zl, P['z_L'], rtol=1e-6), (zl, P['z_L'])
nz, nm, nb = 5, len(M), len(bx)
io = np.array([int(np.argmin(np.abs(np.log(P['M200'] / m)))) if np.min(np.abs(np.log(P['M200'] / m))) < 1e-6 else -1 for m in M])
zs = float(BG[0]['z_s'])

geo = {k: np.array([b[k] for b in BG]) for k in ('c200', 'kappa', 'rs_pc', 'rF_pc', 'RE_pc', 'xi0_pc', 'wmax')}
dB = {'det': np.array([b['d_det'][..., V] for b in BG]), 'dis': np.array([b['d_dis'][..., V] for b in BG])}
if NAME.startswith('SMBHB') and os.environ.get('LISA_RHO2_SCALE'):   # e.g. 0.8: Robson+19 inclination-averaged SNR
    dB = {k: v * float(os.environ['LISA_RHO2_SCALE']) for k, v in dB.items()}   # (bGO Delta chi^2 ~ rho^2, exact)
done_B = np.array([b['done'] for b in BG])
d_det = np.full((nz, nm, nb), np.nan); conv_det = np.zeros((nz, nm, nb), bool)
src = np.full((nz, nm), '-', dtype='<U1')
chiS = COSMO.comoving_distance(zs).value
xg = np.concatenate([[0.0], COSMO.comoving_distance(zl).value / chiS, [1.0]])
lnM = np.log(M)
dndlnM = np.array([mass_function.massFunction(M * COSMO.h, z, mdef='200c', model='tinker08', q_out='dndlnM')
                   * COSMO.h ** 3 for z in zl])
out = dict(M200=M, z_L=zl, b_xi0=bx, z_s=zs, w_bgo=W_BGO, m_tau_max=M_TAU_MAX, **geo)
lines = []
for crit in ('det_3sig', 'det_5sig', 'dis_3sig', 'dis_5sig'):
    kind, thr = crit[:3], float(P[f'{crit}__thr'])
    bm = np.zeros((nz, nm)); fl = np.full((nz, nm), 9); val = np.full((nz, nm), np.nan)
    for iz in range(nz):
        for i in range(nm):
            j = io[i]
            fiona_ok = j >= 0 and P[f'{crit}__flag'][iz, j] != 9
            bgo_ok = done_B[iz, i] and geo['wmax'][iz, i] >= W_BGO
            if bgo_ok:
                S = dB[kind][iz, i]; ok = np.isfinite(S) & (bx <= B_OK)
                if ok.sum() >= 2:
                    bB, fB = CP.crossing(bx[ok], S[ok], thr, True)
                else:
                    bgo_ok = False
            if fiona_ok and bgo_ok and P[f'{crit}__flag'][iz, j] == 1 and bB > P[f'{crit}__b_max'][iz, j]:
                fiona_ok = False                 # FIONA b_max only a lower limit (b cap); validated bGO value used
            if fiona_ok:
                bm[iz, i], fl[iz, i] = P[f'{crit}__b_max'][iz, j], P[f'{crit}__flag'][iz, j]
                if bgo_ok and fl[iz, i] == 0:
                    val[iz, i] = bB
                if crit == 'det_3sig':
                    src[iz, i] = 'F'; d_det[iz, i] = P['d_det'][iz, j]; conv_det[iz, i] = P['conv_det'][iz, j]
            elif bgo_ok:
                bm[iz, i], fl[iz, i] = bB, fB
                if crit == 'det_3sig':
                    src[iz, i] = 'G'; d_det[iz, i] = dB['det'][iz, i]; conv_det[iz, i] = np.isfinite(dB['det'][iz, i]) & (bx <= B_OK)
            if M[i] > M_TAU_MAX:
                bm[iz, i], fl[iz, i] = 0.0, 7
    integ = np.nan_to_num(np.where(fl >= 7, 0.0, dndlnM * np.pi * (bm * geo['xi0_pc'] * 1e-6 * (1 + zl[:, None])) ** 2))
    per_z = np.trapezoid(integ, lnM, axis=1)
    tau = np.trapezoid(np.concatenate([[0.0], per_z, [0.0]]), xg * chiS)
    dtau = np.trapezoid(np.vstack([np.zeros(nm), integ, np.zeros(nm)]), xg * chiS, axis=0)
    out.update({f'{crit}__b_max': bm, f'{crit}__flag': fl, f'{crit}__tau': tau, f'{crit}__dtau_dlnM': dtau,
                f'{crit}__thr': thr, f'val__{crit}': val})
    ov = np.isfinite(val) & (bm > 0)
    rel = np.abs(val[ov] / bm[ov] - 1) if ov.any() else np.array([np.nan])
    capped = (fl == 1) & (bm > 0)
    tcap = np.trapezoid(np.concatenate([[0.0], np.trapezoid(np.where(capped, integ, 0), lnM, axis=1), [0.0]]), xg * chiS)
    lines.append(f'  {crit}: tau {tau:.3g} (FIONA-only post {float(P[f"{crit}__tau"]):.3g}); unconverged cells (M<=cut) '
                 f'{int(((fl == 9) & (M <= M_TAU_MAX)[None]).sum())}; from b_max at the b cap {tcap / max(tau, 1e-300):.0%}; '
                 f'validation bGO vs FIONA b_max (FIONA uncapped) on {int(ov.sum())} cells: median |rel| {np.median(rel):.3f}, max {np.max(rel):.3f}')
out.update(d_det=d_det, conv_det=conv_det, src=src)
os.makedirs(OUT, exist_ok=True)
np.savez(f'{OUT}/post_collapse_{NAME}_xi{XI}.npz', **out)
print(f'===== {NAME} xi_core {XI}: cells F {int((src == "F").sum())}, G {int((src == "G").sum())}, none {int((src == "-").sum())} '
      f'(of which M <= cut: {int(((src == "-") & (M <= M_TAU_MAX)[None]).sum())})')
print('\n'.join(lines))
dt = out['det_3sig__dtau_dlnM']
print('  det_3sig dtau/dlnM / peak:', ' '.join(f'{x:.2f}' for x in dt / max(dt.max(), 1e-300)))
print('  log10 M200             :', ' '.join(f'{x:.2f}' for x in np.log10(M)))
