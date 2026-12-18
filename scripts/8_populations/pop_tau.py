"""Population-averaged lensing probability for CDM (NFW) and ULA field halos, the analogue of pop_rate.py without
the collapsed fraction. Per grid source (bgo_pop.py with LENS=nfw or LENS=ula, folders bgo_pop_nfw/, bgo_pop_ula<MA>/):
  tau(rho) = int dchi int dlnM dn/dlnM S(M) pi [b_max(rho) xi_0 (1+z_L)]^2,   M200 <= M_TAU_MAX,
with b_max from the 3 sigma likelihood-ratio test (NFW: 3 lens parameters, Delta chi^2 = 14.16, as Sec. cdm; ULA:
4 parameters, 16.25, as Sec. ula), S(M) = 1 for CDM and the Schive+16 suppression of the mass function for ULA.
Each event of a population gets tau by interpolation in (ln M_tot,z, ln chi(z_S), ln rho), and
N_lens = sum_i w_i [1 - exp(-tau_i)].

  python scripts/8_populations/pop_tau.py ula LISA 1e-19        python scripts/8_populations/pop_tau.py nfw LIGO

Inputs: the bgo_pop.py grids in $POP_DIR (default outputs/populations/bgo_pop_ula<MA> or .../bgo_pop_nfw) and the
event populations of populations.py (data/paper/populations/). Writes $POP_OUT_DIR/pop_tau_<ula<MA>|nfw>_<DET>.npz
(default outputs/populations, 18 kB). Takes about a minute per m_a for LISA.

Paper II (Section sec:ula, expected lensed events in a four-year LISA mission for ULA halos) uses LISA with
m_a = 1e-20, 1e-19, 1e-18 eV. The grids of the paper (2026-12-08) are shipped in
data/paper/populations/bgo_pop_ula_LISA.tar.gz and the outputs in data/paper/populations/pop_tau_ula<MA>_LISA.npz.
To make the grids anew (one job per source, 30 sources per m_a, see paper/README.md):
  LENS=ula MA=1e-19 W_BGO=300 SPAN_NARROW=0 POP_OUT=outputs/populations/bgo_pop_ula1e-19 \
      sbatch -J bpu_LISA_M1e6_z3 slurm/bgo_pop_src.sh LISA 1e6 3 0
The ULA grids are normalized to rho = 1 like the SIDM ones, so the LISA PSD factors cancel. LIGO and NFW grids were
made too (bgo_pop_nfw, bgo_pop_ula1e-16 ... 1e-20 for LIGO) but are not used by the paper and not shipped.
"""
import glob, os, sys
import numpy as np
from scipy.stats import chi2, norm
from scipy.interpolate import RegularGridInterpolator as RGI
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pop_rate as PR
import populations as P
from colossus.lss import mass_function
from infer_with_fiona import paths

POP_OUT_DIR = os.environ.get('POP_OUT_DIR', str(paths.OUTPUTS_DIR / 'populations'))
RHO = PR.RHO


def threshold(lens):
    """3 sigma likelihood-ratio threshold: 3 lens parameters for NFW, 4 for ULA."""
    return chi2.isf(2 * norm.sf(3), 3 if lens == 'nfw' else 4)


def pop_dir(lens, ma_tag=None):
    default = paths.OUTPUTS_DIR / 'populations' / ('bgo_pop_nfw' if lens == 'nfw' else f'bgo_pop_ula{ma_tag}')
    return os.environ.get('POP_DIR', str(default))


def schive(M, ma):
    M0 = 1.6e10 * (ma / 1e-22) ** (-4 / 3)
    return (1 + (M / M0) ** -1.1) ** -2.2


def source_tau(fs, lens, ma=None):
    thr = threshold(lens)
    S = sorted([dict(np.load(p, allow_pickle=True)) for p in fs], key=lambda s: float(s['xfrac']))
    M = S[0]['M200']; lnM = np.log(M); bx = S[0]['b_xi0']; kb = bx <= PR.B_OK; bx = bx[kb]
    zs = float(S[0]['z_s']); chiS = PR.COSMO.comoving_distance(zs).value
    xg = np.concatenate([[0.0], [float(s['xfrac']) for s in S], [1.0]]) * chiS
    mk = M <= PR.M_TAU_MAX
    sup = schive(M, ma) if lens == 'ula' else np.ones_like(M)
    base0 = []
    for s in S:
        zl = float(s['z_L'])
        dn = mass_function.massFunction(M * PR.COSMO.h, zl, mdef='200c', model='tinker08', q_out='dndlnM') * PR.COSMO.h ** 3
        base0.append(dn * sup * np.pi * (np.nan_to_num(s['xi0_pc']) * 1e-6 * (1 + zl)) ** 2)
    base0 = np.array(base0)
    D = np.nan_to_num(np.array([s['d_det'] for s in S])[..., kb])
    ok = np.array([s['done'] for s in S]) & mk[None, :]
    tau = np.zeros(len(RHO))
    for r, rho in enumerate(RHO):
        X = D * rho ** 2; bmax = np.zeros(D.shape[:2])
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if not ok[i, j]:
                    continue
                k = np.where(X[i, j] >= thr)[0]
                if not len(k):
                    continue
                k = k.max()
                if k == len(bx) - 1:
                    bmax[i, j] = bx[-1]; continue
                a, b = np.log(X[i, j, k]), np.log(max(X[i, j, k + 1], 1e-300))
                bmax[i, j] = np.exp(np.log(bx[k]) + (np.log(thr) - a) / (b - a) * np.log(bx[k + 1] / bx[k]))
        integ = base0 * bmax ** 2
        pz = np.trapezoid(integ[:, mk], lnM[mk], axis=1)
        tau[r] = np.trapezoid(np.concatenate([[0.0], pz, [0.0]]), xg)
    return tau, len(S)


def grid(det, lens, ma_tag=None):
    d = pop_dir(lens, ma_tag)
    ma = float(ma_tag) if lens == 'ula' else None
    fs = glob.glob(f'{d}/{det}_M*_z*_xi*_z*.npz')
    if not fs:
        raise FileNotFoundError(f'no {det} grids in {d} (unpack data/paper/populations/bgo_pop_ula_LISA.tar.gz, '
                                'see the docstring)')
    keys = sorted({(float(os.path.basename(p).split('_')[1][1:]), float(os.path.basename(p).split('_')[2][1:])) for p in fs})
    MS, ZS = sorted({k[0] for k in keys}), sorted({k[1] for k in keys})
    T = np.full((len(MS), len(ZS), len(RHO)), np.nan)
    for a, m in enumerate(MS):
        for b, z in enumerate(ZS):
            f = sorted(glob.glob(f'{d}/{det}_M{m:g}_z{z:g}_xi*_z*.npz'))
            if len(f) < 9:
                print(f'  incomplete source {det} M{m:g} z{z:g}: {len(f)}/9 slices', flush=True)
            if f:
                T[a, b], _ = source_tau(f, lens, ma)
    return np.array(MS), np.array(ZS), T


def event_tau(MS, ZS, T, mtz, zs, snr):
    ax = (np.log(MS), PR.zs_axis(ZS), np.log(RHO))
    I = RGI(ax, np.log(np.maximum(np.nan_to_num(T), 1e-30)))
    x = np.c_[np.clip(np.log(mtz), ax[0][0], ax[0][-1]), np.clip(PR.zs_axis(zs), ax[1][0], ax[1][-1]),
              np.clip(np.log(snr), ax[2][0], ax[2][-1])]
    t = np.exp(I(x)); t[t < 1e-29] = 0.0
    return t


def run(lens, det, ma_tag=None, out_dir=POP_OUT_DIR):
    """Grid tau, per-population N_lens, written to <out_dir>/pop_tau_<tag>_<det>.npz. Returns (path, results)."""
    ma = float(ma_tag) if lens == 'ula' else None
    MS, ZS, T = grid(det, lens, ma_tag)
    if det == 'LIGO':
        pops = {'GWTC observed': P.gwtc_events(), 'O4 forecast, 1 yr': P.ligo_forecast('o4'),
                'A+ forecast, 1 yr': P.ligo_forecast('aplus')}
    else:
        pops = {f'{m} (Klein+16 catalog), 4 yr': P.lisa_catalog(m) for m in P.LISA_NDET}
    res = {}
    for lab, Q in pops.items():
        t = event_tau(MS, ZS, T, Q['m1z'] + Q['m2z'], Q['z'], Q['snr'])
        N = float((Q['w'] * (1 - np.exp(-t))).sum())
        res[lab] = dict(tau_mean=float((Q['w'] * t).sum() / Q['w'].sum()), tau_med=float(np.median(t)),
                        N_lens=N, n_events=float(Q['w'].sum()))
        print(f'{lens}{"" if ma is None else f" m_a {ma:g}"} {det} {lab}: {Q["w"].sum():.0f} events, mean tau '
              f'{res[lab]["tau_mean"]:.3g}, median {res[lab]["tau_med"]:.3g}, N_lens {N:.3g}', flush=True)
    tag = lens if ma is None else f'ula{ma_tag}'
    os.makedirs(out_dir, exist_ok=True)
    path = f'{out_dir}/pop_tau_{tag}_{det}.npz'
    np.savez(path, MS=MS, ZS=ZS, RHO=RHO, T=T, thr=threshold(lens),
             **{f'{k}__{q}': v for k, r in res.items() for q, v in r.items()})
    return path, res


if __name__ == '__main__':
    LENS, DET = sys.argv[1], sys.argv[2]
    run(LENS, DET, sys.argv[3] if LENS == 'ula' else None)
