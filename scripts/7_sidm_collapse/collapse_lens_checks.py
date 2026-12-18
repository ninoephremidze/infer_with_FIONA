"""Checks of the collapsed-halo lens used by the LIGO inference (Paper II, Sec. mass_scans and sidm_collapse):

1. The injected G26 halos for M_Lz = 3-1000 Msun, xi_core = 0 and 1 (as item 2 of check_inference_lens.py):
   M200, c200, kappa, R_E/r_s (u_E), and the cusp mass fraction f_central = M_central(<s) / M_TNFW(<r200) of
   sidm_collapse.collapsed_profile, with M_central(<r200) / M_TNFW(<r200) for comparison.
   (paper: R_E/r_s ~ 0.002-0.006, the cusp holds about 4-11% of the halo mass)
2. Insensitivity of the Einstein-unit lens to the fixed (kappa, c200) (ported from
   claude_scratch_tools/sidm_collapse_inference/kc_sens.py, 2026-11-24): for the M_Lz = 100 Msun halos, the deflection
   alpha(x) on x = R/R_E in [0.05, 20] at kappa scaled by 0.1, 0.3, 3, 10, 100 (c fixed) and at c200 = 10, 15, 20, 45,
   60 (kappa fixed), max |alpha/alpha_0 - 1| over x <= 3 and x <= 20. (paper: kappa by 0.1-3 or c200 between 10 and 60
   changes the deflection within 3 R_E by less than 1%)

  python scripts/7_sidm_collapse/collapse_lens_checks.py
      writes $COLLAPSE_CHECKS (default data/paper/sidm/collapse_lens_checks.npz) and prints the tables.
      Needs the central-cusp table outputs/sidm_collapse/central_ptable_n64.npz (built on first use, parallel).
      About 5 minutes on one core: run on a compute node, e.g. srun -p test -c 4 --mem=8G -t 30.
"""
import os
import numpy as np

from infer_with_fiona import paths, sidm_collapse as SC

MASSES = (3, 10, 30, 100, 300, 1000)
K_FACTORS = (0.1, 0.3, 3.0, 10.0, 100.0)
C_VALUES = (10.0, 15.0, 20.0, 45.0, 60.0)
X = np.logspace(-1.3, 1.3, 200)                     # 0.05-20 R_E, as kc_sens.py
OUT = os.environ.get('COLLAPSE_CHECKS', str(paths.DATA_DIR / 'paper' / 'sidm' / 'collapse_lens_checks.npz'))


def halos():
    zl, zs = SC.ligo_redshifts()
    keys = ('M200', 'c200', 'kappa', 'u_E', 'f_central', 'f_central_r200')
    out = {k: np.zeros((2, len(MASSES))) for k in keys}
    for a, xi in enumerate((0.0, 1.0)):
        for b, m in enumerate(MASSES):
            h = SC.halo_for_einstein_mass(m, xi, zl, zs)
            pr = SC.collapsed_profile(h['c200'], xi)
            for k in keys[:4]:
                out[k][a, b] = h[k]
            out['f_central'][a, b] = pr['f_central']
            out['f_central_r200'][a, b] = pr['M_central_r200'] / pr['M_tnfw_r200']
    return out


def kc_sens(k0, c0, xi):
    """max |alpha/alpha_0 - 1| (x <= 3, x <= 20) for kappa x K_FACTORS and c in C_VALUES."""
    a0, _ = SC.einstein_alpha(k0, c0, xi)
    A0 = a0(X)
    dk, dc = np.zeros((len(K_FACTORS), 2)), np.zeros((len(C_VALUES), 2))
    for i, f in enumerate(K_FACTORS):
        a, _ = SC.einstein_alpha(k0 * f, c0, xi); d = np.abs(a(X) / A0 - 1)
        dk[i] = d[X <= 3].max(), d.max()
    for i, c in enumerate(C_VALUES):
        a, _ = SC.einstein_alpha(k0, c, xi); d = np.abs(a(X) / A0 - 1)
        dc[i] = d[X <= 3].max(), d.max()
    return dk, dc


if __name__ == '__main__':
    SC.central_ptable(n_workers=int(os.environ.get('SLURM_CPUS_ON_NODE', 4)))
    H = halos()
    print('injected halos (z_L, z_S of the LIGO benchmark)')
    for a, xi in enumerate((0, 1)):
        for b, m in enumerate(MASSES):
            print(f'  xi {xi} M_Lz {m:5d}: M200 {H["M200"][a, b]:.3e}  c200 {H["c200"][a, b]:.2f}  '
                  f'kappa {H["kappa"][a, b]:.4e}  R_E/r_s {H["u_E"][a, b]:.3e}  f_central {H["f_central"][a, b]:.4f}  '
                  f'M_central(r200)/M_TNFW(r200) {H["f_central_r200"][a, b]:.4f}')
    res = dict(MASSES=np.array(MASSES), K_FACTORS=np.array(K_FACTORS), C_VALUES=np.array(C_VALUES), **H)
    j = MASSES.index(100)
    for a, xi in enumerate((0, 1)):
        dk, dc = kc_sens(H['kappa'][a, j], H['c200'][a, j], float(xi))
        res[f'dk_xi{xi}'], res[f'dc_xi{xi}'] = dk, dc
        print(f'kappa/c200 sensitivity, M_Lz = 100 halo, xi {xi} (kappa {H["kappa"][a, j]:.4e}, c {H["c200"][a, j]:.3f}):')
        for f, d in zip(K_FACTORS, dk):
            print(f'   kappa x{f:<5g}: max|dalpha/alpha| x<=3: {d[0]:.2e}  x<=20: {d[1]:.2e}')
        for c, d in zip(C_VALUES, dc):
            print(f'   c = {c:5.1f}  : max|dalpha/alpha| x<=3: {d[0]:.2e}  x<=20: {d[1]:.2e}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **res)
    print('wrote', OUT)
