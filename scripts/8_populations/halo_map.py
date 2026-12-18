"""Einstein radius of the G26 collapsed halo, tabulated in concentration, xi_core and kappa.

For a halo (c, xi_core) the collapsed profile in (r_s, rho_s) units is fixed (sidm_collapse.CollapsedPotential), and the
Einstein radius u_E = R_E / r_s solves kappa m2d(u) / u^2 = 1 (sidm_collapse.einstein_radius). Tabulating
g(u) = m2d(u) / u^2 once per (c, xi_core) gives u_E for any kappa by interpolation, so M_Lz(R_E) = M_Lz(r_s) u_E^2 of any
halo (M200, c, z_L) follows without root finding. Output: data/paper/populations/halo_map.npz ($HALO_MAP overrides) with
lnc, xi, lnkappa grids and ln u_E. Run on a compute node: sbatch slurm/halo_map.sh."""
import os, sys
import numpy as np
from multiprocessing import Pool
from infer_with_fiona import sidm_collapse as SC, paths

LNC = np.log(np.geomspace(2.0, 150.0, 48))
XI = np.linspace(0.0, 1.0, 11)
LNK = np.linspace(np.log(1e-7), np.log(1e1), 161)
LNU = np.linspace(np.log(1e-12), np.log(1e3), 3000)
OUT = os.environ.get('HALO_MAP', str(paths.DATA_DIR / 'paper' / 'populations' / 'halo_map.npz'))


def row(args):
    lnc, xi = args
    pot = SC.CollapsedPotential(float(np.exp(lnc)), float(xi), fast=True)
    u = np.exp(LNU)
    lng = np.log(np.maximum(pot.m2d(u), 1e-300)) - 2 * LNU          # ln g(u), decreasing in u
    # u_E(kappa): ln kappa + ln g(u_E) = 0. g is monotonic for the collapsed profile; interpolate ln u vs -ln g.
    order = np.argsort(lng)                                          # ln g ascending (u descending)
    lnuE = np.interp(-LNK, lng[order], LNU[order], left=np.nan, right=np.nan)
    return lnuE


if __name__ == '__main__':
    SC.central_ptable(n_workers=int(os.environ.get('SLURM_CPUS_ON_NODE', 8)))
    jobs = [(lc, x) for lc in LNC for x in XI]
    with Pool(int(os.environ.get('SLURM_CPUS_ON_NODE', 8))) as p:
        rows = p.map(row, jobs)
    lnuE = np.array(rows).reshape(len(LNC), len(XI), len(LNK))
    np.savez(OUT, lnc=LNC, xi=XI, lnkappa=LNK, lnuE=lnuE)
    print('wrote', OUT, 'finite fraction', np.isfinite(lnuE).mean())
    # check against the root finder
    for c, xi, k in [(28.921, 0.0, 4.32388943e-4), (32.41852468, 1.0, 2.130900216e-4)]:
        uE = SC.einstein_radius(SC.CollapsedPotential(c, xi, fast=True), k)
        print(f'c {c} xi {xi} kappa {k:.3g}: u_E root {uE:.6g}, direct-row interp '
              f'{np.exp(np.interp(np.log(k), LNK, row((np.log(c), xi)))):.6g}')
