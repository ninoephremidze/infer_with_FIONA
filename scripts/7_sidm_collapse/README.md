# Core-collapsed SIDM halos

Detectability of core-collapsed self-interacting dark-matter field halos for the LIGO benchmark and the LISA
binaries of the Fisher forecasts. Each halo follows the profile of Gilman et al. 2026 (G26, arXiv:2609.35974,
Eqs. 4 and 12-18): a central cusp `rho_0 / [(r/s)^p (1 + r^2/s^2)^((6-p)/2)]` on top of a rescaled truncated NFW
profile (`tau = c`), with `p = 2.6 + 0.35 xi_core`. Here `xi_core = 0` is the Gurian & May collapsed profile and
`xi_core = 1` is G26's point-mass limit. Concentrations follow Diemer & Joyce (2019).

The code is split as follows:

- `src/infer_with_fiona/sidm_collapse.py`: the profile (Eqs. 14-16), its projection, the lensing potential, and the
  NFW halo mapping.
- `fiona.lenses.SIDMCollapsed`: the lens, with lengths in units of `r_s/xs`.
- The lens is registered as `'SIDMcc'` in `fisher.lensing._make_lens_3p` and `table.make_lens`, with
  shape = (kappa, c, xi_core).

## Checks

```bash
python scripts/7_sidm_collapse/check_collapse_lens.py --sched steep_core
python scripts/7_sidm_collapse/check_collapse_lens.py --sched cis_x2
```

The checks cover:

- the profile conditions;
- the uncollapsed limit against NFW, and the projected mass against the analytic truncated NFW;
- `F(w,y)` against the beyond-geometric-optics image sum.

For the image-sum comparison, include every image. `generic_go.F_bGO` drops images with `|mu| < 0.01`, which removes
the faint saddle image near the cusp (`|mu| ~ 0.003-0.008` at `y = 3`).

## Runs

The raw FIONA runs write to `outputs/sidm_collapse/`, or to `$COLLAPSE_RAW` if set. Both quadrature schedules are
needed:

```bash
export LISA_BAND=imr NATIVE_SNR=1
for S in steep_core cis_x2; do
  python scripts/7_sidm_collapse/fiona_collapse.py LISA SMBHB_1e5 --xi 0 --sched $S
  python scripts/7_sidm_collapse/fiona_collapse.py LIGO BBH_30    --xi 0 --sched $S
done
python scripts/7_sidm_collapse/post_collapse.py SMBHB_1e5 0          # -> data/sidm_collapse/
```

`post_collapse.py` computes:

- **Detection** (collapsed halo vs no lens): likelihood-ratio test with k = 4.
- **Discrimination** (collapsed vs uncollapsed halo of the same M200 and c): a linearized refit of the reference
  halo's parameters, with Δχ² ≥ 9 or 25.
- **Fisher errors** on (ln M200, ln c200, ln b, xi_core), marginalized over amplitude, phase, time and the
  intrinsic parameters.
- **The optical depth**, under the assumption that all halos in the mass range are collapsed.

## Paper figure (sidm_collapse_detect)

The figure needs one job per source, xi_core, schedule and lens redshift, using `slurm/sidm_collapse_scan.sh`. LISA
uses the M200 grid 1e3–1e11 (33 points), so its low end matches Fig. cdm_nfw.

```bash
for S in steep_core cis_x2; do for X in 0 1; do for Z in 0 1 2 3 4; do
  sbatch -J col_BBH_30_x${X}_${S}_z${Z} slurm/sidm_collapse_scan.sh LIGO BBH_30 $X $S $Z
  for N in SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do
    M200_GRID=1e3,1e11,33 sbatch -J col_${N}_x${X}_${S}_z${Z} slurm/sidm_collapse_scan.sh LISA $N $X $S $Z
  done
done; done; done
for N in BBH_30 SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do for X in 0 1; do
  python scripts/7_sidm_collapse/post_collapse.py $N $X
done; done
python scripts/7_sidm_collapse/plot_collapse_detect.py    # -> outputs/figures/sidm_collapse_detect.{png,pdf}
```

## Paper II figure with the bGO extension (sidm_collapse_detect_psdfix)

The paper figure extends the FIONA scan with a beyond-geometric-optics image sum where FIONA skips the halo
(w'max > 400) and, for LIGO, up to M200 = 10^10.5. The steps are:

- `bgo_collapse.py`: bGO Delta chi^2 per (z_L, M200, b), one job per source, xi_core and lens-redshift index
  (`slurm/sidm_collapse_bgo.sh`). It writes to `outputs/sidm_collapse/bgo/`.
- `post_ext.py`: FIONA where it converged, bGO elsewhere (w'max >= 100). It writes
  `data/paper/sidm_collapse_ext/post_collapse_<NAME>_xi<XI>.npz`, the shipped input of the figure.
- `paper/paper2/sidm_collapse_detect_psdfix.py`: the figure.

```bash
for X in 0 1; do for Z in 0 1 2 3 4; do
  sbatch -J bgoc_BBH_30_x${X}_z${Z} slurm/sidm_collapse_bgo.sh LIGO BBH_30 $X $Z
  for N in SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do
    sbatch -J bgoc_${N}_x${X}_z${Z} slurm/sidm_collapse_bgo.sh LISA $N $X $Z
  done
done; done
for N in BBH_30 SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do for X in 0 1; do
  python scripts/7_sidm_collapse/post_ext.py $N $X
done; done
python paper/paper2/sidm_collapse_detect_psdfix.py
```

LISA noise. The paper's bGO LISA files (2026-12-05) were made with the lisa_psd of that date, which had the 20/3 fix
but not the 4/5 inclination average. Their Delta chi^2 is 1.25 times the FIONA post's on the overlap (checked), so
`post_ext.py` was run with `LISA_RHO2_SCALE=0.8`. The current lisa_psd includes the 4/5 factor: a fresh
`bgo_collapse.py` run needs no rescale, so leave `LISA_RHO2_SCALE` unset.

The paper's bGO files are shipped in `data/paper/sidm_collapse_ext/bgo.tar.gz` (0.7 MB). Rerunning `post_ext.py` on
them reproduces the shipped post files exactly:

```bash
mkdir -p outputs/sidm_collapse && tar xzf data/paper/sidm_collapse_ext/bgo.tar.gz -C outputs/sidm_collapse
for N in BBH_30 SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do for X in 0 1; do
  LISA_RHO2_SCALE=0.8 python scripts/7_sidm_collapse/post_ext.py $N $X
done; done
```

## Numbers quoted in Paper II (paper/paper2/numbers_sidm_collapse.py)

- `lower_bound.py`: the conditional lower bound on sigma/m if one LIGO lens is identified as a collapsed halo
  (sigma/m >~ 90-180 cm^2/g at <v> ~ 0.4-1 km/s). It draws (z_L, c200 offset) for each posterior sample of the shipped
  SIDM scan runs (M_Lz = 30-1000) with `scripts/8_populations/halo_grid.py` and `data/paper/populations/halo_map.npz`.
  About 25 s. Bit-identical to the original run (claude_scratch_tools/sidm_collapse_bounds/lower_bound.npz).
- `collapse_lens_checks.py`: R_E/r_s and the cusp mass fraction of the injected halos (M_Lz = 3-1000), and the
  insensitivity of the Einstein-unit lens to the fixed kappa and c200. About 5 min, run on a compute node:

```bash
srun -p test -c 4 --mem=8G -t 30 python scripts/7_sidm_collapse/collapse_lens_checks.py   # -> data/paper/sidm/collapse_lens_checks.npz
python paper/paper2/numbers_sidm_collapse.py
```
