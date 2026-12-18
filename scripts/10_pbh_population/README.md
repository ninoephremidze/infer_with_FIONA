# PBH bounds from source populations

Upper limits on f_PBH if no event of a population (GWTC, O4/A+ forecasts, the Klein+16 LISA catalogs) is lensed by
a point mass. This is the input of the Paper II figure pbh_probes_population. Commands, inputs and checks are in
`paper/README.md`.

| file | role |
|---|---|
| `pbh_dchi2_pop.py` | point-lens Delta chi^2 / rho^2 on (M_Lz, y) for one source (M_tot,z, z_S), FIONA for w <= 254 and GO above |
| `merge_ligo_ext.py` | merges the LIGO high-mass extension (MASS_EXT=1) into the LIGO grids |
| `tau_pbh.py` | y_max from a threshold and the optical depth per unit f_PBH (paper Eq. pbh_tau) |
| `pbh_pop_bound.py` | per-event tau1(M_PBH) for each population, linear bound f < 3 / sum w tau1 |
| `pbh_pop_exact.py` | exact Poisson bound, sum w (1 - exp(-f tau1)) = 3, to `data/paper/populations/pbh_pop_exact.npz` |
| `pbh_tau_mean.py` | mean tau1 per event and loudest-event diagnostics from `pbh_pop_bound.npz`, to `data/paper/pbh/pbh_pop_tau_mean.npz` (input of `paper/paper2/numbers_pbh.py`) |

`pbh_pop_bound.py` imports `scripts/8_populations/populations.py`. Run from the repository root with `PYTHONPATH=src`.
