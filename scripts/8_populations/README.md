# Source populations and lensing by collapsed SIDM halos

Population-averaged lensing rates by core-collapsed SIDM halos for LIGO (GWTC events, O4 and A+ forecasts) and LISA
(the Klein+16 seed-model catalogs as Caliskan+23), the sigma/m limits from non-detection and the sigma/m measurement
forecast. These are the inputs of the Paper II figures sidm_probes_population, population_sidm_both and
sidm_collapse_sigma_measure_population. The same grids with LENS=ula and `pop_tau.py` give the expected numbers of
LISA events lensed by ULA halos quoted in Paper II. Commands, inputs and checks are in `paper/README.md`.

| file | role |
|---|---|
| `bgo_pop.py` | Delta chi^2 / rho^2 grid of one source (M_tot,z, z_S) and lens-redshift slice, FIONA (w'max < 100) or bGO |
| `pop_rate.py` | optical depth per source on (rho, sigma/m), interpolated to the events, N_lens(sigma/m) |
| `populations.py` | the event populations (GWTC, O4/A+ forecasts, Klein+16 catalogs) |
| `halo_age.py` | EPS median half-mass formation time, t_age(M200, z_L) |
| `lisa_catalog.py`, `fetch_klein16.py` | the detected LISA events from the Klein+16 catalogs (download not shipped) |
| `slim_pop_rate.py` | the arrays of pop_rate.py's output that the figures read, to `data/paper/populations/` |
| `forecast_measure_pop.py`, `forecast_measure.py` | sigma/m measurement forecast and its likelihoods |
| `halo_grid.py`, `halo_map.py` | M_Lz of collapsed halos from an Einstein-radius table (`data/paper/populations/halo_map.npz`) |
| `ula_lens.py` | ULA lens for `bgo_pop.py` with LENS=ula |
| `pop_tau.py` | optical depth and N_lens for CDM (LENS=nfw) or ULA (LENS=ula) halo grids (no collapsed fraction), used for the Paper II ULA population numbers (`paper/paper2/numbers_ula_population.py`) |
| `slim_pop_checks.py` | the full tau grids of pop_rate.py and the M_TAU_MAX = 1e10 limits, to `data/paper/sidm/` (for `paper/paper2/numbers_sidm_population.py`) |
| `pop_cap_share.py` | share of tau from cells whose b_max reaches the b = 20 xi_0 cap, per LISA grid source and SNR, to `data/paper/sidm/` |
| `bgo_pop_q.py` | bgo_pop.py with unequal masses (Q env), for the mass-ratio check (outputs shipped in `data/paper/sidm/q*.npz`) |

Run them from the repository root with `PYTHONPATH=src`. Each script's docstring gives its inputs, outputs and
environment variables.

## Population checks quoted in Paper II

`paper/paper2/numbers_sidm_population.py` prints the LIGO population sizes, the mean tau per LISA event and the
robustness checks of the sigma/m limits from the files in `data/paper/sidm/`. They were made with

```bash
mkdir -p outputs/populations && tar xzf data/paper/populations/bgo_pop.tar.gz -C outputs/populations
for X in 0 1; do
  python scripts/8_populations/pop_rate.py LIGO $X --pop
  python scripts/8_populations/pop_rate.py LISA $X --pop
  M_TAU_MAX=1e10 OUT_TAG=_mcut1e10 python scripts/8_populations/pop_rate.py LISA $X --pop
done
python scripts/8_populations/slim_pop_checks.py
python scripts/8_populations/pop_cap_share.py
for Q in 1 0.3; do
  Q=$Q python scripts/8_populations/bgo_pop_q.py LISA 1e6 3 0 4      # one compute node each, as slurm/bgo_pop.sh
  Q=$Q python scripts/8_populations/bgo_pop_q.py LIGO 60 0.5 0 4
done                                                                 # -> outputs/populations/bgo_pop_q/
```

Run pop_rate.py on a compute node. The shipped files are those of the paper's runs (2026-12-05
and 2026-12-06).
