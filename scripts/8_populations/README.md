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

Run them from the repository root with `PYTHONPATH=src`. Each script's docstring gives its inputs, outputs and
environment variables.
