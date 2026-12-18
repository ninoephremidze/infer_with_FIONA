# Reproducing the figures and tables of Paper I and Paper II

Every figure and table of the two papers is made by one script in `paper/paper1/` or `paper/paper2/` from
committed inputs (`data/`, `results/posteriors/`). To regenerate them all and compare with a folder of reference
PNGs:

    bash data/external_bounds/fetch_pbhconstraints.sh      # once, Carr et al. 2026 PBH bounds (MIT, not committed)
    bash paper/make_all.sh [REFERENCE_FIG_DIR]

On 2026-12-18 all 21 PNGs were byte-identical to the papers' figure files, and both tables matched the tex
(the mass-scan figures need matplotlib 3.3.4 for byte identity, see below).

LISA noise. `lisa_psd` includes the 4/5 inclination average by default, so fresh runs of every upstream
pipeline give the papers' LISA numbers directly. Rescale knobs that remain in some scripts
(`PSD_RESCALE`, `LISA_RHO2_SCALE`) apply only to raw scans made with older PSD versions and are documented
where they occur.

The sections below give, per group, the commands, the upstream pipelines that made the committed inputs,
and the verification.


## Paper I figures (except mass_scan_cis_wide)

All commands run from the repository root with `PYTHONPATH=src` (or the package installed) and write to
`outputs/figures/paper/`. Each paper script reads only committed inputs. The PNGs were checked against the
paper's figure files on 2026-12-18 and are byte-identical (md5).

| figure (Paper I) | command | committed inputs | md5 vs paper |
|---|---|---|---|
| fisher_waveforms | `python paper/paper1/fisher_waveforms.py` | `data/fisher_waveforms.npz` | identical |
| fisher_lisa, fisher_ligo | `python paper/paper1/fisher_lisa_ligo.py` | `data/fisher_covariances.npz` | identical (both) |
| cis_lens_all (fig:bayesian_cis) | `python paper/paper1/cis_lens_all.py` | `results/posteriors/fiona/CIS_glworia_repro_mlz100_*`, `results/posteriors/glworia/*` | identical (composite and all four panels) |
| core_calibration_width | `python paper/paper1/core_calibration_width.py` | `results/posteriors/fiona/CIS_glworia_repro_mlz{3..1000}_xc0.02_y0.3_*`, `data/core_fisher_LIGO_CIS.npz` | identical |
| cis_full_strong, cis_full_weak_y1, cis_full_weak_y2, cis_full_weak_y3 | `python paper/paper1/cis_full.py` | same posteriors as cis_lens_all | identical (all four) |

Run time: under 1 minute each on a login node (cis_full about 70 s).

## fisher_waveforms

Plot code: `scripts/5_figures/plot_fisher_waveforms.py`. The paper script calls its `plot()` with the 10^8+10^8
binary dropped (same as `python scripts/5_figures/plot_fisher_waveforms.py plot --drop SMBHB_1e8`).

Upstream, in order:
1. `python scripts/1_fisher/fisher_forecasts.py compute` (cluster node) writes `data/fisher_covariances.npz` (lens masses).
2. `python scripts/5_figures/plot_fisher_waveforms.py compute` (cluster node, FIONA) writes `data/fisher_waveforms.npz`.

Noise curve. The LISA curve in the figure is sqrt(f S_n) from the fixed Robson+19 PSD WITHOUT the 4/5
inclination average. The compute step therefore calls `lisa_psd(f, inclination_average=False)` for the plotted
curve only. The committed npz was checked: its `LISA_hn` equals `sqrt(f lisa_psd(f, inclination_average=False))`
to machine precision (and differs by 1/sqrt(0.8) from the inclination-averaged curve). All other arrays are
independent of the LISA PSD normalization (the lens masses use a fraction of SNR^2, so a constant factor cancels),
and the lens masses equal those in `data/fisher_covariances.npz`.

## fisher_lisa / fisher_ligo

Plot code: `scripts/1_fisher/fisher_forecasts.py plot --native --exclude SMBHB_1e8`.

Upstream: `python scripts/1_fisher/fisher_forecasts.py compute` (cluster node, needs `data/bgo_switch/cis.npz`).
The committed `data/fisher_covariances.npz` was made with the pre-2026-12-04 `lisa_psd` and then rescaled
(LISA cov / (20/3 x 0.8), LISA SNR x sqrt(20/3 x 0.8)). A fresh `compute` with the current `lisa_psd` (fix and
inclination average both built in) gives the same numbers up to floating-point rounding: the Fisher matrix is
linear in 1/S_n, f_* and the band cap do not depend on a constant PSD factor, and the LIGO entries are unchanged.
No rescale step is needed. Not rerun here.

## cis_lens_all

Step 1 runs `scripts/5_figures/plot_cis_lens_corners.py` (four panels, into `outputs/figures/paper/cis_lens_panels/`).
Step 2 tiles them 2x2 with a 60-px gap at 300 dpi and labels (a)-(d). This reproduces the inline tiling of
2026-10-20.

Upstream posteriors: `slurm/run_inference_cis.sh` (FIONA, the four C24 benchmarks at M_Lz = 100), glworia via
`glworia_comparison/submit_glworia.sh`, then `scripts/4_inference/extract_posteriors.py --ship`.

The y=3 panel. The paper's y=3 tile differed from an older file of 2026-10-12 11:43. That older tile was drawn
while the glworia y=3 run was still going (the scratch plot script then overlaid an importance-resampled dynesty
checkpoint). The glworia run finished 2026-10-13 03:40, and the tile was redrawn on 10-13 with the final result.
The shipped final posteriors reproduce the paper's tile exactly.

## core_calibration_width

Port of the scratch `calib_compare.py` (bilby-PSD figure only). Also writes `core_calibration_width_table.csv`
(posterior std, truncated Fisher std, ratio).

Upstream:
1. CIS mass scan, `slurm/run_inference_cis.sh 0.02 0.3 <M_Lz> ...` for M_Lz = 3, 10, 30, 100, 300, 1000, then
   `scripts/4_inference/extract_posteriors.py --ship`.
2. `sbatch slurm/core_size_fisher.sh LIGO` (runs `scripts/1_fisher/core_size_fisher.py LIGO`) writes
   `data/core_fisher_LIGO_CIS.npz`.

## cis_full_*

Plot code: `scripts/5_figures/plot_cis_full_corners.py --paper-names` (now with the `$\Psi$` label of the paper).
Without `--paper-names` it keeps the old names `full_corner_fiona_vs_glworia_<case>.png`.

## Inference posteriors: figures and tables

All commands run from the repository root with `PYTHONPATH=src` (or after `pip install -e .`).
Outputs go to `outputs/figures/paper/` (git-ignored).

## Shipped posteriors

`results/posteriors/fiona/<label>.npz` holds the equal-weight samples of each finished bilby run used by the papers
(float64, one array per sampled parameter, 5,371-7,290 samples) and `info`, a json string with `status`, `ESS`,
`log_evidence`, `log_evidence_err`, `log_noise_evidence` and `log_bayes_factor`. Read them with
`infer_with_fiona.posteriors.load_fiona(label)`. In every file `lp` is the shape parameter of the fit model:
x_c (CIS), r_s^ULA (ULA, ULANFW), kappa (NFW), xi_core (SIDM). PBH has no `lp`, NONE (unlensed fit) has no lens
parameters.

The 37 files added for these scripts (26.9 MB in total, 0.48-0.82 MB each) are listed in `SHIPPED` in
`scripts/4_inference/extract_posteriors.py`:

| runs | used by |
|---|---|
| `ULA_glworia_repro_mlz{3,10,30,100,200,300,500,1000}_rs0.5_y0.3_..._0` | mass_scan_grid_noCIS, lens_posteriors_2x2 (c), ula_soliton_ma_density, tab:dm_constraints |
| `ULA_glworia_repro_mlz1000_rs0.3_y0.3_..._0` | no paper figure or number (second r_s^ULA case of the scratch ULA PE notebook, kept for the r_s^ULA resolvability discussion) |
| `ULANFW_glworia_repro_mlz1000_rs0.5_y0.3_..._0`, `ULA_glworia_repro_mlz1000_rs0.5_y0.3_..._injULANFW_0` | Paper II text, soliton in a cored NFW envelope: ln B = ln Z(ULANFW) - ln Z(ULA) = -8088.05 - (-8087.41) = -0.6 |
| `NFW_glworia_repro_mlz{3,10,30,100,300,1000}_kappa8_y0.3_..._0` | mass_scan_grid_noCIS, lens_posteriors_2x2 (a), tab:dm_constraints |
| `SIDM_glworia_repro_mlz{3,10,30,100,300,1000}_xi{0,1}_y0.3_..._0` | mass_scan_grid_noCIS (xi0), lens_posteriors_2x2 (b) (xi0), tab:dm_constraints (xi0, M_Lz = 100), Paper II text (xi1) |
| `{NONE,PBH}_glworia_repro_mlz100_y0.3_..._injSIDMxi{0,1}_0`, `NFW_..._mlz100_kappa8_..._injSIDMxi{0,1}_0`, `SIDM_..._mlz100_xi{0,1}_..._injSIDMxi{0,1}_0` | tab:sidm_mc |

`...` stands for `high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal`. The CIS and PBH scans
(`CIS_..._xc0.02_y0.3_..._wtabv4lal_0`, `PBH_..._0`) were already shipped.

### Upstream: the inference runs and the extraction

Each run is one Slurm job on a 112-core node (1-3 days, checkpoints, resubmit the same command to resume).
`slurm/run_inference_ula_pbh.sh <LENS> [y_fid] [shape_fid] [m_lz_fid]` runs
`scripts/4_inference/run_inference_ula_pbh.py --lens <LENS> --y-fid .. --shape-fid .. --m-lz-fid .. --grid-res high
--nlive 1000 $PE_EXTRA_ARGS` and names the run as above (`_<PE_LABEL_TAG>` is appended before the final `_0`).

```
## ULA r_s = 0.5 scan, and r_s = 0.3 at M_Lz = 1000
for M in 3 10 30 100 200 300 500 1000; do sbatch slurm/run_inference_ula_pbh.sh ULA 0.3 0.5 $M; done
sbatch slurm/run_inference_ula_pbh.sh ULA 0.3 0.3 1000
## soliton in a cored NFW envelope, fit with (ULANFW) and without (ULA) the envelope
sbatch slurm/run_inference_ula_pbh.sh ULANFW 0.3 0.5 1000
PE_EXTRA_ARGS="--inject-lens ULANFW" PE_LABEL_TAG=injULANFW sbatch slurm/run_inference_ula_pbh.sh ULA 0.3 0.5 1000
## NFW kappa = 8 scan
for M in 3 10 30 100 300 1000; do sbatch slurm/run_inference_ula_pbh.sh NFW 0.3 8 $M; done
## collapsed SIDM (G26) scans
for XI in 0 1; do for M in 3 10 30 100 300 1000; do sbatch slurm/run_inference_ula_pbh.sh SIDM 0.3 $XI $M; done; done
## model comparison on an injected collapsed halo (M_Lz = 100, xi_core = 0 and 1)
for XI in 0 1; do
  export PE_EXTRA_ARGS="--inject-lens SIDM --inject-shape $XI" PE_LABEL_TAG=injSIDMxi$XI
  sbatch slurm/run_inference_ula_pbh.sh NONE 0.3 0.1 100
  sbatch slurm/run_inference_ula_pbh.sh PBH 0.3 0.1 100
  sbatch slurm/run_inference_ula_pbh.sh NFW 0.3 8 100
  sbatch slurm/run_inference_ula_pbh.sh SIDM 0.3 $XI 100
done
## CIS scan (Paper I, already shipped)
for M in 3 10 30 100 300 1000; do sbatch slurm/run_inference_cis.sh 0.02 0.3 $M high 1000 0.1 2000.0 "" log-uniform; done
## PBH scan (already shipped)
for M in 3 10 30 100 300 1000; do sbatch slurm/run_inference_ula_pbh.sh PBH 0.3 0.1 $M; done
```

The model-comparison commands are reconstructed from the job logs (`mc_<LENS>_injSIDMxi<XI>_<jobid>.out`) and the run
labels. The original submissions are not recorded as scripts. Each job used the default `--seed 1234` (same noise
realization for every run).

Extraction into `results/posteriors/fiona/` (reads the 25-44 MB result.json files, about 1 minute):

```
srun -p test -c 4 --mem=32G -t 60 python scripts/4_inference/extract_posteriors.py --ship --processes 4
```

## Figures and tables

| paper | label / file | command | verification |
|---|---|---|---|
| I | fig. mass_scan_cis_wide | `python paper/paper1/mass_scan_cis_wide.py` | md5 identical with matplotlib 3.3.4 (see below) |
| II | fig:mass_scans, mass_scan_grid_noCIS | `python paper/paper2/mass_scan_grid_noCIS.py` | md5 identical with matplotlib 3.3.4 (see below) |
| II | fig:bayesian_lenses, lens_posteriors_2x2 | `python paper/paper2/lens_posteriors_2x2.py` | md5 identical (all four panels too) |
| II | ula_soliton_ma_density | `python paper/paper2/ula_soliton_ma_density.py` | md5 identical |
| II | tab:dm_constraints | `python paper/paper2/table_dm_constraints.py` | all 13 offsets and the SIDM 'prior' entry match the tex, and the SIDM xi_core posterior is checked to equal its flat prior |
| II | tab:sidm_mc | `python paper/paper2/table_sidm_model_comparison.py` | all 6 ln B values match the tex |

Matplotlib version. The two mass-scan PNGs in the paper were made with matplotlib 3.3.4 (the FASRC module
Anaconda3/2021.05 `python`, numpy 1.20), the other figures with matplotlib 3.10.7 (conda env glow311). With 3.3.4
both mass-scan scripts give byte-identical PNGs. With 3.10.7 the content is the same but the tight bounding box
differs: mass_scan_cis_wide is 2100 x 639 px instead of 2099 x 639, mass_scan_grid_noCIS 1882 x 1402 instead of
1902 x 1402. The scratch originals give the same 3.10.7 output, so this is the matplotlib version, not the port.

Notes per script:

- mass_scan_cis_wide, mass_scan_grid_noCIS: ports of the scratch `grid_mass_scans.py` (CIS_ROW=1 CIS_WIDE=1, and
  DROP=CIS TAG=_noCIS GRID_WSPACE=0.5 with XI=0), with the setup of `notebooks/03_mass_scans.ipynb` inlined and the
  r_s -> r_s^ULA label. They read only shipped samples. `notebooks/03_mass_scans.ipynb` still sets
  `SOURCE['ULA'] = SOURCE['NFW'] = 'bilby'`. With the new files it can read `'shipped'` for every lens.
- lens_posteriors_2x2: draws the four panels into `outputs/figures/paper/lens_posteriors_2x2_panels/`
  (nfw_lens, sidm_lens_xi0, ula_lens, pbh_lens_small, each md5-identical to the paper's panel files), then composes
  them as the scratch `compose_2x2.py`.
- ula_soliton_ma_density: inlines the scratch `ma_soliton.py` for the m_a conversion and follows the random-number
  order of the notebook `0-ula_resolvable_pe.ipynb`. `infer_with_fiona.dm_conversions.m_a_soliton` is the same
  relation but not numerically identical (3e-5 to 2e-3 relative, different constants and cosmology integration) and
  takes a scalar z_L, so the figure keeps the scratch conversion. It also prints the Bayesian 95% lower limit,
  m_a > 8.83e-18 eV, the value used in ula_probes_lisa.
- tab:sidm_mc: ln B = ln Z_model - ln Z_collapsed from the `log_evidence` stored in each npz. The script also prints
  the propagated evidence errors (0.35-0.37, the "about +-0.4" of the caption).
- `paper/paper2/_posteriors.py` holds the shared run labels, loader, plot style and corner settings.

## Paper II: CDM halos and ultralight axions (cdm_nfw_fisher, ula_detect, ula_probes_lisa)

All commands run from the repository root with `PYTHONPATH=src`. Figures go to `outputs/figures/paper/`.

## Fig. `cdm_nfw_fisher` (Paper II, NFW halos on the CDM c-M relation)

Reproduce from committed inputs:

```bash
python paper/paper2/cdm_nfw_fisher.py     # or: python scripts/6_cdm_halos/plot_cdm_halos.py (runs the same file)
```

Inputs: `data/cdm/fiona_cdm_LIGO_BBH_30_{steep_core,cis_x2}.npz`, `data/cdm/fiona_cdm_rate_post_SMBHB_{1e4..1e7}_imr.npz`,
`data/cdm/native_snr.npz`.

Upstream (details and env vars in `scripts/6_cdm_halos/README.md`):

1. `scripts/6_cdm_halos/native_snr.py` -> `data/cdm/native_snr.npz` (reproduces the shipped file exactly with the
   current `lisa_psd`, so the former scratch `native_snr_imr.py` is no longer needed).
2. `fiona_cdm.py` (LIGO, two schedules) -> `data/cdm/fiona_cdm_LIGO_BBH_30_*.npz`.
3. `LISA_BAND=imr NATIVE_SNR=1 fiona_cdm_rate.py <N> --sched {steep_core,cis_x2}` and `fiona_cdm_rate_x8.py` for 1e4-1e6,
   then `merge_x8.py` -> `*_imrhi.npz`. 1e7: `fiona_cdm_rate.py` at SNR 1e3 (no NATIVE_SNR) -> `*_imr1e3.npz`.
4. `IN_TAG=_imrhi TAG=_imr NATIVE_SNR=1 fiona_cdm_rate_post.py SMBHB_1e{4,5,6}` and
   `IN_TAG=_imr1e3 TAG=_imr NATIVE_SNR=1 fiona_cdm_rate_post.py SMBHB_1e7` (`CDM_RAW` = folder of the raw scans).

Rescale knobs: `NATIVE_SNR=1` in the post step rescales rho^2 from the raw file's stored SNR to `native_snr.npz`. It is
needed for the SNR-1e3 run of 1e7, and it carried the whole PSD correction (20/3 x 4/5 = 5.333) for the shipped
1e4-1e6 posts, whose raw scans predate the 2026-12-04 PSD fix. For fresh native-SNR scans it is a factor 1.

Verification: PNG md5 identical to `prd_draft/figs/cdm_nfw_fisher.png` (1f30314010429b7d8a40ec7eca5b9cc9).

Not reproducible from the repo alone: the raw LISA scans (129-157 MB each, 3.2 GB) are not shipped, they are
regenerable with step 3 (10-40 min per run on 112 cores).

## Fig. `ula_detect` (Paper II, detectability of soliton + cored-NFW halos)

Reproduce from committed inputs:

```bash
python paper/paper2/ula_detect.py
```

Inputs: `data/paper/ula_detect/final_{BBH_30,SMBHB_1e6}_{1e-20..1e-14}.npz` and `final_SMBHB_1e6_1e-19_bext.npz`
(15 files, 718 KB).

Upstream (`scripts/9_ula/README.md`, Slurm drivers `slurm/ula_detect.sh`, `slurm/ula_detect_bext.sh`):
`ula_detect.py` (FIONA, two schedules) -> `bgo_ula.py` -> for LIGO 1e-18 and 1e-19 the full-time-search bGO rerun
(`SPAN_NARROW=0 OUT_TAG=_wide M_MIN=3e9`) and `merge_bgo_wide.py` -> `ula_final.py` -> for LISA 1e-19 the b-extension
FIONA run and `post_bext.py`. Paper settings: `M_GRID_HI=31622776601.683792 W_MAX=2400 LISA_BAND=imr NATIVE_SNR=1`.

LISA PSD (question settled): the shipped LISA `final_SMBHB_1e6_*` files include the 4/5 inclination factor. Their raw
scans (2026-12-06) already had the 20/3 fix (stored snr 2689 = 2405 / sqrt(0.8)), and `ula_final.py` was run on
2026-12-07 with `PSD_RESCALE=0.8` (sbatch command in the session transcript, job names `ulaRf2_SMBHB_1e6_*`). Checks:
all `ula__lo/hi` and `nfw__lo/hi` cells of `final/` are exactly 0.8 x those of `final_lisa_noincl/` (all 7 m_a), the
`final_lisa_noincl/` fixed-intrinsic Delta chi^2 equals the raw scan's to 1e-4 (no rescale), and rerunning the ported
`ula_final.py` with `PSD_RESCALE=0.8` reproduces the shipped `final_SMBHB_1e6_1e-20.npz` bit for bit. So the value
was 0.8, neither 5.333 nor 6.667 (5.333 would have been wrong for these post-fix raw scans). The b-extension file
applies the same 0.8 through its rescale to `native_snr.npz`. Fresh scans with the current `lisa_psd` need no rescale.

Verification: PNG md5 identical to `prd_draft/figs/ula_detect.png` (0339fa3feff8593e8ec40efa6f8c9d58). The ported
`ula_final.py` reproduces `final_SMBHB_1e6_1e-20.npz` and `final_BBH_30_1e-16.npz`, and the ported `post_bext.py`
`final_SMBHB_1e6_1e-19_bext.npz`, bit for bit from the legacy raw files. The FIONA and bGO scans were not rerun.

Not reproducible from the repo alone: the raw FIONA scans (735 MB) and bGO files (220 MB) are not shipped. They are
regenerable with the chain above.

## Fig. `ula_probes_lisa` (Paper II, excluded and measurable axion masses)

Reproduce from committed inputs:

```bash
python paper/paper2/ula_probes_lisa.py
```

Inputs: `data/paper/ula_lisa_fisher/fisher_soliton_LISA_mbbh{1e4,1e5,1e6,1e7}.npz` (209 KB),
`data/external_bounds/AxionLimits/BlackHoleSpins_noSI.txt`, `src/infer_with_fiona/dm_conversions.py` (`m_a_soliton`),
and for the LIGO row `results/posteriors/fiona/ULA_glworia_repro_mlz1000_rs0.5_y0.3_high_mlzprior0.1-2000.0_log-uniform_wtabv4x4lal_0.npz`.

The LIGO row (formerly the literal 8.8e-18 eV) is now computed from the shipped posterior with the same conversion and
random sequence as `paper/paper2/ula_soliton_ma_density.py` (95% lower limit 8.83e-18 eV), rounded to the paper's two
digits. If the posterior is missing the script falls back to 8.8e-18.

Upstream: `slurm/ula_lisa_fisher.sh <MB>` runs `scripts/9_ula/fisher_soliton_lisa.py` (35-55 min on 112 cores per
binary). The shipped grids were made on 2026-11-30 with the pre-fix `lisa_psd` and rescaled exactly by
k = 20/3 x 4/5 (`scripts/9_ula/rescale_fisher_grids.py`, legacy only). With the current `lisa_psd` a fresh run gives
them directly (one-point smoke run at 1e6 checked: sigma to 1e-6, SNR 2405.2 exact).

Verification: PNG md5 identical to `prd_draft/figs/ula_probes_lisa.png` (7ceac912e1cabc796d2cff50e53e5cb0).

## Paper II: collapsed-SIDM detectability and population figures

Five Paper II figures: sidm_collapse_detect_psdfix, sidm_probes_population, population_sidm_both,
sidm_collapse_sigma_measure_population and pbh_probes_population. Run everything from the repository root with
`PYTHONPATH=src`. Each figure script reads only committed inputs (plus the fetched Carr et al. 2026 tables for
pbh_probes_population) and writes `outputs/figures/paper/<name>.{png,pdf}`.

## Verification

Each figure script was run on the committed inputs and its PNG compared with `prd_draft/figs/<name>.png`. The PDFs
differ only by their timestamps.

| figure | label | PNG vs paper |
|---|---|---|
| sidm_collapse_detect_psdfix | fig:sidm_collapse_detect | md5 identical |
| sidm_probes_population | fig:sidm_probes | md5 identical |
| population_sidm_both | fig:population | md5 identical |
| sidm_collapse_sigma_measure_population | fig:sidm_measure | md5 identical |
| pbh_probes_population | fig:pbh_probes | md5 identical |

Upstream checks (rerun with the ported scripts, compared with the products behind the paper):

| step | inputs used | result |
|---|---|---|
| `post_ext.py`, all 10 (source, xi_core), `LISA_RHO2_SCALE=0.8` | paper's bGO files | all arrays identical to `data/paper/sidm_collapse_ext/` |
| `pop_rate.py LISA 0 --pop` | paper's bgo_pop grids | all 35 arrays bitwise identical |
| `forecast_measure_pop.py` | paper's bgo_pop grids | all 46 arrays bitwise identical |
| `lisa_catalog.py Q3_d` (with `inclination_average=False`) | paper's Klein+16 .npy | all 11 arrays bitwise identical |
| `pbh_pop_bound.py`, `pbh_pop_exact.py` | shipped `pbh_dchi2_pop/` grids | bitwise identical (42 and 4 arrays) |
| `bgo_pop.py` (RESUME on a finished slice), `bgo_collapse.py` (geometry only) | current lisa_psd | runs, geometry equal to 1e-15 |
| `fetch_klein16.py` conversion | Klein16_Q3delays.dat.bz2 | equal to the paper's .npy |
| `fetch_pbhconstraints.sh` | github, commit ef2fb03 | tables identical to the paper's copy |

The heavy grid runs (`bgo_collapse.py`, `bgo_pop.py`, `pbh_dchi2_pop.py`) were not rerun.

## 1. sidm_collapse_detect_psdfix

```bash
python paper/paper2/sidm_collapse_detect_psdfix.py
```

Inputs: `data/sidm_collapse/post_collapse_<NAME>_xi<XI>.npz` (FIONA post, already committed),
`data/paper/sidm_collapse_ext/post_collapse_<NAME>_xi<XI>.npz` (FIONA + bGO post) and `data/cdm/native_snr.npz`.

Upstream, in order:

1. FIONA scans and `post_collapse.py`, see `scripts/7_sidm_collapse/README.md` (LISA raw scans made before
   2026-12-04 need `PSD_RESCALE=5.333333333333333`).
2. bGO extension: `scripts/7_sidm_collapse/bgo_collapse.py` via `slurm/sidm_collapse_bgo.sh`, one job per source,
   xi_core and lens-redshift index. The paper's 50 output files are shipped in `data/paper/sidm_collapse_ext/bgo.tar.gz`.
3. `scripts/7_sidm_collapse/post_ext.py <NAME> <XI>` writes `data/paper/sidm_collapse_ext/`.

```bash
mkdir -p outputs/sidm_collapse && tar xzf data/paper/sidm_collapse_ext/bgo.tar.gz -C outputs/sidm_collapse
for N in BBH_30 SMBHB_1e4 SMBHB_1e5 SMBHB_1e6 SMBHB_1e7; do for X in 0 1; do
  LISA_RHO2_SCALE=0.8 python scripts/7_sidm_collapse/post_ext.py $N $X
done; done
```

LISA PSD. The bGO LISA files of the paper (2026-12-05) used the lisa_psd of 2026-12-04 to 2026-12-17: 20/3 fix, no
4/5 inclination average. On cells where both converged, their raw Delta chi^2 is 1.250 times the FIONA post's (median
over 66-144 cells per LISA source, interquartile range 1.250-1.251 for 1e6 and 1e7, 1.257-1.276 for 1e5). LIGO is
1.003. So `LISA_RHO2_SCALE=0.8` is the right rescale for those files. A fresh `bgo_collapse.py` run with the current
lisa_psd (4/5 included by default) needs no rescale: leave `LISA_RHO2_SCALE` unset.

## 2. Population figures (SIDM)

```bash
python paper/paper2/sidm_probes_population.py
python paper/paper2/population_sidm_both.py                    # about 45 s (draws the O4/A+ forecasts)
python paper/paper2/sidm_collapse_sigma_measure_population.py
```

Inputs, all in `data/paper/populations/`:

| file | from | size |
|---|---|---|
| `pop_rate_{LIGO,LISA}_xi{0,1}.npz` | `pop_rate.py`, slimmed by `slim_pop_rate.py` | 31-49 kB |
| `forecast_measure_pop.npz` | `forecast_measure_pop.py` | 135 kB |
| `lisa_catalog_{popIII,Q3_d,Q3_nod}.npz` | `lisa_catalog.py` | 1.3 MB each |
| `gwtc_cumulative.json` | GWOSC event API, GWTC cumulative list, snapshot of 2026-12-03 (391 events) | 738 kB |
| `rho_max_{o4,aplus}.npz` | `populations.rho_max_table` (cache) | 14 kB each |
| `halo_map.npz` | `halo_map.py` (Einstein-radius table for `halo_grid.py`) | 683 kB |
| `bgo_pop.tar.gz` | the paper's 990 `bgo_pop.py` grid files (16 MB unpacked) | 5.4 MB |
| `bgo_pop_ula_LISA.tar.gz`, `pop_tau_ula*_LISA.npz` | ULA grids and their `pop_tau.py` outputs (section 5) | 2.1 MB, 18 kB each |

`sidm_probes_population.py` takes the literature table from `paper/paper2/_lit_bounds.py` (copied verbatim from the
scratch `plot_probes_collapse.py` it exec'd).

The full `pop_rate.py` outputs are 12-14 MB each. The figures need only N_lens, the <v> percentiles and n_events per
population, plus for population_sidm_both panel (a) the source grid at sigma/m = 1e2. `slim_pop_rate.py` keeps those
arrays (compressed, 31-49 kB). The figures from the slim files are md5-identical to the paper's.

Upstream, in order (scripts in `scripts/8_populations/`):

1. Population grids, `bgo_pop.py` per source (M_tot,z, z_S), xi_core and lens-redshift slice:

   ```bash
   for X in 0 1; do
     for M in 15 30 60 120 240; do for Z in 0.1 0.25 0.5 0.8 1.2; do
       sbatch -J bps_LIGO_M${M}_z${Z}_x$X slurm/bgo_pop_src.sh LIGO $M $Z $X; sleep 1
     done; done
     for M in 1e4 1e5 1e6 1e7 1e8; do for Z in 1 3 6 10 15 20; do
       sbatch -J bps_LISA_M${M}_z${Z}_x$X slurm/bgo_pop_src.sh LISA $M $Z $X; sleep 1
     done; done
   done
   ```

   The light LIGO sources (M_tot,z = 15) were split into one job per slice (`slurm/bgo_pop.sh LIGO 15 <z_S> <XI> <I>`).
   Or unpack the paper's grids: `mkdir -p outputs/populations && tar xzf data/paper/populations/bgo_pop.tar.gz -C outputs/populations`.
2. LISA catalogs: `python scripts/8_populations/fetch_klein16.py` (downloads 70 MB, 407 MB on disk, to
   `outputs/populations/klein16_catalogs/`), then `slurm/lisa_catalog.sh <model>` for popIII, Q3_d, Q3_nod.
3. Einstein-radius table (only if regenerating it): `sbatch slurm/halo_map.sh`.
4. `sbatch slurm/populations_post.sh`, which runs `pop_rate.py {LIGO,LISA} {0,1} --pop` (to `outputs/populations/`),
   `slim_pop_rate.py`, `forecast_measure_pop.py`, then the PBH steps of section 3.

bgo_pop.py history. The file was edited on 2026-12-08 (LENS=nfw/ula, POP_OUT, SPAN_NARROW env, RESUME) after the
paper's grids were made (2026-12-04). Diffing the backups (pre-conj 12-03, before_lens, before_resume, current) shows
that the only change to the SIDM path since 12-03 is the 12-04 conj(F) fix, which the grids include. With the default
LENS=collapsed the current code is the code that made the grids.

PSD. `bgo_pop.py` (and `pbh_dchi2_pop.py`) normalize each source to rho = 1, so constant PSD factors (20/3, 4/5) cancel.
The LISA catalog SNRs (`lisa_catalog.py`) apply the inclination explicitly through g(iota), with the 4/5-free PSD of
2026-12-06. The ported script therefore calls `lisa_psd(f, inclination_average=False)`. With the new default it would
average over the inclination twice.

## 3. pbh_probes_population

```bash
bash data/external_bounds/fetch_pbhconstraints.sh      # Carr et al. 2026 tables, not committed
python paper/paper2/pbh_probes_population.py
```

Inputs: `data/paper/populations/pbh_pop_exact.npz` (7 kB) and `data/external_bounds/PBHconstraints/*.dat`. The fetch
script pins commit ef2fb03 of github.com/vianvask/PBHconstraints (MIT license, see
`data/external_bounds/README_PBHconstraints.md`). Add `data/external_bounds/PBHconstraints/` to `.gitignore`. The
scratch plot read `pbh_pop_bound.npz` (8.6 MB) only for its M_PBH grid, which `pbh_pop_exact.npz` also holds, so the
large file is not shipped.

Upstream, in order (scripts in `scripts/10_pbh_population/`):

1. Point-lens grids, `pbh_dchi2_pop.py <DET> <M_tot,z> <z_S>` via `slurm/pbh_dchi2_pop.sh`:
   LIGO M_tot,z in {15, 30, 60, 120, 240} at z_S = 0.105, then the same with `MASS_EXT=1`, then
   `python scripts/10_pbh_population/merge_ligo_ext.py`. LISA M_tot,z in {1e4, ..., 1e8} x z_S in {1, 3, 6, 10, 15, 20}.
   The paper's 36 merged grids are shipped in `data/paper/populations/pbh_dchi2_pop/` (2.4 MB). They also contain
   one partial node (LISA M_tot,z = 8e6 at z_S = 3), which `pbh_pop_bound.py` drops.
2. `PBH_POP_DIR=data/paper/populations/pbh_dchi2_pop python scripts/10_pbh_population/pbh_pop_bound.py`
   (to `outputs/pbh_population/pbh_pop_bound.npz`, a few minutes).
3. `python scripts/10_pbh_population/pbh_pop_exact.py` (to `data/paper/populations/pbh_pop_exact.npz`).

## 4. Numbers in the text: NFW kappa = 8 concentrations (Paper II, Section sec:cdm)

```bash
python paper/paper2/numbers_nfw_concentration.py
```

Prints, for the NFW kappa = 8 mass scan at z_L = 0.05, the injected M200 = 2e2-6e4 Msun and c200 = 1.6e4-6e3, the
95% lower bound c200 > 6.2e3-8.6e3 up to M_Lz = 300 Msun, and the CDM concentration c200 of about 30 (colossus
diemer19), and checks each against the tex ("matches paper: True"). Inputs: the shipped posteriors
`results/posteriors/fiona/NFW_glworia_repro_mlz{3,...,1000}_kappa8_*_0.npz` (upstream: the NFW scan of the
inference section above). The paper's bounds were computed on a random subsample of 2000 posterior samples per run
(numpy `default_rng(0)`), which the script repeats. With all samples the bounds are 1-2% lower, c200 > 6.1e3-8.5e3
(printed too).

## 5. Numbers in the text: ULA lensed-event counts for LISA (Paper II, Section sec:ula)

```bash
python paper/paper2/numbers_ula_population.py
```

Prints the expected numbers of LISA events lensed by ULA halos in four years, per seed model, for m_a = 1e-20,
1e-19 and 1e-18 eV (Q3_nod: 0.35, 0.44, 0.02, the other two models below 0.08), the 3 events needed for a 95%
exclusion and the LIGO tau per event (about 1e-9), and checks them against the tex. Inputs:
`data/paper/populations/pop_tau_ula{1e-20,1e-19,1e-18}_LISA.npz` (18 kB each) and `data/paper/ula_detect/final_BBH_30_*.npz`.

Upstream (scripts in `scripts/8_populations/`):

1. ULA population grids, `bgo_pop.py` with `LENS=ula`, for the 30 LISA sources of section 2 at xi_core = 0, per m_a:

   ```bash
   for MA in 1e-20 1e-19 1e-18; do
     for M in 1e4 1e5 1e6 1e7 1e8; do for Z in 1 3 6 10 15 20; do
       LENS=ula MA=$MA W_BGO=300 SPAN_NARROW=0 POP_OUT=outputs/populations/bgo_pop_ula$MA \
         sbatch -J bpu_LISA_M${M}_z${Z}_$MA slurm/bgo_pop_src.sh LISA $M $Z 0; sleep 1
     done; done
   done
   ```

   Or unpack the paper's grids (270 files and 4 MB per m_a), 2.1 MB compressed:
   `mkdir -p outputs/populations && tar xzf data/paper/populations/bgo_pop_ula_LISA.tar.gz -C outputs/populations`
2. `python scripts/8_populations/pop_tau.py ula LISA <m_a>` for each m_a (about 10 s each, to `outputs/populations/`),
   then copy `pop_tau_ula<m_a>_LISA.npz` to `data/paper/populations/`.

Verification: on 2026-12-18 step 2 on the unpacked grids gave files identical in every array to the shipped ones.

## Not reproducible from the repository alone

- The Klein+16 catalogs (external download, step 2 of section 2) and the Carr et al. 2026 tables (fetch script).
- The FIONA raw scans behind `data/sidm_collapse/` (33 GB, see `scripts/7_sidm_collapse/README.md`).
- The GWTC snapshot cannot be re-downloaded as is: the live GWOSC list (https://gwosc.org/eventapi/json/GWTC/) has 492
  events as of 2026-12-18, a superset of the shipped 391.

## Numbers quoted in the text

Every quoted number of both papers is printed by a `numbers_*.py` script in `paper/paper1/` or `paper/paper2/`, which
compares it with the value written in the paper and prints `matches paper: True/False` per number and
`all match paper: True/False` at the end. `paper/make_all.sh` runs them all. A few checks print False on purpose: they flag
places where the paper text disagrees with the data, listed under "Mismatches" in the sections below.

## Numbers in the text of Paper I

Scripts (each has `make()` and prints "matches paper: True/False" per quoted number and "all match paper" at the end):

- `paper/paper1/numbers_fisher_bands.py` (Secs. II C and III: bands in w, unlensed LIGO SNRs)
- `paper/paper1/numbers_fisher_timing.py` (Abstract, Sec. III, Conclusions: Fisher wall time)
- `paper/paper1/numbers_fisher_step.py` (Sec. III A: finite-difference step converged to 1%)
- `paper/paper1/numbers_glworia_offsets.py` (Sec. IV C: agreement with glworia, source-parameter offsets)
- `paper/paper1/numbers_table.py` (Sec. IV B and App. B: table size, build cost, lookup time, accuracy, self-checks)
- `paper/paper1/numbers_quadrature.py` (App. B: derivation of the quadrature schedule)
- `paper/paper1/numbers_time_reference.py` (App. A: time shift of the absolute Fermat reference)
- `paper/paper1/numbers_noise_identity.py` (App. A: noise realization identical to glworia's and across bilby releases)

New upstream scripts: `scripts/1_fisher/fisher_timing.py`, `scripts/1_fisher/fisher_step_convergence.py`,
`scripts/3_table/time_table_lookup.py`. New data: `data/paper/paper1/` (6 small files, 46 kB in all, listed per section).

All commands run from the repository root with `PYTHONPATH=src`. Each numbers script takes a few seconds on a login
node (`numbers_noise_identity.py` about 10 s, it draws the noise with bilby).

### Bands of the Fisher sources and unlensed LIGO SNRs (Secs. II C, III)

```bash
python paper/paper1/numbers_fisher_bands.py
```

Prints the band of each forecast source in w = 8 pi G M_Lz f / c^3 (starts 0.17-4.2, ends 21-250), the prior's w range
(2.5e-4 to 254), c^3/(8 pi G Msun) = 8.1e3, and the unlensed LIGO SNRs (5.74 for the BNS to 107.2 for 60+60 Msun), and
checks them against "w ~ 0.2-4 ... w ~ 20-250", "w = 250 ... w ~ 20-40", "6 to 107" and "w ~ 30 ... w ~ 50". Inputs:
`data/fisher_waveforms.npz`, `data/fisher_covariances.npz` (upstream: `scripts/1_fisher/fisher_forecasts.py compute`,
`scripts/5_figures/plot_fisher_waveforms.py compute`). Verification: the lensed LIGO SNR computed the same way
reproduces the shipped `LIGO_*_snr` to 0.2%. Result: all match paper: True.

### Fisher wall time (Abstract, Sec. III, Conclusions)

```bash
python paper/paper1/numbers_fisher_timing.py
```

Reads the paper's timing log, `data/paper/paper1/fisher_timing_paper_60303847.log` (586 B, the run of 2026-11-13 on one
exclusive 112-core Intel Xeon Platinum 8480CL node of the sapphire partition, Slurm job 60303847, recovered from the
scratch area), and checks "3-15 s" (2.6-14.9 s) per lens mass, "22-29 s" (22.1-28.5 s) for 100 source positions, and
the abstract's O(10) s. It also prints the rerun `data/paper/paper1/fisher_timing_test_node.json` (3.7 kB) next to it.

Upstream, the measurement itself (ported from the scratch script that made the paper's log):

```bash
srun -p test -N 1 -c 112 --exclusive --mem=200G -t 60 \
    python scripts/1_fisher/fisher_timing.py --out data/paper/paper1/fisher_timing_test_node.json
```

112-core caveat. The FASRC test partition nodes are the same 112-core Xeon 8480CL (Sapphire Rapids) machines as the
sapphire nodes of the paper's run, so the rerun is a like-for-like repeat. It was made on 2026-12-18 (job 3485708,
holy8a24601, exclusive): 2.7-14.5 s and 22.3-28.7 s, within 0.4 s of the paper's numbers for every source. On another
machine, or with fewer cores, the times scale roughly with the core count and are not comparable. The rerun is printed
for information only and is not part of "all match paper". Result: all match paper: True.

### Finite-difference step of the Fisher derivatives (Sec. III A)

```bash
python paper/paper1/numbers_fisher_step.py
```

Checks "step size eps ~ 2e-5, for which the forecasts are converged to within 1%". Input:
`data/paper/paper1/fisher_step_convergence.json` (33 kB), made by

```bash
srun -p test -N 1 -c 112 --exclusive --mem=200G -t 60 \
    python scripts/1_fisher/fisher_step_convergence.py --out data/paper/paper1/fisher_step_convergence.json
```

(about 5 minutes on 112 cores, job 3485708). It recomputes the Fisher matrix of all nine sources as
`fisher_forecasts.py compute` does, at eps = 2e-5 with 1024 frequencies (reproduces `data/fisher_covariances.npz` to
2e-13) and at eps = 5e-6, 1e-5, 4e-5 and 256, 2048 frequencies. Halving or doubling the step changes no sigma by more
than 0.45% (the largest change is for the 10^6 binary, the others change by < 0.01%), so the claim holds. For reference,
2048 frequencies agree with 1024 to 0.45%, but 256 frequencies are not enough for the 30+30 Msun binary (21%). The
docstring of `fisher_forecasts.py` mentions a check "within 1% of 256 frequencies and 5e-6": that combined check does
not hold for the 30+30 binary, but the paper quotes only the step. Result: all match paper: True.

### Agreement with glworia and source-parameter offsets (Sec. IV C)

```bash
python paper/paper1/numbers_glworia_offsets.py
```

Port of cells 23 and 31 of the scratch notebook `0-fiona_vs_glworia_benchmarks.ipynb` (log10 M_Lz, offsets in units of
each pipeline's posterior standard deviation, truth = `infer_with_fiona.posteriors.INJECTION`). Prints, for the
strongly lensed case, (median - truth)/sigma of every source parameter in both pipelines: the largest are the phase
(+2.07 / +2.01) and the chirp mass (+1.97 / +1.98), the same two in both pipelines, so "within 2.1 sigma" and
"the largest offsets, in the phase and the chirp mass, are the same in both pipelines" hold. Also checks the lens
offsets 0.80/0.35/0.34 sigma, the largest median difference 0.057 sigma ("0.06 sigma") and x_c 14% wider. Inputs: the
shipped posteriors of the four benchmarks in `results/posteriors/{fiona,glworia}/`. Result: all match paper: False,
because of the known width mismatch: "standard deviations agree to within 4%" is not reproduced (largest offset 6.5%
for log10 M_Lz, 5.8% for a_1, both in the strongly lensed case, and larger with 68% interval widths).

### Interpolation table (Sec. IV B, App. B)

```bash
python paper/paper1/numbers_table.py
```

Checks the table layout 201 x 201 x 8452 (rebuilt with `table.make_w_grid`), 5.5 GB ("5 GB"), 86 core-hours and
0.9 ms per node from the 46 min build, the self-checks of the four benchmark runs (0.076%, 0.059%, 0.082%, 0.112%,
from `data/paper/paper1/selfcheck_cis_benchmarks.log`, 2.4 kB, the first lines of the runs' Slurm logs 51188811/17/19/21
with the scratch path shortened), and the lookup time from `data/paper/paper1/table_lookup_timing.json` (1.1 kB), made by

```bash
srun -p test -c 4 --mem=24G -t 20 python scripts/3_table/time_table_lookup.py \
    --out data/paper/paper1/table_lookup_timing.json
```

Not checked from committed data: the 130-lens accuracy (median 0.03%, 95th percentile 0.2%, maximum 1.0%) and the
~26% inside the caustic band. They come from `scripts/3_table/validate_table_cis.py` Stage B (job 48205398), whose
output json was not kept, and redoing it needs the 46 min table build plus direct FIONA at 200 test lenses (hours on a
112-core node). The README section 3 command writes `outputs/checks/table_validation_cis.json`, and if that file
exists the script computes and checks the four numbers from it. The 46 min build time is likewise taken from the build
record (2,777 s), not from a committed log. Result: all match paper: False, because of the lookup time (see the
mismatch list).

### Quadrature schedule (App. B)

```bash
python paper/paper1/numbers_quadrature.py
```

Checks 66 lenses (6 x_c x 11 y, read from `derive_quadrature_schedule.py`), 122 frequencies between w = 2e-4 and 254
(its `--w-high-ext` grid rebuilt), n up to 1,024,000 certified against 512,000, the 15-25% tier-edge margin
(`MARGIN_RISING = 1.15`, `MARGIN_FALLING = 1.25` in `src/infer_with_fiona/quadrature/schedule_cis.py`), the floor of 500
nodes, and "about twice our analytic estimate": at the edge where the requirement reaches each tier, measured n over
the script's first-principles `n_model(w, y = 5, 1e-3)` has median 1.78 (range 1.39-2.34, 19 tiers). The floor tier is
the exception, 500 against a model window condition of 442 (500 is the smallest 250 x 2^k count above it). The
derivation (job 48174280, hours on a 112-core node) and the independent check (job 48182125) are not rerun and their
raw output no longer exists. The committed result is the tier table in `schedule_cis.py`. Rerun with
`python scripts/2_convergence/derive_quadrature_schedule.py --n-ref 1024000 --w-high-ext` (README section 2).
Result: all match paper: True.

### Time reference (App. A)

```bash
python paper/paper1/numbers_time_reference.py
```

Computes dt = 4 G M_Lz phi_min / c^3 over the prior (phi_min from `amplification.phi_min_image`, caustic band
excluded): -217 ms (M_Lz = 2000, y = 5, x_c = 0) to -0.001 ms, a span of 217 ms ("~200 ms"). Not checked: "a factor of
three to four" more likelihood evaluations per iteration with the absolute reference. It was measured on superseded
runs (jobs 48904411-14 against 49029033-37) whose output was removed by the scratch purge, and reproducing it needs a
day-long benchmark run with `run_inference_cis.py --time-reference absolute`. Result: all match paper: True (for the
time shift).

### Noise realization (App. A)

```bash
python paper/paper1/numbers_noise_identity.py           # a few seconds
python paper/paper1/numbers_noise_identity.py --scan    # redo the release scan (pip, network, ~3 min)
```

Checks that the four glworia benchmark configs request the same seed (1234), duration, sampling rate and start time as
`run_inference_cis.py`, that the installed bilby draws the same H1+L1 noise (SHA-256 of the frequency-domain strain)
through our call sequence and through glworia's `PE_full.py` call sequence, and that
`data/paper/paper1/bilby_noise_fingerprints.json` (3.7 kB) holds one single fingerprint for all 16 bilby releases from
2.1.2 to 2.8.1. The scan pip-installs each release without dependencies into `outputs/bilby_versions/` on top of the
glow311 environment. Releases up to 2.4.0 import a scipy function removed in scipy 1.14, so scipy 1.13.1 is added to
their directory (the noise comes from numpy's generator). Caveat: glworia's call sequence is replayed, glworia itself is
not run (its released script needs its interpolation tables). Result: all match paper: True.

### Per-number summary

| Paper I quantity | computed | paper | match |
|---|---|---|---|
| Fisher time per lens mass | 2.6-14.9 s (rerun 2.7-14.5 s) | 3-15 s, O(10) s | True |
| 100 source positions | 22.1-28.5 s (rerun 22.3-28.7 s) | 22-29 s | True |
| step converged | max change 0.45% for eps x0.5, x2 | eps ~ 2e-5, 1% | True |
| band starts / ends | 0.17-4.2 / 21-250 | 0.2-4 / 20-250 | True |
| LISA band ends | 250, then 41, 22, 21 | 250, then 20-40 | True |
| LIGO band ends | 43, 55, 43, then 28.5, 24.7 | ~50, then ~30 | True |
| LIGO unlensed SNR | 5.74-107.2 | 6-107 | True |
| source parameters (strong) | 2.07 sigma (phase), 1.97 (chirp mass), both pipelines | 2.1 sigma, phase and chirp mass | True |
| width agreement | 6.5% (log10 M_Lz), 5.8% (a_1) | 4% | False |
| tier-edge margin | 15%, 25% | 15-25% | True |
| floor | 500 | ~500 | True |
| measured / analytic | median 1.78 | about twice | True |
| caustic-band error | not checked (output not kept) | ~26% | n/a |
| 130-lens accuracy | not checked (output not kept) | 0.03% / 0.2% / 1.0% | n/a |
| self-check at injections | 0.059-0.112% | below 0.11% | True (rounded) |
| time shift span | 217 ms | ~200 ms | True |
| evaluations per iteration | not checked (runs purged) | x3-4 | n/a |
| table lookup | 0.26 ms (0.34 ms with bGO blend) | 0.4 ms | False |
| noise identity | 1 fingerprint, 16 releases 2.1.2-2.8.1, ours = glworia's sequence | identical | True |
| table size / cost | 5.5 GB, 85.9 core-hours, 0.91 ms per node | 5 GB, 86, ~1 ms | True |

Mismatches and flags:

1. Sec. IV C and Conclusions "standard deviations agree to within 4%": 6.5% (log10 M_Lz, strong) and 5.8% (a_1,
   strong). The origin notebook shows 1.06 as well. Text should say "6%" (or "7%").
2. Sec. IV B "returns F for a full frequency array in 0.4 ms": the current code takes 0.26 ms (0.34 ms with the bGO
   blend). The 0.4 ms is the 0.44 ms that `validate_table_cis.py` printed in September. The statement errs on the slow
   side, so the argument holds. Text could say "0.3 ms".
3. App. B "below 0.11%": the largest self-check is 0.112%, which rounds to 0.11% but is not below it. "at most 0.11%"
   would be exact.

Scripts of this group (Paper II numbers of the text, CDM, NFW, single-event posteriors and ULA):

- `paper/paper2/numbers_single_event.py`
- `paper/paper2/numbers_nfw_kappa_edge.py`
- `paper/paper2/numbers_cdm_halos.py`
- `paper/paper2/numbers_ula_soliton.py`
- `paper/paper2/numbers_ula_detect.py`

All commands run from the repository root with `PYTHONPATH=src` and `~/.conda/envs/glow311/bin/python`. Each
script has a `make()` function, prints every number next to the paper's value, one line "<label>: matches paper:
True/False" per number, and "all match paper: True/False" at the end. Each runs in under 20 s on a login node.
Checked on 2026-12-18 against `prd_draft/paper2_dm_constraints.tex`.


### numbers_single_event (Paper II, Sections sec:mass_scans and sec:pbh)

    python paper/paper2/numbers_single_event.py

Numbers: NFW kappa > 2.2 at 3 Msun and > 6.3 at 300 Msun (2 sigma), 6.4 <= kappa <= 8.9 at 1000 Msun (1 sigma),
collapsed SIDM at 100 Msun with y within 0.3 sigma and M_Lz 1.4 sigma low, PBH 2 sigma intervals [41-128] and
[723-1154] Msun.

Inputs: `results/posteriors/fiona/NFW_..._mlz{3,300,1000}_kappa8_..._0.npz`, `SIDM_..._mlz100_xi0_..._0.npz`,
`PBH_..._mlz{100,1000}_..._0.npz`.

Upstream: the shipped inference runs (`scripts/4_inference/run_inference_ula_pbh.py`, extracted with
`scripts/4_inference/extract_posteriors.py --ship`).

Verification: all 7 match (2.174, 6.306, 6.435-8.900, +0.329 and -1.382 sigma, 41.1-127.6, 722.5-1153.8). The SIDM y
offset is +0.33 sigma, so "within 0.3 sigma" holds at the quoted precision only.


### numbers_nfw_kappa_edge (Paper II, Section sec:mass_scans, NFW at 1000 Msun)

    python paper/paper2/numbers_nfw_kappa_edge.py

Numbers: "Below kappa ~ 5.9 the best-fitting M_Lz exceeds the upper edge of its prior, 2000 Msun, and the sharp lower
edge of the M_Lz posterior near 630 Msun corresponds to kappa = 10". Computed from the posterior ridge (cubic fit of
log10 M_Lz against kappa, residual 0.004 dex): it reaches M_Lz = 2000 at kappa = 5.85, where the kappa posterior ends
(1st percentile 5.91, minimum 5.84), and gives M_Lz = 632 at kappa = 10, where the M_Lz posterior ends (minimum 628).

Inputs: `results/posteriors/fiona/NFW_..._mlz1000_kappa8_..._0.npz`, `data/paper/cdm_ula/kappa_edge_check.json`
(48 KB, supporting check only).

Upstream of the json: `scripts/6_cdm_halos/nfw_kappa_edge_check.py` (port of `claude_scratch_tools/nfw/
kappa_edge_check.py`, Slurm job 59059696 of 2026-11-08, about 1.5 h on 112 cores, needs the run's result.json and the
NFWkappa table cache). It shows that the likelihood along kappa at the maximum-likelihood sample is the same from
the table and from direct FIONA (largest difference 8.8 in ln L over a range of 8754), so the edge is not a table
artifact. The shipped json is the scratch output, copied unchanged. Its (kappa, M_Lz) grid at fixed y does not give
the paper's 5.9 (the best-fitting M_Lz at fixed y reaches 2000 only below kappa ~ 5), which is why the numbers are
taken from the posterior ridge.

Verification: all 4 checks match (5.85 and 5.91 round to 5.9, 628 and 632 round to 630).


### numbers_cdm_halos (Paper II, Section sec:cdm, and the 30% statement of Section sec:ula)

    python paper/paper2/numbers_cdm_halos.py

Port of `claude_scratch_tools/cdm_imr_text/cdm_numbers.py` and `claude_scratch_tools/rate_audit/audit5.py`. Lens
halfway to the source (z_L index 2), converged halos only, 3 sigma likelihood-ratio test.

Inputs: `data/cdm/fiona_cdm_rate_post_SMBHB_{1e4,1e5,1e6,1e7}_imr.npz`, `data/cdm/fiona_cdm_LIGO_BBH_30_{steep_core,
cis_x2}.npz`. Upstream: `scripts/6_cdm_halos/README.md`.

| number (paper) | computed | match |
|---|---|---|
| every LIGO halo converged | all 99 (M200, b) converged | True |
| LISA converged up to 1e10-1e12 | 1.8e10, 1.0e10, 5.6e10, 3.2e12 (1e4..1e7), for 0.3 <= b/r_F <= 3 | True (3.2e12 is log10 12.5, rounds to 1e12) |
| b_max ~ 0.3-0.6 r_F at 1e8 | 0.34, 0.59 | True |
| refit lowers Delta chi^2 by 3% and 16-21% | 2.8-3.3%, 15.8-21.0% (every converged detected halo, up to 1e10 and 5.6e10) | True |
| b_max ~ 2-2.5 r_F at 1e10, both criteria | 2.00, 2.48 (3 sigma), 1.76, 2.02 (B >= 100) | True |
| r_F 3-60 pc | 2.52-62.6 pc | True |
| about two-thirds of tau from 1e8-1e9 | 0.61 (1e5), 0.56 (1e6) | False |
| sigma(ln c200) marginalized over M200 > 3 for every detected halo | min 3.46 (1e5), 102 (1e6) at b = r_F, M200 <= 3.3e10 | True |
| sigma(ln c200 \| M200) < 0.37 for nearly all detected | 6 of 6, 7 of 8 | True |
| one-z_L tau within 30% of the full integral | ratio 1.10-1.16 (both binaries, three criteria) | True |

Caveats printed by the script: sigma(ln c200) marginalized over M200 is 1.64 for the 1e5 binary at b = 0.3 r_F, and
0.1 for the 1e6 binary at 5.6e10 Msun (converged and detected, above the 3.3e10 range of Fig. cdm_nfw_fisher), so
"exceeds 3 for every detected halo" holds at b = r_F and M200 <= 3.3e10. With M200 <= 3.3e10 only, the refit range of
the 1e6 binary would be 17-21%.


### numbers_ula_soliton (Paper II, Sections sec:mass_scans and sec:ula)

    python paper/paper2/numbers_ula_soliton.py

Numbers: r_s < 0.65 (95%), the second noise realization (weaker maximum at r_s ~ 0.4, upper limit barely shifts),
the coefficient 1.03e-17 eV of Eq. ma_soliton, soliton dominance (envelope mean convergence below 0.13, soliton
94-99% of the mass within the Einstein radius), the ULANFW injection (m_a ~ 1e-17 eV, M200 ~ 4e8 Msun, soliton ~98%),
the soliton-only fit of it (within 0.1 sigma, ln B = -0.6), the likelihood-ratio limit m_a > 9.9e-18 eV and its
+-12% z_L shift (port of `DMI/0-ula_resolvable_pe.ipynb` cell 14), and m_a > 9.1e-18 eV from the r_s = 0.1 and 0.3
injections. The m_a conversion and P(z_L) are imported from `paper/paper2/ula_soliton_ma_density.py` with the same
random sequence.

Inputs: `results/posteriors/fiona/ULA_..._mlz1000_rs{0.1,0.3,0.5}_..._0.npz`, `ULA_..._mlz1000_rs0.5_..._seed5678_0.npz`
(new, 750 KB), `ULA_..._mlz1000_rs0.5_..._injULANFW_0.npz`, `ULANFW_..._mlz1000_rs0.5_..._0.npz`,
`data/paper/cdm_ula/soliton_dominance.json` (new, 27 KB).

Upstream: `python scripts/9_ula/ship_seedcheck.py` (seed-5678 posterior from `outputs/runs/ULA_noise_seed_check/`,
byte-identical on rerun) and `srun -p test -c 2 --mem=4G -t 30 python scripts/9_ula/soliton_dominance.py` (about
8 min). See `scripts/9_ula/README.md`.

| number (paper) | computed | match |
|---|---|---|
| r_s < 0.65 (95%) | 0.6535 | True |
| second realization: weaker maximum at r_s ~ 0.4 | KDE maximum 0.424 (density 2.31, against 3.21 at 0.509 for seed 1234) | True |
| upper limit barely shifts | 0.604 against 0.654 | True |
| coefficient 1.03e-17 eV | 1.027e-17 | True |
| envelope mean convergence below 0.13 (M200 <= 1e10) | 0.134 (0.128 for m_a <= 3e-16 eV) | False |
| soliton 94-99% within xi_E | 94.0-99.4% (93.9-99.4% with the physical rho_c) | True |
| ULANFW injection m_a ~ 1e-17, M200 ~ 4e8, ~98% | 1.06e-17 eV, 3.51e8, 97.8% | True |
| soliton-only fit within 0.1 sigma | -0.060, +0.061, +0.023 sigma (M_Lz, y, r_s) | True |
| ln B = -0.6 | -0.64 | True |
| likelihood-ratio limit 9.9e-18 eV | 9.894e-18 | True |
| z_L shift about +-12% | -10.4%, +13.7% (mean 12.0%) | True |
| r_s = 0.1 and 0.3 give m_a > 9.1e-18 | 9.041e-18, 9.034e-18 (Bayesian 95%) | False |


### numbers_ula_detect (Paper II, Section sec:ula)

    python paper/paper2/numbers_ula_detect.py

Inputs: `data/paper/ula_lisa_fisher/fisher_soliton_LISA_mbbh{1e4..1e7}.npz`, `data/paper/ula_detect/final_*.npz`.
Upstream: `scripts/9_ula/README.md`. Uses the rules of `ula_probes_lisa.py` (resolved if r_s > 2 sigma(r_s), y = 0.3)
and `ula_detect.py` (largest Delta chi^2 over 0.3 <= b/xi_0 <= 3, threshold 16.3).

| number (paper) | computed | match |
|---|---|---|
| LISA solitons resolved from M_Lz ~ 4e5, 4e5, 2e6, 7e7 | 4.0e5, 4.0e5, 2.3e6, 7.2e7 | True |
| LIGO 3 sigma from M200 ~ 3e6, 7e6, 1e8, 3e9 (1e-16..1e-19 eV) | 2.9e6, 7.1e6, 1.2e8, 2.7e9 (crossing interpolated between grid nodes, first detected nodes 3.2e6, 1.0e7, 1.8e8, 3.2e9) | True |
| peaks at (1.6-4.6)e3 | 1596, 3254, 4549 | False (4549 rounds to 4.5e3) |
| levels off at ~1.3e3 | 1.27e3, 1.28e3, 1.27e3 | True |
| heaviest halos b_max ~ 2.0-2.4 xi_0 | 2.02, 2.02, 2.39 | True |
| 1e-20 eV: only 3e10 halos, within 0.3 xi_0 | only 3.2e10, b_max 0.33 | True |
| 1e-15 eV: only above 3e9 | from 3.2e9 | True |
| 1e-15 eV: inside b = xi_0 | b_max 0.58, 0.74, 0.83, 1.55, 1.82 (3.2e9..3.2e10) | False |
| none at 1e-14 eV | largest Delta chi^2 1.2 | True |
| LISA detected from 3e7 (1e-19) and 6e8 (1e-20) | 3.2e7, 5.6e8 | True |
| LISA b_max ~ 9-10 xi_0 | 11.0 (1e-19, beyond-grid file), 8.8 (1e-20), M200 <= 3.2e10 | True (within a unit) |

Scripts of this group (Paper II, SIDM numbers in the text):

- `paper/paper2/numbers_sidm_cis.py`
- `paper/paper2/numbers_sidm_collapse.py`
- `paper/paper2/numbers_sidm_population.py`

Each prints the computed values next to the paper's, one "matches paper: True/False" line per number and
"all match paper: True/False" at the end. Run from the repository root with `PYTHONPATH=src`.

### Numbers in the text: cored SIDM from the CIS lens (Paper II, Section sec:sidm)

```bash
python paper/paper2/numbers_sidm_cis.py        # about 10 s
```

Prints the coefficient of Eq. sidm_sigma (4.31e-6 cm^2/g, with the exponents 1/4, 7/4 and 3/2 checked numerically),
<v> = 3.9 km/s at M_Lz = 100 Msun, the halo ages t_age = 8.4-9.9 Gyr at z_L = 0.05 and 2.8-3.6 Gyr at z_L = 1 for
M200 = 1e6-1e10 Msun (`scripts/8_populations/halo_age.py`), and the CIS mass-scan limits with the lens redshift
marginalized (Eq. pzL), sigma/m < 1.5e-6 cm^2/g at M_Lz = 100 Msun and 1.4e-8 at 1000 Msun, <v> = 4.0-7.1 km/s.
The limit is the 95% quantile for a prior flat in sigma/m (samples weighted by x_c), as in the former notebook 04
(commit 94f7f9c, cells 9, 11, 15), whose code is copied unchanged, including its random seed and its flat cosmology
(H0 = 70, Om = 0.3, as `infer_with_fiona.dm_conversions`). Inputs: the shipped CIS posteriors
`results/posteriors/fiona/CIS_glworia_repro_mlz{30,100,300,1000}_xc0.02_y0.3_*_0.npz`.

Verification: all 8 numbers match. The four limits are identical to the old notebook output (1.8e-6, 1.5e-6, 8.5e-8,
1.4e-8 at M_Lz = 30, 100, 300, 1000).

### Numbers in the text: collapsed SIDM halos (Paper II, Sections mass_scans, sidm_collapse, Conclusions)

```bash
python paper/paper2/numbers_sidm_collapse.py   # about 30 s
```

Prints and checks:

- R_E/r_s of the injected halos (0.0023 and 0.0064 at M_Lz = 100 for xi_core = 0 and 1) and the change of the
  deflection within 3 R_E when kappa is scaled by 0.1-3 or c200 set to 10-60 (at most 0.7%),
- the cusp mass fraction of the injected halos, f_central = M_central(<s)/M_TNFW(<r200), 4.2-11.0%,
- the bGO versus FIONA b_max agreement on the overlap cells of `post_ext.py`,
- the detectability numbers of Fig. sidm_collapse_detect_psdfix at b = xi_0 (halfway slice): uncollapsed LIGO
  Delta chi^2 <= 1.4e-6, LIGO onsets 1.05e4 and 663 Msun (log-interpolated crossing of 16.3), plateau 182 and 174
  (0.17 rho^2), LISA onsets 1.8e5-5.6e7 (xi_core = 1) and 5.6e5-3.2e8 (xi_core = 0) Msun (first detected grid node),
  b_max 4.1-20 xi_0, sigma(xi_core) 0.074-0.21 at M200 = 5.6e7-1e9 for the 1e5 and 1e6 binaries,
- the conditional lower bound sigma/m > 86-179 cm^2/g at <v> = 0.37-1.06 km/s (M_Lz = 30-1000, xi_core = 0 and 1).

Inputs: `data/sidm_collapse/post_collapse_*.npz`, `data/paper/sidm_collapse_ext/post_collapse_*.npz`,
`data/paper/sidm/collapse_lens_checks.npz` (4 kB), `data/paper/populations/halo_map.npz` and the shipped SIDM scan
posteriors `results/posteriors/fiona/SIDM_glworia_repro_mlz{30,100,300,1000}_xi{0,1}_*_0.npz`.

Upstream (scripts in `scripts/7_sidm_collapse/`, see its README):

1. `lower_bound.py`, called by the numbers script (port of claude_scratch_tools/sidm_collapse_bounds/lower_bound.py,
   same seed and draw order, output bit-identical to the original `lower_bound.npz`).
2. `collapse_lens_checks.py` (about 5 min on a compute node), writes `data/paper/sidm/collapse_lens_checks.npz`.
   Its kappa/c200 part is a port of claude_scratch_tools/sidm_collapse_inference/kc_sens.py.
3. The detectability posts: `post_collapse.py` and `post_ext.py` (unchanged, shipped outputs).

Verification: 13 of 14 checks match. bGO versus FIONA b_max: see the mismatch list below.

### Numbers in the text: SIDM population checks (Paper II, Sections sidm_collapse and Discussion)

```bash
python paper/paper2/numbers_sidm_population.py   # about 1.5 min: srun -p test -c 2 --mem=8G -t 30 ...
```

Prints and checks: 273 GWTC binary black holes (p_astro > 0.5), 46.4 and 750.1 detected per year for O4 and A+
(`populations.py`), the mean tau per LISA event at sigma/m = 1e2 (0.0011-0.021 for xi_core = 0, 0.0095-0.26 for
xi_core = 1), the leave-one-out interpolation error of `pop_rate.event_tau`, the bootstrap of the drawn LISA events
(limits change by at most 5.6%), the M200 cut at 1e10 Msun (limits weaker by 1.19-1.41, <v> = 24-35 km/s), the share
of tau from cells at the b = 20 xi_0 cap (up to 16.7%, Q3_d with xi_core = 1), the mass ratio q = 0.3 (sum of b_max^2
changes by 5.8% for LISA, 0% for LIGO), and the popIII events below the grid (19.0% of the events, at most 4.1% of
N_lens).

Inputs (data/paper/sidm/, 10.9 MB in all):

- `pop_rate_grid_{LIGO,LISA}_xi{0,1}.npz` (2.3-3.0 MB each): the full tau grids of `pop_rate.py`, the paper's runs.
  The per-population fields of the same runs are the shipped `data/paper/populations/pop_rate_*.npz` (checked equal).
- `pop_rate_mcut1e10_LISA.npz` (22 kB): limits of `pop_rate.py` with `M_TAU_MAX=1e10`.
- `pop_cap_share_LISA.npz` (9 kB): `pop_cap_share.py`.
- `q{1,0.3}_{LISA_M1e+06_z3,LIGO_M60_z0.5}_xi0_z4.npz` (16 kB each): `bgo_pop_q.py`.
- and from data/paper/populations/: the GWTC snapshot, `rho_max_{o4,aplus}.npz`, the LISA catalogs, the slim
  `pop_rate_LISA_xi{0,1}.npz` and `bgo_pop.tar.gz` (read in place for the q = 1 comparison).

Upstream: the commands in `scripts/8_populations/README.md` (section "Population checks quoted in Paper II"). The
shipped files were made from the paper's pop_rate.py outputs of 2026-12-05/06 with `slim_pop_checks.py`
(`POP_OUT_DIR` pointing at them) and `pop_cap_share.py` on the shipped grids. `bgo_pop_q.py` outputs are the original
check runs (2026-12-05), not rerun (one compute-node job each).

Verification: 11 of 12 checks match. Interpolation accuracy: see the mismatch list below.

### Mismatches and soft flags (no tex was edited)

- bGO agrees with FIONA "to within 4% in b_max" (Sec. sidm_collapse): with the shipped (post-PSD-fix) files the
  largest difference over the overlap cells is 9.2% (SMBHB_1e4, xi_core = 0, and 5.1% for xi_core = 1, with medians <= 1.7%).
  At the halfway slice used by the figure it is at most 3.3%. The 4% came from the post_ext logs of 2026-11-29
  (max 3.7%), before the LISA PSD fix.
- Interpolation "accurate to 5% between grid points": the leave-one-out test (twice the grid spacing, an upper bound)
  gives at most 5% along z_S at every node except the LISA z_S = 3 node (14-15%), and along ln M_tot,z at most 1%
  (LIGO) but up to 30% for LISA (medians 4-6% at the 1e6 and 1e7 nodes). The 5% holds for LIGO and most of the LISA
  z_S axis, not for the LISA mass axis at doubled spacing.
- Detection onsets: the LIGO values (1e4, 7e2) are interpolated crossings between grid nodes (first detected nodes
  1.8e4 and 1.0e3), while the LISA ranges (2e5-6e7, 6e5-3e8) are first detected grid nodes (interpolated crossings
  1.0e5-5.0e7 and 3.7e5-2.5e8). Each matches under its own convention.
- R_E/r_s ~ 0.002-0.006 matches the M_Lz = 100 halos (0.0023, 0.0064). Over the whole scan, M_Lz = 3-1000, it is
  0.0014-0.0087.
- Cusp 4-11%: holds for the injected halos (4.2-11.0%). Over all halos of the detectability scan f_central spans
  4.1-30.7% (higher concentrations at low M200 and xi_core = 1).
- t_age ~ 9 and 3 Gyr are within the computed 8.4-9.9 and 2.8-3.6 Gyr (mass dependent).
- The CIS limits use the flat H0 = 70, Om = 0.3 cosmology of dm_conversions, while the paper states Planck18
  throughout (Sec. sources). The script reproduces the quoted values with the code that made them.

Scripts of this group: `paper/paper2/numbers_pbh.py` (upstream: `scripts/10_pbh_population/pbh_tau_mean.py`, and a
mean-tau1 printout added to `scripts/10_pbh_population/pbh_pop_bound.py`).

### Numbers in the text: primordial black holes (Paper II, Section sec:pbh, with the PBH numbers of the Abstract, Discussion and Conclusions)

```bash
bash data/external_bounds/fetch_pbhconstraints.sh      # once, Carr et al. 2026 tables (not committed)
python paper/paper2/numbers_pbh.py
```

Prints every PBH number of the paper next to the paper's value and checks each ("matches paper: True"), a few seconds:

- z_S = 0.108, so M_PBH differs from M_Lz by less than 11%.
- 2 sigma intervals of M_Lz of the PBH mass scan, [41-128] at 100 Msun and [723-1154] at 1000 Msun.
- Delta chi^2 = 11.8 (3 sigma, two parameters) and ln 20 = 3.0.
- Benchmark-like events, f_PBH < 0.04-0.14 for 1e4 events (see the note below).
- Mean tau1 per GWTC event above 1e3 Msun (0.023, so about 40/f_PBH events for a detection), GWTC f_PBH < 1 from
  178 Msun and < 0.5 above 1e3 Msun, O4 no bound (7.3), A+ f_PBH < 0.08.
- LISA bounds over 1e6-1e10 Msun, 4.6e-3, 1.0e-3, 1.4e-4 (popIII, Q3_d, Q3_nod), mean tau1 per event at 1e6 Msun
  3.2, 98, 45 (paper 3, 100, 45), popIII/Q3_nod = 33 (Discussion, about 30).
- Q3_nod below all Carr et al. 2026 bounds at 1.3e5-4.2e6 and 4.2e8-4.2e9 Msun, by up to 8.1 and 3.7. The strongest
  literature bound is rebuilt from the tables and checked identical to `pbh_pop_exact.npz['lit']`. The accretion and
  Segue 1 tables end at 2e4 and 1e5 Msun.
- The loudest LISA events detect a PBH out to y_max of 40-60 Einstein radii, and the loudest popIII events reach
  f_PBH tau1 = 1.2 at the bound.

Inputs (committed): `results/posteriors/fiona/PBH_glworia_repro_mlz{100,1000}_*_0.npz`, `data/pbh_detectability_LIGO.npz`
(`scripts/1_fisher/pbh_detectability.py`), `data/paper/populations/pbh_pop_exact.npz`, and
`data/paper/pbh/pbh_pop_tau_mean.npz` (8 kB). Plus the fetched `data/external_bounds/PBHconstraints/*.dat`.

Upstream of `pbh_pop_tau_mean.npz` (the 8.6 MB `pbh_pop_bound.npz` is not shipped):

```bash
PBH_POP_DIR=data/paper/populations/pbh_dchi2_pop python scripts/10_pbh_population/pbh_pop_bound.py   # ~25 min, srun -p test
python scripts/10_pbh_population/pbh_tau_mean.py       # -> data/paper/pbh/pbh_pop_tau_mean.npz
```

`pbh_pop_bound.py` now also prints the mean tau1 per event (at 1e3 and 1e6 Msun, and its range over 1e6-1e10 Msun).
Its saved output is unchanged.

Note on the benchmark bound. The 0.04-0.14 is the band of the earlier version of this paragraph, which calibrated the
detection threshold on the PBH mass scan at y = 0.3, between Delta chi^2 = 5.6 (M_Lz = 10, not recovered) and 47
(M_Lz = 30, recovered). The script reproduces it as the strongest bound of each band edge for M_PBH >= 100 Msun (0.036
and 0.139). The current text uses Delta chi^2 = 11.8 for this bound too, which gives f_PBH < 0.055-0.059 (about 0.06),
also printed.

Verification: `pbh_pop_bound.py` rerun from the shipped grids reproduces the scratch `pbh_pop_bound.npz` used for the
paper (see below), and `pbh_tau_mean.py` on it gives the shipped `pbh_pop_tau_mean.npz`. All 20 checks print
"matches paper: True".
