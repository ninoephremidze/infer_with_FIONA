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
| `SIDM_glworia_repro_mlz{3,10,30,100,300,1000}_xi{0,1}_y0.3_..._0` | mass_scan_grid_noCIS (xi0), lens_posteriors_2x2 (b) (xi0), Paper II text (xi1) |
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
| II | tab:dm_constraints | `python paper/paper2/table_dm_constraints.py` | all 11 entries match the tex |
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
