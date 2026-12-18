# Ultralight-axion halos and solitons (Paper II, Figs. `ula_detect` and `ula_probes_lisa`)

Files:

- `ula_common.py`: shared pieces (soliton + cored-NFW lens `ULAPhys`, core-halo solution `ula_params`, source and halo
  grids, import of the repo scripts `scan_detect.py`, `match_utils.py`, `fiona_cdm_rate_post.py`).
- `ula_detect.py`: FIONA scan of one (source, m_a, quadrature schedule).
- `bgo_ula.py`: beyond-geometric-optics (bGO) amplification on the same grid.
- `merge_bgo_wide.py`: LIGO, m_a = 1e-18 and 1e-19 eV only, merges the full-time-search bGO rerun of M200 >= 3e9 Msun.
- `ula_final.py`: combines FIONA (both schedules) and bGO into one Delta chi^2 per (M200, b), b_max and tau.
- `post_bext.py`: LISA 1e6+1e6, m_a = 1e-19 eV, b_max beyond the 10 xi_0 grid edge.
- `fisher_soliton_lisa.py`: LISA Fisher grids for the soliton lens.
- `rescale_fisher_grids.py`: legacy PSD rescale of Fisher grids made with the pre-fix `lisa_psd` (not needed now).
- `ship_seedcheck.py`: ships the second-noise-realization run of the LIGO soliton inference (seed 5678).
- `soliton_dominance.py`: soliton + NFW halos at the LIGO lens redshift, soliton share of the lens mass.

Working directories: the scans write to `outputs/ula_detect/{raw,bgo,final}/` (override with `$ULA_DIR`) and
`outputs/ula_lisa_fisher/` (`$ULA_FISHER_DIR`). Create the Slurm log folders first:
`mkdir -p outputs/ula_detect/logs outputs/ula_lisa_fisher/logs`.

## Fig. `ula_detect`

From the shipped inputs (`data/paper/ula_detect/final_*.npz`, 718 KB):

```bash
python paper/paper2/ula_detect.py          # -> outputs/figures/paper/ula_detect.{png,pdf}
```

Full chain. Sources BBH_30 (LIGO) and SMBHB_1e6 (LISA), m_a = 1e-20 ... 1e-14 eV (7 values). Raw FIONA files are
41 MB (LIGO) and 13 MB (LISA) each, 735 MB in total, bGO files 20.6 MB and 6.4 MB, so neither is shipped.

```bash
# 1. FIONA, two schedules, and 2. bGO (after both FIONA jobs), per (source, m_a)
for D in "LIGO BBH_30" "LISA SMBHB_1e6"; do set -- $D
  for MA in 1e-20 1e-19 1e-18 1e-17 1e-16 1e-15 1e-14; do
    J=""
    for S in steep_core cis_x2; do
      j=$(sbatch --parsable -J ulaR_$2_${MA}_$S slurm/ula_detect.sh fiona $1 $2 $MA $S); J="$J:$j"; sleep 1
    done
    sbatch -d afterok$J -c 8 --mem=32G -t 4:00:00 -J ulaRb_$2_$MA slurm/ula_detect.sh bgo $1 $2 $MA; sleep 1
  done
done
# 3. LIGO, m_a = 1e-18 and 1e-19: bGO rows M200 >= 3e9 again with the full time search, then merge
for MA in 1e-18 1e-19; do
  sbatch -c 16 --mem=48G -t 12:00:00 -J ulaW_$MA --export=ALL,SPAN_NARROW=0,OUT_TAG=_wide,M_MIN=3e9 \
      slurm/ula_detect.sh bgo LIGO BBH_30 $MA; sleep 1
done
python scripts/9_ula/merge_bgo_wide.py 1e-18 1e-19
# 4. combine, per (source, m_a)
sbatch -c 4 --mem=32G -t 3:00:00 -J ulaRf_BBH_30_1e-18 slurm/ula_detect.sh final LIGO BBH_30 1e-18   # etc.
# 5. LISA, m_a = 1e-19: FIONA at b = 7-30 xi_0 for M200 = 1e10-3.2e10, then the new b_max and tau
sbatch -J ulaBext_steep_core slurm/ula_detect_bext.sh steep_core
sbatch -J ulaBext_cis_x2 slurm/ula_detect_bext.sh cis_x2
python scripts/9_ula/post_bext.py           # -> final/final_SMBHB_1e6_1e-19_bext.npz
# 6. ship
cp outputs/ula_detect/final/final_*.npz data/paper/ula_detect/
```

Step 1 takes up to 1.7 h on 32 cores per LIGO job and about 6 min per LISA job. The wide bGO rerun of step 3 took
about 3 h (1e-18) and 6 h (1e-19, which needs more than a 4 h limit). Step 4 takes minutes for LISA and up to 1.5 h for LIGO.

LISA PSD. With the current `lisa_psd` (20/3 fix and 4/5 inclination average) no rescale is needed anywhere in this
chain. The shipped LISA files were made from raw scans of 2026-12-06, which had the 20/3 fix but not the inclination
average (stored `snr` 2689 for SMBHB_1e6, against 2405 in `data/cdm/native_snr.npz`). Step 4 for them was run with
`PSD_RESCALE=0.8` (2026-12-07). This is documented in the session transcript (sbatch with `--export=...,PSD_RESCALE=0.8`)
and confirmed from the files: every Delta chi^2 in the shipped LISA files is exactly 0.8 times the one of the 12-06
version (kept in the scratch area as `final_lisa_noincl/`), and that version equals the raw scans' Delta chi^2 with no
rescale. So the shipped files include the 4/5 factor, and the value used was 0.8, not 5.333 or 6.667. `post_bext.py`
rescales W to `native_snr.npz` itself (factor 0.8 for the 12-08 b-extension scans, 1 for fresh scans). `PSD_RESCALE`
in `ula_final.py` is only for such legacy raw scans, and its value is always (native SNR / stored `snr`)^2.

Verification of the port: `ula_final.py` rerun on the legacy raw and bGO files reproduces the shipped
`final_SMBHB_1e6_1e-20.npz` (with `PSD_RESCALE=0.8`) and `final_BBH_30_1e-16.npz` bit for bit, and `post_bext.py`
reproduces `final_SMBHB_1e6_1e-19_bext.npz` bit for bit. `ula_detect.py` and `bgo_ula.py` were checked only for their
setup (grids, imports), not rerun. `ula_common.grid`
reproduces the frequency grid, weights, mass grid and lens redshift of the raw scans (LISA weights x 0.8, as above).

## Fig. `ula_probes_lisa`

From the shipped inputs (`data/paper/ula_lisa_fisher/`, 4 files, 209 KB, plus the LIGO soliton posterior in
`results/posteriors/fiona/` for the hatched bound):

```bash
python paper/paper2/ula_probes_lisa.py     # -> outputs/figures/paper/ula_probes_lisa.png
```

Upstream:

```bash
for MB in 1e4 1e5 1e6 1e7; do sbatch -J ula_fisher_$MB slurm/ula_lisa_fisher.sh $MB; sleep 1; done
cp outputs/ula_lisa_fisher/fisher_soliton_LISA_mbbh*.npz data/paper/ula_lisa_fisher/
```

The shipped grids were computed on 2026-11-30 with the pre-fix `lisa_psd` and rescaled exactly by
`rescale_fisher_grids.py` (k = 20/3 x 4/5). A fresh run with the current code gives them directly: a one-point smoke run (`slurm/ula_lisa_fisher.sh 1e6 smoke`,
M_Lz = 3.5e7, r_s = 0.5) matches the shipped 1e6 grid to 1e-6 in every sigma and exactly in the SNR (2405.2).

## Numbers of the text (Paper II, Section sec:ula and the r_s posterior of Section sec:mass_scans)

Printed with a check against the paper by `paper/paper2/numbers_ula_soliton.py` and
`paper/paper2/numbers_ula_detect.py` (see `paper/README.md`). Two of their inputs come from here.

Second noise realization ("a weaker maximum at r_s ~ 0.4, while the upper limit barely shifts"). The run
`ULA_glworia_repro_mlz1000_rs0.5_..._seed5678_0` is the M_Lz = 1000, r_s = 0.5 soliton inference with the noise seed
5678 (`run_inference_ula_pbh.py --seed 5678 --output-dir outputs/runs/ULA_noise_seed_check`, 47.9 h on 112 cores,
finished 2026-11-09). Its final result.json is extracted with the `--ship` mode of
`scripts/4_inference/extract_posteriors.py`:

```bash
python scripts/9_ula/ship_seedcheck.py      # -> results/posteriors/fiona/ULA_..._seed5678_0.npz (750 KB, 6658 samples)
```

Rerunning it gives a byte-identical file. The scratch copy (`claude_scratch_tools/soliton_nfw/inprogress_seedcheck/`)
is a provisional checkpoint extract from 2026-11-08 (dlogz 4.2), not the final run, and is not used.

Soliton dominance ("the envelope alone is always subcritical, with a mean convergence below 0.13 for M200 up to
1e10 Msun, and ... the soliton accounts for 94-99% of the mass within the Einstein radius"):

```bash
srun -p test -c 2 --mem=4G -t 30 python scripts/9_ula/soliton_dominance.py   # -> data/paper/cdm_ula/soliton_dominance.json (27 KB), ~8 min
```

Port of the scratch `profile_scan.py` (Schive+14 core-halo relation, DJ19 concentration, M_vir grid 1e6-1e10 Msun,
m_a = 1e-19-1e-15 eV), run once with the scan's central density (a^-1 comoving factor) and once with the physical
one of the 2026-12-04 fix. Both give a soliton share of 94-99%. The envelope's largest mean convergence is 0.134 in
both, reached at m_a = 1e-15 eV and M_vir = 1e10 (0.128 for m_a <= 3e-16 eV), so the text's "below 0.13" holds
only after rounding. The ULANFW injection itself (m_a = 1.06e-17 eV, M200 = 3.5e8 Msun, soliton share 97.8%) is
recomputed by `numbers_ula_soliton.py` with `infer_with_fiona.uldm_halo.halo_for_soliton`, the function the
inference script uses.
