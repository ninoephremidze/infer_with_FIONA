#!/bin/bash
# Regenerate every figure and table of Paper I and Paper II from committed inputs into outputs/figures/paper/,
# then compare each PNG with a directory of reference figures if one is given.
#   usage: bash paper/make_all.sh [REFERENCE_FIG_DIR]
# PYTHON (default: python) should have the requirements installed. The two mass-scan figures of the papers
# were drawn with matplotlib 3.3.4: set PYTHON_MPL33 to such an interpreter to reproduce them byte for byte
# (any other matplotlib version changes only their tight bounding box by a few pixels).
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python}
PY33=${PYTHON_MPL33:-$PY}
for s in paper/paper1/fisher_waveforms.py paper/paper1/fisher_lisa_ligo.py paper/paper1/cis_lens_all.py \
         paper/paper1/core_calibration_width.py paper/paper1/cis_full.py \
         paper/paper2/lens_posteriors_2x2.py paper/paper2/ula_soliton_ma_density.py \
         paper/paper2/cdm_nfw_fisher.py paper/paper2/ula_detect.py paper/paper2/ula_probes_lisa.py \
         paper/paper2/sidm_collapse_detect_psdfix.py paper/paper2/sidm_probes_population.py \
         paper/paper2/population_sidm_both.py paper/paper2/sidm_collapse_sigma_measure_population.py \
         paper/paper2/pbh_probes_population.py \
         paper/paper2/table_dm_constraints.py paper/paper2/table_sidm_model_comparison.py \
         paper/paper1/numbers_fisher_bands.py \
         paper/paper1/numbers_fisher_step.py \
         paper/paper1/numbers_fisher_timing.py \
         paper/paper1/numbers_glworia_offsets.py \
         paper/paper1/numbers_noise_identity.py \
         paper/paper1/numbers_quadrature.py \
         paper/paper1/numbers_table.py \
         paper/paper1/numbers_time_reference.py \
         paper/paper2/numbers_cdm_halos.py \
         paper/paper2/numbers_nfw_concentration.py \
         paper/paper2/numbers_nfw_kappa_edge.py \
         paper/paper2/numbers_pbh.py \
         paper/paper2/numbers_sidm_cis.py \
         paper/paper2/numbers_sidm_collapse.py \
         paper/paper2/numbers_sidm_population.py \
         paper/paper2/numbers_single_event.py \
         paper/paper2/numbers_ula_detect.py \
         paper/paper2/numbers_ula_population.py \
         paper/paper2/numbers_ula_soliton.py; do
    echo "== $s"; $PY "$s"
done
for s in paper/paper1/mass_scan_cis_wide.py paper/paper2/mass_scan_grid_noCIS.py; do
    echo "== $s"; $PY33 "$s"
done
if [ -n "$1" ]; then
    echo "== comparison with $1"
    for f in "$1"/*.png; do
        n=$(basename "$f"); o=outputs/figures/paper/$n
        if [ -f "$o" ]; then
            if cmp -s "$f" "$o"; then echo "identical  $n"; else echo "DIFFERENT  $n"; fi
        fi
    done
fi
