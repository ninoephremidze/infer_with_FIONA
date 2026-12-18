#!/bin/bash
# Population post-processing, after the bgo_pop.py and pbh_dchi2_pop.py grids (slurm/bgo_pop_src.sh,
# slurm/pbh_dchi2_pop.sh) and the LISA catalogs: SIDM rates and limits (pop_rate.py), the slim copies for the figures
# (slim_pop_rate.py), the sigma/m measurement forecast (forecast_measure_pop.py) and the PBH bounds (pbh_pop_bound.py,
# pbh_pop_exact.py). pbh_pop_exact.py prints a comparison with the Carr et al. 2026 tables
# (bash data/external_bounds/fetch_pbhconstraints.sh first).
#
#   sbatch slurm/populations_post.sh
#   PBH_POP_DIR=data/paper/populations/pbh_dchi2_pop POP_DIR=... sbatch slurm/populations_post.sh   (other grid folders)
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH --mem=16G
#SBATCH -o outputs/logs/populations_post_%j.out
set -e
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4
PY=${PYTHON:-python}
for D in LIGO LISA; do for X in 0 1; do $PY -u scripts/8_populations/pop_rate.py $D $X --pop; done; done
$PY -u scripts/8_populations/slim_pop_rate.py
$PY -u scripts/8_populations/forecast_measure_pop.py
$PY -u scripts/10_pbh_population/pbh_pop_bound.py
$PY -u scripts/10_pbh_population/pbh_pop_exact.py
