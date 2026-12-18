#!/bin/bash
# LISA Fisher grids for the ULA soliton lens (scripts/9_ula/fisher_soliton_lisa.py), one job per binary, for
# Paper II Fig. ula_probes_lisa. 35-55 min on 112 cores. Resource lines are FASRC-specific.
#
#   for MB in 1e4 1e5 1e6 1e7; do sbatch -J ula_fisher_$MB slurm/ula_lisa_fisher.sh $MB; sleep 1; done
#   sbatch -p test -t 00:10:00 slurm/ula_lisa_fisher.sh 1e6 smoke         (one grid point)
#
# Output: outputs/ula_lisa_fisher/fisher_soliton_LISA_mbbh<MB>.npz (or $ULA_FISHER_DIR).
#SBATCH -p sapphire
#SBATCH -c 112
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH --mem=200G
#SBATCH -o outputs/ula_lisa_fisher/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
${PYTHON:-python} -u scripts/9_ula/fisher_soliton_lisa.py "$@" 2>&1 | grep -v "Loaded tables"
