#!/bin/bash
# One lens-redshift slice of a population source (scripts/8_populations/bgo_pop.py), e.g. to split the slow light LIGO
# sources (M_tot,z = 15) over 9 jobs.
#
#   sbatch -J bp_LIGO_M15_z0.1_x0_s4 slurm/bgo_pop.sh LIGO 15 0.1 0 4
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH -N 1
#SBATCH -t 03:00:00
#SBATCH --mem=48G
#SBATCH -o outputs/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=16
${PYTHON:-python} -u scripts/8_populations/bgo_pop.py "$@"
