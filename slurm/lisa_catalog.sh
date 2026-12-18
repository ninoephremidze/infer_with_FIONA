#!/bin/bash
# Detected LISA events from one Klein+16 catalog (scripts/8_populations/lisa_catalog.py), about 1 min on 16 cores.
# Needs the catalogs from scripts/8_populations/fetch_klein16.py.
#
#   for M in popIII Q3_d Q3_nod; do sbatch -J lisacat_$M slurm/lisa_catalog.sh $M; done
#
# Output: data/paper/populations/lisa_catalog_<model>.npz ($LISA_CATALOG_OUT).
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --mem=32G
#SBATCH -o outputs/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" NPROC=${SLURM_CPUS_PER_TASK:-16}
${PYTHON:-python} -u scripts/8_populations/lisa_catalog.py "$@"
