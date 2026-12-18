#!/bin/bash
# Einstein-radius table of the collapsed SIDM halo (scripts/8_populations/halo_map.py), written to
# data/paper/populations/halo_map.npz ($HALO_MAP).
#
#   sbatch slurm/halo_map.sh
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --mem=32G
#SBATCH -o outputs/logs/halo_map_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
${PYTHON:-python} -u scripts/8_populations/halo_map.py
