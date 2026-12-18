#!/bin/bash
# LISA 1e6+1e6, m_a = 1e-19 eV: FIONA at b = 7-30 xi_0 for M200 = 1e10-3.2e10 Msun, whose b_max reached the 10 xi_0
# edge of the ula_detect grid. Followed by scripts/9_ula/post_bext.py. Resource lines are FASRC-specific.
#
#   sbatch -J ulaBext_steep_core slurm/ula_detect_bext.sh steep_core
#   sbatch -J ulaBext_cis_x2 slurm/ula_detect_bext.sh cis_x2
#
# Output: outputs/ula_detect/raw/ula_SMBHB_1e6_ma1e-19_<SCHED>_z2_bext.npz (or $ULA_DIR/raw).
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH -N 1
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o outputs/ula_detect/logs/%x_%j.out
SCHED=$1
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-8}
export LISA_BAND=imr NATIVE_SNR=1 M_MIN=9e9 M_MAX=3.3e10 B_LIST=7,10,12,14,16,18,20,25 OUT_TAG=_bext
${PYTHON:-python} -u scripts/9_ula/ula_detect.py LISA SMBHB_1e6 --ma 1e-19 --sched "$SCHED"
