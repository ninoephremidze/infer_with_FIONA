#!/bin/bash
# FIONA detectability scan of core-collapsed SIDM halos (scripts/7_sidm_collapse/fiona_collapse.py), one job per
# (source, xi_core, quadrature schedule, lens-redshift index). Resource lines are FASRC-specific; a LIGO z-slice
# (16 masses) takes about 3 h on 36 cores.
#
#   sbatch -J col_BBH_30_x0_steep_core_z3 slurm/sidm_collapse_scan.sh LIGO BBH_30 0 steep_core 3
#   M200_GRID=1e3,1e11,33 sbatch -J col_SMBHB_1e5_x0_cis_x2_z2 slurm/sidm_collapse_scan.sh LISA SMBHB_1e5 0 cis_x2 2
#
# Output: outputs/sidm_collapse/fiona_collapse_<NAME>_xi<XI>_<SCHED>_z<ZIDX>.npz (merged by post_collapse.py).
#SBATCH -p sapphire
#SBATCH -c 36
#SBATCH -N 1
#SBATCH -t 12:00:00
#SBATCH --mem=150G
#SBATCH -o outputs/sidm_collapse/logs/run_%x_%j.out
DET=$1; NAME=$2; XI=$3; SCHED=$4; ZIDX=$5
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" LISA_BAND=imr NATIVE_SNR=1
${PYTHON:-python} -u scripts/7_sidm_collapse/fiona_collapse.py "$DET" "$NAME" --xi "$XI" --sched "$SCHED" \
    --zidx "$ZIDX" --out "outputs/sidm_collapse/fiona_collapse_${NAME}_xi${XI}_${SCHED}_z${ZIDX}.npz"
