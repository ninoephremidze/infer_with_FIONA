#!/bin/bash
# ULA (soliton + cored NFW) detectability scan, Paper II Fig. ula_detect (scripts/9_ula/). One job per step:
#   fiona  one FIONA scan (ula_detect.py), per (source, m_a, quadrature schedule)
#   bgo    one bGO scan (bgo_ula.py), per (source, m_a), after both FIONA schedules
#   final  combine FIONA and bGO (ula_final.py), per (source, m_a), after bgo
# Paper settings: LIGO M200 grid to 10^10.5, FIONA up to w' = 2400, LISA full IMR band at its native SNR.
# Resource lines are FASRC-specific and sized for the fiona step (LIGO: up to 1.7 h on 32 cores). Override for the
# lighter steps on the command line (bgo: -c 8 --mem=32G -t 4:00:00, final: -c 4 --mem=32G -t 3:00:00).
#
#   sbatch -J ulaR_BBH_30_1e-18_steep_core slurm/ula_detect.sh fiona LIGO BBH_30 1e-18 steep_core   (and cis_x2)
#   sbatch -c 8 --mem=32G -t 4:00:00 -J ulaRb_BBH_30_1e-18 slurm/ula_detect.sh bgo LIGO BBH_30 1e-18
#   sbatch -c 4 --mem=32G -t 3:00:00 -J ulaRf_BBH_30_1e-18 slurm/ula_detect.sh final LIGO BBH_30 1e-18
#
# Output: outputs/ula_detect/{raw,bgo,final}/ (or $ULA_DIR). LIGO m_a = 1e-18, 1e-19 also need the wide-window bGO
# rerun before the final step (scripts/9_ula/merge_bgo_wide.py, scripts/9_ula/README.md).
#SBATCH -p sapphire
#SBATCH -c 32
#SBATCH -N 1
#SBATCH -t 10:00:00
#SBATCH --mem=150G
#SBATCH -o outputs/ula_detect/logs/%x_%j.out
STEP=$1; DET=$2; NAME=$3; MA=$4; SCHED=$5
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-8}
export M_GRID_HI=31622776601.683792 W_MAX=2400 LISA_BAND=imr NATIVE_SNR=1
PY=${PYTHON:-python}
case "$STEP" in
  fiona) $PY -u scripts/9_ula/ula_detect.py "$DET" "$NAME" --ma "$MA" --sched "$SCHED" ;;
  bgo)   $PY -u scripts/9_ula/bgo_ula.py "$DET" "$NAME" "$MA" ;;
  final) $PY -u scripts/9_ula/ula_final.py "$NAME" "$MA" ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
