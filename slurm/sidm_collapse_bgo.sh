#!/bin/bash
# Beyond-geometric-optics extension of the collapsed-SIDM detectability scan (scripts/7_sidm_collapse/bgo_collapse.py),
# one job per (detector, source, xi_core, lens-redshift index). A slice takes 2-15 min on 2 cores.
#
#   sbatch -J bgoc_BBH_30_x0_z2 slurm/sidm_collapse_bgo.sh LIGO BBH_30 0 2
#   sbatch -J bgoc_SMBHB_1e5_x0_z2 slurm/sidm_collapse_bgo.sh LISA SMBHB_1e5 0 2
#
# Output: outputs/sidm_collapse/bgo/bgo_<NAME>_xi<XI>_z<ZIDX>.npz ($COLLAPSE_BGO), merged with the FIONA post by
# scripts/7_sidm_collapse/post_ext.py. The validation columns need the raw FIONA scans in outputs/sidm_collapse/.
#SBATCH -p sapphire
#SBATCH -c 2
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH --mem=16G
#SBATCH -o outputs/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2 LISA_BAND=imr NATIVE_SNR=1
${PYTHON:-python} -u scripts/7_sidm_collapse/bgo_collapse.py "$@"
