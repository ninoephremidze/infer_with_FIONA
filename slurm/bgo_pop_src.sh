#!/bin/bash
# Collapsed-SIDM Delta chi^2 / rho^2 grids for one population source (scripts/8_populations/bgo_pop.py), all 9
# lens-redshift slices in turn. A LISA source takes 2-3 h on 4 cores. The paper's grid:
#   LIGO M_tot,z in {15, 30, 60, 120, 240} x z_S in {0.1, 0.25, 0.5, 0.8, 1.2}
#   LISA M_tot,z in {1e4, 1e5, 1e6, 1e7, 1e8} x z_S in {1, 3, 6, 10, 15, 20}, xi_core in {0, 1}
#
#   sbatch -J bps_LIGO_M60_z0.5_x0 slurm/bgo_pop_src.sh LIGO 60 0.5 0
#
# Output: outputs/populations/bgo_pop/<DET>_M<M>_z<z_S>_xi<XI>_z<ZIDX>.npz ($POP_OUT). Set RESUME=1 to keep the masses
# of a timed-out slice.
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH -N 1
#SBATCH -t 06:00:00
#SBATCH --mem=16G
#SBATCH -o outputs/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=4
DET=$1; M=$2; Z=$3; X=$4
for I in 0 1 2 3 4 5 6 7 8; do
  ${PYTHON:-python} -u scripts/8_populations/bgo_pop.py "$DET" "$M" "$Z" "$X" "$I"
done
