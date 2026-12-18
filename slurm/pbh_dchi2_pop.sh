#!/bin/bash
# Point-mass (PBH) Delta chi^2 / rho^2 grid for one population source (scripts/10_pbh_population/pbh_dchi2_pop.py).
# The paper's grid:
#   LIGO M_tot,z in {15, 30, 60, 120, 240} at z_S = 0.105, then the same with MASS_EXT=1 (M_Lz 1.3e5-1e11), merged by
#        scripts/10_pbh_population/merge_ligo_ext.py
#   LISA M_tot,z in {1e4, 1e5, 1e6, 1e7, 1e8} x z_S in {1, 3, 6, 10, 15, 20}
#
#   sbatch -J pbh_LISA_M1e6_z3 slurm/pbh_dchi2_pop.sh LISA 1e6 3
#   MASS_EXT=1 sbatch -J pbh_LIGO_M60_ext slurm/pbh_dchi2_pop.sh LIGO 60 0.105
#
# Output: outputs/pbh_population/pop/pbh_dchi2_<DET>_M<M>_z<z_S>[_ext].npz ($PBH_POP_DIR).
#SBATCH -p sapphire
#SBATCH -c 32
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --mem=100G
#SBATCH -o outputs/logs/%x_%j.out
cd "${INFER_WITH_FIONA_ROOT:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
${PYTHON:-python} -u scripts/10_pbh_population/pbh_dchi2_pop.py "$@"
