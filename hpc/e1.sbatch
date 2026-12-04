#!/bin/bash
# E1 on one A100. Choose the phase with PHASE (default: all), e.g.
#   sbatch hpc/e1.sbatch                    # env check, baseline, map, sweep, analysis
#   PHASE=baseline sbatch hpc/e1.sbatch
#   PHASE=sweep SWEEP_ARGS=--extra sbatch hpc/e1.sbatch
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --job-name=e1-partitioning
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PHASE="${PHASE:-all}"
RUN=hpc/run.sh
E1=experiments/e1_partitioning
E1_ENV=results/e1_partitioning/environment.md  # configs/environment.md is the team record

case "$PHASE" in
  env)      $RUN python hpc/check_env.py --write $E1_ENV ;;
  baseline) $RUN python $E1/run_baseline.py ;;
  map)      $RUN python $E1/partition_map.py ;;
  sweep)    $RUN python $E1/sweep.py ${SWEEP_ARGS:-} ;;
  analyze)  $RUN python $E1/analyze.py ;;
  all)
    $RUN python hpc/check_env.py --write $E1_ENV
    $RUN python $E1/run_baseline.py
    $RUN python $E1/partition_map.py
    $RUN python $E1/sweep.py ${SWEEP_ARGS:-}
    $RUN python $E1/analyze.py
    ;;
  *) echo "Unknown PHASE=$PHASE"; exit 1 ;;
esac
