#!/usr/bin/env bash
#SBATCH --job-name=nanolive-4gpu-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=nvidia.com/gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:00:00

set -euo pipefail
REPO="${REPO_DIR:-$(pwd)}"
bash "${REPO}/scripts/jobs/run_4gpu_bench.sh"
