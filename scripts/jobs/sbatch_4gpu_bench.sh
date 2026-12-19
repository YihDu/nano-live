#!/usr/bin/env bash
#SBATCH --job-name=nanolive-4gpu-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=nvidia.com/gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=/data/dyh/freewm/logs/nanolive_4gpu_%j.out
#SBATCH --error=/data/dyh/freewm/logs/nanolive_4gpu_%j.err

bash /home/jovyan/projects/nano-live/scripts/jobs/run_4gpu_bench.sh
