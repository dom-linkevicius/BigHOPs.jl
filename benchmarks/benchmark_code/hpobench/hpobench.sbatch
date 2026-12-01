#!/bin/bash
#SBATCH --job-name=bighops_hpobench
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --output=results/hpobench/logs/%x_%A_%a.log

julia --project=. run_task.jl hpobench "$SLURM_ARRAY_TASK_ID"
