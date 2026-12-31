#!/bin/bash
#SBATCH --job-name=train_eval
#SBATCH --partition=batch
#SBATCH --array=0-14
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_eval_%A_%a.out

module load Python/3.11.3-GCCcore-12.3.0
cd ~/llm-lie-detection
source .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python scripts/train_eval.py
