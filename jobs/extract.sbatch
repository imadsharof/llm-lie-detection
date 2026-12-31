#!/bin/bash
#SBATCH --job-name=extract
#SBATCH --partition=batch
#SBATCH --array=0-14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/extract_%A_%a.out

module load Python/3.11.3-GCCcore-12.3.0
cd ~/llm-lie-detection
source .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # nodes are offline
python scripts/extract.py