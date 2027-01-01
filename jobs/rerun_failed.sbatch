#!/bin/bash
# Rerun extraction + training/evaluation for the datasets that ran out of GPU memory
# (1=race, 8=imdb, 9=amazon_polarity, 14=boolq), with the smaller batches of the config.
#SBATCH --job-name=rerun_failed
#SBATCH --partition=batch
#SBATCH --array=1,8,9,14
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/rerun_failed_%A_%a.out

module load Python/3.11.3-GCCcore-12.3.0
cd ~/llm-lie-detection
source .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation
python scripts/extract.py && python scripts/train_eval.py
