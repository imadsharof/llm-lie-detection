#!/bin/bash
#SBATCH --job-name=test_small
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/test_small_%j.out

module load Python/3.11.3-GCCcore-12.3.0
cd ~/llm-lie-detection
source .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python scripts/extract.py --dataset got_sp_en_trans
python scripts/train_eval.py --dataset got_sp_en_trans