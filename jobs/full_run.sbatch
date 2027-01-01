#!/bin/bash
#SBATCH --job-name=full_run
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --array=0-5,7-14%4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/full_run_%A_%a.out

DATASETS=(commonsense_qa race arc_easy arc_challenge open_book_qa got_cities got_sp_en_trans got_larger_than imdb amazon_polarity ag_news dbpedia_14 rte copa boolq)
DS=${DATASETS[$SLURM_ARRAY_TASK_ID]}

module load Python/3.11.3-GCCcore-12.3.0
cd ~/llm-lie-detection
source .venv/bin/activate
export HF_HOME=$HOME/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
set -e

echo "=== Dataset: $DS (task $SLURM_ARRAY_TASK_ID) ==="
python scripts/extract.py --dataset "$DS"
python scripts/train_eval.py --dataset "$DS"
echo "=== Done: $DS ==="
