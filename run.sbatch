#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -o logs/%x_%j.out
# One run of grpo.py, or of diagnose.py with SCRIPT=diagnose. Submit from the repository root with
# SBATCH_ACCOUNT and SBATCH_PARTITION set. WORK holds venv/, models/, data/ and the run outputs.
[ -n "$MODULES" ] && module load $MODULES
source "${WORK:?set WORK}/venv/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
python clip_pilot/${SCRIPT:-grpo}.py --model "$WORK/models/qwen05" --data "$WORK/data" \
  --out "$WORK/${OUT:?set OUT}" $ARGS
