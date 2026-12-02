#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --output=evaluate_%j.log
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#
# Usage (from ~/mlcv_project):
#   sbatch scripts/run_evaluate.sh "resnet50_tv_v1 deit_small" "cifar10 pets"
#   sbatch scripts/run_evaluate.sh "resnet50_tv_v1 resnet50_timm_a1 deit_small" imagenet
# Resubmitting after a time-out continues from the cached features.

MODELS=${1:-"resnet50_tv_v1 resnet50_timm_a1 deit_small"}
DATASETS=${2:-"pets"}

source ~/miniconda3/bin/activate vit311
cd ~/mlcv_project
python -m src.evaluate --model $MODELS --dataset $DATASETS
