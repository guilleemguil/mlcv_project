#!/bin/bash
#SBATCH --job-name=nb
#SBATCH --output=nb_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

source ~/miniconda3/bin/activate vit311
cd ~/mlcv_project
jupyter nbconvert --to notebook --execute notebooks/01b_imagenet_preparation.ipynb \
  --output 01b_imagenet_preparation_run.ipynb --ExecutePreprocessor.timeout=-1