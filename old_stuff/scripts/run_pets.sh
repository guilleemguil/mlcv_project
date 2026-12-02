#!/bin/bash
#SBATCH --job-name=02c_pets
#SBATCH --output=nb_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1

source ~/miniconda3/bin/activate vit311
export PIP_NO_DEPS=1
cd ~/mlcv_project
jupyter nbconvert --to notebook --execute notebooks/02c_evaluate_pets.ipynb \
  --output 02c_evaluate_pets_run.ipynb --ExecutePreprocessor.timeout=-1
