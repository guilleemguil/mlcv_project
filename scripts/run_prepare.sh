#!/bin/bash
#SBATCH --job-name=prepare
#SBATCH --output=prepare_%j.log
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#
# Runs notebooks/01_data_preparation.ipynb (no GPU needed); output: notebooks/01_data_preparation_run.ipynb

source ~/miniconda3/bin/activate vit311
export PIP_NO_DEPS=1          # the notebook's pip cell must not reinstall opencv-python (needs libGL)
cd ~/mlcv_project
jupyter nbconvert --to notebook --execute notebooks/01_data_preparation.ipynb \
  --output 01_data_preparation_run.ipynb --ExecutePreprocessor.timeout=-1
