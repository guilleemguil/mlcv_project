# mlcv_project — Robustness of CNNs and Vision Transformers to image corruptions

How do common image corruptions (Gaussian noise, defocus blur, brightness, contrast; 5 severities each) affect
pre-trained CNNs (ResNet) and Vision Transformers (DeiT)? Every model is evaluated on every dataset by the same code.

## Repository structure

| Path | Content |
|---|---|
| `src/data.py` | Data: download from official sources, CIFAR-10-C, Pets 224 geometry, seeded corruptions (`docs/data_module.md`) |
| `src/models.py` | `load_model(name)`: frozen pre-trained models, mean/std from each model (`docs/evaluate.md`) |
| `src/evaluate.py` | Shared pipeline: features, linear probe, predictions; notebook or script (`docs/evaluate.md`) |
| `src/imagenet.py` | ImageNet validation subset (HPC) |
| `notebooks/01_data_preparation.ipynb` | Download and checks: CIFAR-10, CIFAR-10-C, Pets; ImageNet subset (Sections 6–8) |
| `notebooks/02_evaluate.ipynb` | All models × all datasets with the shared pipeline |
| `notebooks/03_analysis.ipynb` | Analysis of all prediction files (to be written) |
| `results/predictions/` | `{dataset}_{model}.csv` (+ `.json`: probe settings, versions) |
| `scripts/run_prepare.sh`, `scripts/run_evaluate.sh` | SLURM jobs for the ITU HPC |

`data/` (datasets, feature cache) is ignored by git and re-created by the code.

## Run order

1. `01_data_preparation` — downloads and checks CIFAR-10, CIFAR-10-C, Oxford-IIIT Pet and the ImageNet subset
   (ImageNet needs a Hugging Face token; set `PREPARE_IMAGENET = False` to skip it).
2. `02_evaluate` (Colab) or `python -m src.evaluate` (HPC) — writes `results/predictions/`.
3. `03_analysis` — accuracy, relative accuracy, confidence intervals, plots.

## Running on Colab

1. Add three *Secrets* (key icon in the left sidebar): `GITHUB_TOKEN` (read/write access to this repo),
   `GIT_NAME` and `GIT_EMAIL` (your git identity for the commit).
2. Runtime → Change runtime type → **T4 GPU**.
3. Open the notebook with the *Open in Colab* badge and run all cells. Set `PUSH = True` in the last cell to commit the results.

## Running on the ITU HPC

One-time setup (login node, conda environment `vit311`):

```bash
cd ~/mlcv_project
source ~/miniconda3/bin/activate vit311
python -m pip install -r requirements.txt
# compute nodes have no libGL: use the headless OpenCV build (same version as installed)
python -m pip uninstall -y opencv-python && python -m pip install --no-deps opencv-python-headless==<version>
hf auth login            # only for ImageNet; accept the terms of ILSVRC/imagenet-1k first
```

Run (each job skips what is already done if resubmitted, e.g. after a time-out):

```bash
sbatch scripts/run_prepare.sh          # notebook 01 -> notebooks/01_data_preparation_run.ipynb
sbatch scripts/run_evaluate.sh "resnet50_tv_v1 resnet50_timm_a1 deit_small" "cifar10 pets"
sbatch scripts/run_evaluate.sh "resnet50_tv_v1 resnet50_timm_a1 deit_small" imagenet
```

Check Python packages with `srun` on a compute node, not on the login node (imports there can hang on the shared file system).

## Use of generative AI

Parts of this project were drafted with Claude (Anthropic), as declared in the files concerned:
`src/data.py` and `docs/data_module.md` (William), and `src/models.py`, `src/evaluate.py`, `src/imagenet.py`,
the ImageNet sections (6–8) of `notebooks/01_data_preparation.ipynb`, the refactored `notebooks/02_evaluate.ipynb`, `docs/evaluate.md`,
`scripts/run_evaluate.sh` and this README (Giorgi). The AI was used to draft code and documentation and to debug
the HPC setup. All code was reviewed, run and checked by the authors; all reported results come from our own runs.
Experimental design decisions were made by the group. *(Each author completes this section for their own parts.)*
