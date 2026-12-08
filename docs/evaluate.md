# `src/models.py` and `src/evaluate.py` — explained

> *Drafted with the assistance of Claude (Anthropic); to be reviewed and tested by the authors.*

*The shared evaluation code of the CNN vs ViT robustness project. Companion to `docs/data_module.md`.*

---

## 1. Why these modules exist

`notebooks/02_evaluate.ipynb` used to contain the whole pipeline for one model. Adding a model meant copying it.
Now the pipeline lives in two modules and the notebook is a short loop:

- **Same code for every model and dataset:** preprocessing, feature extraction, probe and output format cannot drift apart.
- **Notebook or script:** the same function runs on Colab (`evaluate_all(...)` in 02) and on the ITU HPC
  (`python -m src.evaluate ...` in a SLURM job).
- **Cheap re-runs:** features are cached, so changing the probe (e.g. the C grid) does not recompute them.

```python
from src.evaluate import evaluate, evaluate_all, summarize
df = evaluate('deit_small', 'pets')                       # one model
results = evaluate_all(['resnet50_tv_v1', 'deit_small'], 'cifar10')   # several, images generated once
```

---

## 2. `src/models.py`

`load_model(name, with_head=False)` → `(model, mean, std)`. The model is in `eval()` mode, frozen
(`requires_grad_(False)`) and on `DEVICE`.

| Name | Weights | Pooled features | Published ImageNet top-1 |
|---|---|---|---|
| `resnet50_tv_v1` | torchvision `ResNet50_Weights.IMAGENET1K_V1` (explicit: `DEFAULT` is V2) | 2048 | 76.13% |
| `resnet50_timm_a1` | timm `resnet50.a1_in1k` | 2048 | 80.4% |
| `deit_small` | timm `deit_small_patch16_224.fb_in1k` (not distilled) | 384 | 79.8% |

<!-- Disabled for now (commented out in src/models.py):
| `resnet18_tv_v1` | torchvision `ResNet18_Weights.IMAGENET1K_V1` | 512 | 69.76% |
| `deit_tiny` | timm `deit_tiny_patch16_224.fb_in1k` (not distilled) | 192 | 72.2% |
-->

- **`with_head=False`** (CIFAR, Pets): classifier removed. torchvision: `model.fc = Identity`; timm: `num_classes=0`.
  For the ResNets the output is the global-average-pooled feature map. **For DeiT it is the CLS token after the final
  LayerNorm** (timm's `global_pool='token'`), not an average of the patch tokens.
- **`with_head=True`** (ImageNet): the original 1000-class head is kept.
- **Only mean/std come from the model.** Size, interpolation and crop are the same for every model (Section 3).
  timm's own evaluation settings (e.g. 288 px and bicubic for `resnet50.a1_in1k`) are deliberately not used.
- **ViT input must be 224×224:** DeiT has fixed position embeddings for a 14×14 grid of 16×16 patches.
  The pipeline always feeds 224×224.
- Adding a model = one entry in `MODELS` (+ a branch if it is neither torchvision ResNet nor timm).

---

## 3. `src/evaluate.py`

### 3.1 Datasets — one function each, same interface (`EvalData`)

| Function | Train (probe) | Test | Corruptions |
|---|---|---|---|
| `cifar10()` | 50,000 train, uint8 32×32 | 10,000 test | official CIFAR-10-C files (row *i* = test image *i*) |
| `pets()` | 3,680 trainval, 224 crop | 3,669 test, 224 crop | `corrupt_image()` on the 224 crop, generated on the fly in parallel |
| `imagenet()` | — (no probe) | 10,000-image validation subset (`src/imagenet.py`) | `corrupt_image(dataset='imagenet')` on the 224 crop |

Images are produced only when their features are not cached yet.

### 3.2 Pipeline

1. **`preprocess`**: uint8 → float in [0, 1] → bilinear upsampling to 224 if needed (CIFAR, on the GPU,
   `align_corners=False`) → normalisation with the model's mean/std.
2. **`extract_features`** / **`cached_features`**: `no_grad`, batch 256; saved as `data/features/<model>/<key>.npy`.
   Cache names are those of the original 02 (`cifar10_train`, `cifar10_test_clean`, `cifar10c_<corruption>_s<k>`),
   so existing CIFAR features are reused. Pets: `pets_trainval`, `pets_test_clean`, `pets_<corruption>_s<k>`.
   ImageNet stores top-1 predictions (`..._pred`) instead of features.
3. **`ensure_features`**: each image set is generated once and passed through every model that needs it.
4. **`select_and_fit_probe`**: StandardScaler + LogisticRegression (lbfgs, `max_iter=2000`).
   C from `[0.0001, 0.001, 0.01, 0.1, 1, 10, 100]`, chosen on a stratified **clean** validation split
   (CIFAR: 5,000 of 50,000; Pets: 20% of trainval; `random_state=42`), then refitted on the full clean training set.
   The split depends only on the labels and the seed, so it is the same for every model.
   Convergence and "best C at the edge of the grid" are reported.
5. **`predictions_df`** → `results/predictions/{dataset}_{model}.csv`, columns
   `dataset, model, corruption, severity, image_id, true_label, pred_label` (clean = `'none'`, 0).
   A `.json` next to it stores clean accuracy, probe settings (all validation accuracies, chosen C, iterations) and library versions.
6. **`summarize`**: clean accuracy, accuracy per corruption × severity, relative accuracy (corrupted / clean).

Corrupted images are used only for evaluation, never for training or for choosing C.

### 3.3 As a script (HPC)

```bash
python -m src.evaluate --model resnet50_tv_v1 resnet50_timm_a1 deit_small --dataset cifar10 pets
sbatch scripts/run_evaluate.sh "resnet50_tv_v1 deit_small" "pets"
```

---

## 4. Likely questions

- **Why generate Pets corruptions on the fly?** Deterministic per-image seeds make them identical on every machine;
  storing them would take ~11 GB. Verified: the ITU HPC (numpy 2.3.5) and Colab (numpy 2.4.6) give identical
  predictions for all 77,049 Pets rows of `resnet50_tv_v1`.
- **Why are CPU workers used?** `imagecorruptions` runs on the CPU and is the slowest step; it is parallelised over
  the cores allocated to the job.
- **Can I change the probe without recomputing features?** Yes: delete nothing, re-run; only the probe is refitted.

## 5. Known caveats

- `pets()` uses torchvision's internal `_images` / `_labels` attributes (as `data.py` does).
- Corruption workers use process forking after CUDA is initialised; this works on Linux (Colab, HPC) because the
  workers never use CUDA.
- ImageNet needs `src/imagenet.py`, notebook 01 Section 6 and a Hugging Face token (see README).
