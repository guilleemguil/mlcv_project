# Review: my notebooks vs. the shared conventions

**Scope:** `01b_imagenet_preparation`, `02b_evaluate_imagenet`, `02c_evaluate_pets`, `src/imagenet.py`, `src/pets.py`,
`run_*.sh` (now in `old_stuff/`). Compared with the group's conventions document.
Numbers come from the executed runs on the ITU HPC (2 Dec 2026).

## 1. Differences that affect comparability

| # | Topic | Convention | Mine | Effect | Proposed fix |
|---|---|---|---|---|---|
| 1 | **ViT model** | `deit_small` (`deit_small_patch16_224.fb_in1k`, 384-d) | `deit_tiny` (192-d); no `deit_small` | My ViT is not the group's ViT | Group decision; adding `deit_small` is one `load_model` branch + rerun |
| 2 | **Extra CNN** | ResNet-50s only | also `resnet18_tv_v1` | Extra results, nothing breaks | Group decision: keep or drop |
| 3 | **Pets probe validation split** | 20% of trainval | 10% (`test_size=0.1` in 02c) | Can change the chosen C | `test_size=0.2` |
| 4 | **C grid** | `[0.001, 0.01, 0.1, 1, 10, 100]` | stops at 10 | `resnet50_tv_v1` picked C = 10 (grid edge) | Add 100 |
| 5 | **Pets output file name** | `pets_{model}.csv` | `pets_probe_{model}.csv` (chosen to avoid overwriting) | Different file names | Rename once agreed |
| 6 | **Extra columns** | 7 columns | + `top5_hit` (ImageNet, Pets), + `method` (Pets) | Harmless if 03 reads by column name | Agree on `top5_hit`; drop `method` |
| 7 | **Environment** | Python 3.13 (Colab), `requirements.txt` pins numpy 2.4.6 / torch 2.14.1 | HPC `vit311`: Python 3.11.14, numpy 2.3.5, torch 2.9.1, torchvision 0.24.1, timm 1.0.31, scikit-learn 1.8.0 | **Checked: no effect.** All 77,049 Pets predictions for `resnet50_tv_v1` (clean + 4 corruptions × 5 severities) are identical to William's Colab run | Record both environments in the report |
| 8 | **ImageNet geometry** | not specified | Same as Pets: shorter side 256 (bilinear), center crop 224 | Consistent with "no model-specific geometry" | Write into conventions |
| 9 | **ImageNet corruptions** | not specified | Generated with `corrupt_image(dataset='imagenet')` on the 224 crops, not the official ImageNet-C JPEG files | Absolute numbers not comparable with published ImageNet-C; our model comparisons unaffected | Write into conventions |
| 10 | **ImageNet subset** | not specified | 10 images per class (10,000), seeded, class-balanced | — | Write into conventions |
| 11 | **CIFAR** | included | dropped in my notebooks | Different dataset set | Group decision |

**Matches the conventions (no action):** seed 42 everywhere; per-image corruption seeds (`zlib.crc32`, same `corrupt_image`);
only mean/std from each model's config; classifier removed (`fc = Identity` / `num_classes=0`); `eval()`, `no_grad()`, batch 256;
probe = StandardScaler + LogisticRegression (lbfgs, `max_iter=2000`), convergence checked, `random_state=42`;
corrupted images only for evaluation; clean = `'none'`, severity 0; Pets `image_id` = file name stem; `setuptools<81`.

**ImageNet clean-accuracy check (02b, all within 1.5 points of published):**
resnet50_tv_v1 75.94% (76.13), resnet50_timm_a1 79.70% (80.40), resnet18_tv_v1 69.25% (69.76), deit_tiny 71.62% (72.20).

**Note:** my local `notebooks/02_evaluate.ipynb` is CIFAR-only, although the conventions say 02 covers CIFAR and Pets.
My local repo is behind GitHub — `git pull` before merging.

## 2. `load_model` branches (proposal for `src/models.py`; not written to `src/` yet)

```python
elif name == 'deit_small':
    model = timm.create_model('deit_small_patch16_224.fb_in1k', pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg['mean'], cfg['std']
elif name == 'deit_tiny':
    model = timm.create_model('deit_tiny_patch16_224.fb_in1k', pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = cfg['mean'], cfg['std']
elif name == 'resnet18_tv_v1':
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    mean, std = weights.transforms().mean, weights.transforms().std
```

**What `evaluate.py` must handle for a ViT**
- With `num_classes=0`, timm DeiT returns the **CLS token after the final LayerNorm** (`global_pool='token'`), not an average of patch tokens.
- Feature dimension differs per model (DeiT-Tiny 192, DeiT-Small 384, ResNet-18 512, ResNet-50 2048): read `model.num_features` instead of hard-coding 2048.
- Input must be exactly 224×224: the 16×16 patch grid has fixed position embeddings for 14×14 patches. Our pipeline always feeds 224 (CIFAR is upsampled to 224), so this holds.
- DeiT's mean/std are the ImageNet defaults (same values as the ResNets; confirmed in the 02b output).
- For ImageNet (no probe), create the model **without** `num_classes=0` to keep the 1000-class head (as in 02b).

## 3. `resnet50_timm_a1`: results I already have

| Dataset | File | Clean top-1 | Under the conventions? |
|---|---|---|---|
| ImageNet (original head) | `imagenet_resnet50_timm_a1.csv` | 79.70% | Yes (ImageNet rules not yet written down, see #8–10) |
| Pets (linear probe) | `pets_probe_resnet50_timm_a1.csv` | 92.72% | **No**: 10% split and C grid ≤ 10. Its best C was 0.01 (not at the edge), so the grid change should not matter; the split change might |
| CIFAR | — | — | Not run |

Rerunning the Pets probe under the conventions is cheap: the features are cached on the HPC (`data/features/pets/`),
so only the probe refit is needed (minutes). Proposal: I rerun it and William skips it — only one of us should run it.

## 4. Proposed changes (after the group agrees)

1. 02c: `test_size` 0.1 → 0.2; C grid + 100; output `pets_{model}.csv`.
2. Add `deit_small` to 02b and 02c (and/or keep `deit_tiny`).
3. Move `load_model` (now duplicated in 02, 02b, 02c) into `src/models.py`; preprocessing, feature extraction and probe into `src/evaluate.py`.
4. Write the ImageNet rules (#8–10) and `top5_hit` into the conventions.
5. Local `run_imagenet.sh` / `run_evaluate.sh`: add `export PIP_NO_DEPS=1` (only the HPC copies have it).
6. 02b: `tqdm.auto` → `tqdm` (widget progress bars do not render after batch runs).
7. 02_evaluate: the push cell hard-codes William's git identity and the Colab token; it fails on the HPC.

## 5. Open questions for the group

- **Which ViT?** DeiT-Small matches ResNet-50 in size (22M vs 25M parameters); DeiT-Tiny matches ResNet-18 (5.7M vs 11.7M). One pair, or both?
- Keep ResNet-18?
- Drop CIFAR (32×32 upsampling) and use Pets + ImageNet?
- Make `top5_hit` part of the shared format?
- Canonical environment: Colab (Python 3.13) or HPC (3.11)? Results were identical for the one model checked.
- Who reruns `resnet50_timm_a1` on Pets?

---

## 6. Refactor (2 Dec): what changed relative to my earlier notebooks

The shared structure (`src/models.py`, `src/evaluate.py`, short `notebooks/02_evaluate.ipynb`, `docs/evaluate.md`,
`README.md`, `requirements.txt`, `scripts/run_evaluate.sh`) follows the conventions. My earlier 01b/02b/02c are in `old_stuff/`.

| Earlier (02b / 02c) | Now (conventions) |
|---|---|
| ViT = `deit_tiny` only | `deit_small` added; `deit_tiny` and `resnet18_tv_v1` stay available (not in the default list) |
| Pets validation split 10% | 20% |
| C grid up to 10 | up to 100 |
| `pets_probe_{model}.csv`, `imagenet_{model}.csv` with `top5_hit` / `method` | `{dataset}_{model}.csv`, exactly the 7 shared columns; probe settings + versions in `{dataset}_{model}.json` |
| Pets feature cache `data/features/pets/<model>/` | `data/features/<model>/pets_*.npy` (old cache not reused: Pets features are recomputed once) |
| ImageNet in its own notebook | `evaluate(..., 'imagenet')` with `with_head=True`; top-5 no longer recorded |

**Tested (sandbox, fake data and dummy models):** notebook and script entry point; output format; probe split
identical to the original 02 code; Pets images identical to `data.pets_clean_224` + `corrupt_image`; CIFAR
preprocessing identical to the original 02; resume after a deleted cache file; ImageNet hook. **Not yet tested:**
real weights (in particular `deit_small`, new) and a real run.

**Sanity check still to do (HPC):** re-run `resnet50_tv_v1` on Pets with the new code and compare with William's
`pets_resnet50_tv_v1.csv`. Expected: identical unless the new C grid changes the chosen C (my earlier run chose
C = 10, the old grid edge, so C = 100 may now win). Note that the run **overwrites** `pets_resnet50_tv_v1.csv`
(keep a copy for the comparison).
