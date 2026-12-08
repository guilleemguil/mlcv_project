"""Common evaluation pipeline for the CNN vs ViT robustness study.

Moved out of notebooks/02_evaluate.ipynb, so that every model is evaluated on every dataset by the same code,
from a notebook (Colab) or as a script (HPC / SLURM):

    python -m src.evaluate --model resnet50_tv_v1 deit_small --dataset cifar10 pets

Per dataset:
  uint8 images (H, W, 3) -> preprocess (224x224, model mean/std) -> frozen model -> features (cached)
  -> linear probe fitted on CLEAN training features only (C chosen on a clean validation split)
  -> predictions on the clean and every corrupted test set -> results/predictions/{dataset}_{model}.csv
ImageNet: no probe; the original 1000-class head predicts directly (with_head=True).

Drafted with the assistance of Claude (Anthropic); to be reviewed and tested by the authors.
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm                       # plain tqdm: text progress bars also render in batch runs

from src.data import (ROOT, DATA, SEED, CORRUPTIONS, SEVERITIES, PETS_GEOMETRY, corrupt_image,
                      get_cifar10, get_cifar10c, load_cifar10c, load_cifar10c_labels, get_pets)
from src.models import DEVICE, MODELS, load_model

# --- Configuration (identical for every model) --------------------------------------
PRED_DIR = ROOT / 'results' / 'predictions'
FEAT_DIR = DATA / 'features'                # data/features/<model>/<key>.npy (ignored by git)
BATCH_SIZE = 256
INPUT_SIZE = 224
C_GRID = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
MAX_ITER = 2000
COLUMNS = ['dataset', 'model', 'corruption', 'severity', 'image_id', 'true_label', 'pred_label']
CONDITIONS = [('none', 0)] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]


# =========================================================================
# Datasets: one function each, same interface
# =========================================================================
@dataclass
class EvalData:
    """Everything the pipeline needs from a dataset. Images are produced lazily (only when not cached)."""
    name: str
    train_images: Optional[Callable[[], np.ndarray]]   # clean training images; None = no probe (ImageNet)
    train_labels: Optional[np.ndarray]
    test_labels: np.ndarray
    test_ids: list
    test_images: Callable[[str, int], np.ndarray]      # (corruption, severity) -> uint8 images; ('none', 0) = clean
    val_size: object                                   # clean validation split used to choose C
    train_key: Optional[str]                           # cache names (kept identical to the original 02)
    clean_key: str
    corrupt_prefix: str

    @property
    def uses_probe(self):
        return self.train_images is not None

    def test_key(self, corruption, severity):
        return self.clean_key if corruption == 'none' else f'{self.corrupt_prefix}_{corruption}_s{severity}'


def _n_workers():
    """CPU cores allocated to this process (os.cpu_count() would report the whole HPC node)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()


def _parallel_images(worker, args, desc):
    """Run an image-producing worker over args on all allocated cores; returns one uint8 array."""
    out = None
    with ProcessPoolExecutor(_n_workers()) as ex:
        results = ex.map(worker, args, chunksize=32)
        for k, img in enumerate(tqdm(results, total=len(args), desc=desc, leave=False)):
            if out is None:
                out = np.empty((len(args),) + img.shape, dtype=np.uint8)   # filled in place: no extra copy
            out[k] = img
    return out


def cifar10():
    """CIFAR-10 (train: probe) + CIFAR-10-C (official files; row i = test image i). Images stay uint8 32x32;
    upsampling to 224 happens in preprocess()."""
    train, test = get_cifar10('train'), get_cifar10('test')
    get_cifar10c()
    y_test = np.array(test.targets)
    assert np.array_equal(load_cifar10c_labels(), y_test), "CIFAR-10-C labels differ from CIFAR-10 test labels"

    def test_images(corruption, severity):
        return test.data if corruption == 'none' else np.asarray(load_cifar10c(corruption, severity))

    return EvalData('cifar10', lambda: train.data, np.array(train.targets), y_test,
                    [f'cifar10_test_{i:05d}' for i in range(len(y_test))], test_images,
                    val_size=5_000, train_key='cifar10_train', clean_key='cifar10_test_clean',
                    corrupt_prefix='cifar10c')


def _pets_image(args):
    """(path, image_id, corruption, severity) -> uint8 (224, 224, 3).
    Same steps as data.pets_clean_224 (RGB, PETS_GEOMETRY) followed by data.corrupt_image (per-image seed)."""
    path, image_id, corruption, severity = args
    with Image.open(path) as img:
        clean = np.array(PETS_GEOMETRY(img.convert('RGB')))
    return clean if corruption == 'none' else corrupt_image(clean, 'pets', image_id, corruption, severity)


def pets():
    """Oxford-IIIT Pet: trainval (probe), test (evaluation). Clean 224 crop = baseline and corruption input;
    corruptions generated on the fly (deterministic), in parallel on the CPU."""
    trainval, test = get_pets('trainval'), get_pets('test')
    tr = [(str(p), Path(p).stem) for p in trainval._images]
    te = [(str(p), Path(p).stem) for p in test._images]

    def images(items, corruption, severity, split):
        return _parallel_images(_pets_image, [(p, i, corruption, severity) for p, i in items],
                                desc=f'pets {split} {corruption} s{severity}')

    return EvalData('pets', lambda: images(tr, 'none', 0, 'trainval'), np.array(trainval._labels),
                    np.array(test._labels), [i for _, i in te],
                    lambda c, s: images(te, c, s, 'test'),
                    val_size=0.2, train_key='pets_trainval', clean_key='pets_test_clean', corrupt_prefix='pets')


def imagenet():
    """ImageNet validation subset (src/imagenet.py, prepared in notebook 01, Section 6). No probe: the original head is used.
    Corruptions generated on the 224 crops with corrupt_image(dataset='imagenet')."""
    from src.imagenet import get_imagenet_val_subset, imagenet_corrupted_224
    subset = get_imagenet_val_subset(token=os.environ.get('HF_TOKEN'))   # no download if already on disk
    ids = subset['image_id'].tolist()

    def test_images(corruption, severity):
        return _parallel_images(imagenet_corrupted_224, [(i, corruption, severity) for i in ids],
                                desc=f'imagenet {corruption} s{severity}')

    return EvalData('imagenet', None, None, subset['label'].to_numpy(), ids, test_images,
                    val_size=None, train_key=None, clean_key='imagenet_val_clean', corrupt_prefix='imagenet')


DATASETS = {'cifar10': cifar10, 'pets': pets, 'imagenet': imagenet}


# =========================================================================
# Images -> features
# =========================================================================
def preprocess(batch_uint8, mean, std):
    """uint8 (B, H, W, 3) -> normalised float tensor (B, 3, 224, 224) on DEVICE.
    Images that are not 224x224 (CIFAR, 32x32) are upsampled with bilinear interpolation on the GPU."""
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).to(DEVICE)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if x.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
        x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)
    mean_t = torch.as_tensor(mean, device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.as_tensor(std, device=DEVICE).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


@torch.no_grad()
def extract_features(model, mean, std, images, batch_size=BATCH_SIZE, reduce=None):
    """Run a frozen model over uint8 images. Returns (N, D) float32 outputs, or reduce(outputs) per batch."""
    out = []
    for i in range(0, len(images), batch_size):
        y = model(preprocess(images[i:i + batch_size], mean, std)).float()
        out.append((reduce(y) if reduce else y).cpu())
    return torch.cat(out).numpy()


def feature_path(model_name, key):
    return FEAT_DIR / model_name / f'{key}.npy'


def cached_features(model_name, key, compute):
    """Load data/features/<model>/<key>.npy, or compute() and save it."""
    path = feature_path(model_name, key)
    if path.exists():
        return np.load(path)
    feats = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def ensure_features(model_names, data):
    """Make sure every model has cached outputs for every condition of `data`.
    Each image set is generated once (corruptions are the slow part) and passed through every model that needs it.
    With a probe: pooled features. ImageNet: top-1 predictions of the original head (key suffix '_pred')."""
    suffix = '' if data.uses_probe else '_pred'
    jobs = [(data.train_key, data.train_images)] if data.uses_probe else []
    jobs += [(data.test_key(c, s), (lambda c=c, s=s: data.test_images(c, s))) for c, s in CONDITIONS]
    loaded = {}
    for key, make_images in jobs:
        todo = [m for m in model_names if not feature_path(m, key + suffix).exists()]
        if not todo:
            continue
        t0 = time.time()
        images = make_images()
        t_gen = time.time() - t0
        for m in todo:
            if m not in loaded:
                loaded[m] = load_model(m, with_head=not data.uses_probe)
            model, mean, std = loaded[m]
            reduce = None if data.uses_probe else (lambda y: y.argmax(1))
            cached_features(m, key + suffix, lambda: extract_features(model, mean, std, images, reduce=reduce))
        print(f"{key:28s} | images {t_gen:6.0f} s | models: {', '.join(todo)}", flush=True)
        del images


# =========================================================================
# Linear probe
# =========================================================================
def fit_probe(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=MAX_ITER)).fit(X, y)


def select_and_fit_probe(X, y, val_size, c_grid=C_GRID, seed=SEED):
    """Choose C on a stratified CLEAN validation split, then refit on the full clean training set.
    Returns (probe, info). Same split for every model (it depends only on the labels and the seed)."""
    from sklearn.model_selection import train_test_split
    idx_tr, idx_val = train_test_split(np.arange(len(y)), test_size=val_size, stratify=y, random_state=seed)
    val_acc = {C: fit_probe(X[idx_tr], y[idx_tr], C).score(X[idx_val], y[idx_val]) for C in c_grid}
    best_C = max(val_acc, key=val_acc.get)               # first best C on ties, as in the original 02
    probe = fit_probe(X, y, best_C)
    n_iter = int(probe[-1].n_iter_[0])
    info = {'val_size': val_size, 'val_acc': {str(C): a for C, a in val_acc.items()}, 'best_C': best_C,
            'best_C_at_grid_edge': best_C in (min(c_grid), max(c_grid)),
            'iterations': n_iter, 'max_iter': MAX_ITER, 'converged': n_iter < MAX_ITER}
    return probe, info


# =========================================================================
# Predictions and summary
# =========================================================================
def predictions_df(dataset, model_name, corruption, severity, image_ids, y_true, y_pred):
    """Shared long format: one row per image and condition (clean = 'none', 0)."""
    return pd.DataFrame({'dataset': dataset, 'model': model_name, 'corruption': corruption, 'severity': severity,
                         'image_id': image_ids, 'true_label': y_true, 'pred_label': y_pred}, columns=COLUMNS)


def summarize(df):
    """Clean accuracy, accuracy per corruption x severity, and relative accuracy (corrupted / clean)."""
    correct = df['true_label'] == df['pred_label']
    clean_acc = correct[df.corruption == 'none'].mean()
    acc = correct[df.corruption != 'none'].groupby([df.corruption, df.severity]).mean().unstack('severity')
    return {'clean_acc': clean_acc, 'acc': acc, 'rel_acc': acc / clean_acc}


def library_versions():
    v = {'python': sys.version.split()[0]}
    for pkg in ['numpy', 'torch', 'torchvision', 'timm', 'scikit-learn', 'imagecorruptions', 'pandas']:
        try:
            v[pkg] = version(pkg)
        except PackageNotFoundError:
            v[pkg] = None
    return v


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_and_save(model_name, data):
    if data.uses_probe:
        probe, info = select_and_fit_probe(np.load(feature_path(model_name, data.train_key)),
                                           data.train_labels, data.val_size)
        predict = lambda key: probe.predict(np.load(feature_path(model_name, key)))
    else:
        info = None
        predict = lambda key: np.load(feature_path(model_name, key + '_pred'))

    df = pd.concat([predictions_df(data.name, model_name, c, s, data.test_ids, data.test_labels,
                                   predict(data.test_key(c, s))) for c, s in CONDITIONS], ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRED_DIR / f'{data.name}_{model_name}.csv', index=False)

    clean_acc = summarize(df)['clean_acc']
    meta = {'dataset': data.name, 'model': model_name, 'clean_acc': clean_acc, 'probe': info,
            'c_grid': C_GRID if data.uses_probe else None, 'seed': SEED, 'versions': library_versions()}
    (PRED_DIR / f'{data.name}_{model_name}.json').write_text(json.dumps(meta, indent=2))

    msg = f"{data.name:8s} {model_name:18s} clean acc {clean_acc:.4f}"
    if info:
        msg += (f" | best C {info['best_C']}{' (grid edge!)' if info['best_C_at_grid_edge'] else ''}"
                f" | iterations {info['iterations']}/{MAX_ITER} | converged {info['converged']}")
    else:
        msg += f" | published ImageNet top-1 {MODELS[model_name]['imagenet_top1']}%"
    print(msg, flush=True)
    return df


def evaluate_all(model_names, dataset):
    """Evaluate several models on one dataset (image sets generated once). Returns {model: predictions DataFrame}."""
    set_seeds()
    data = DATASETS[dataset]()
    ensure_features(model_names, data)
    return {m: _predict_and_save(m, data) for m in model_names}


def evaluate(model_name, dataset):
    """Evaluate one model on one dataset; writes results/predictions/{dataset}_{model}.csv (+ .json)."""
    return evaluate_all([model_name], dataset)[model_name]


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate frozen pre-trained models on clean and corrupted data.")
    p.add_argument('--model', nargs='+', required=True, choices=list(MODELS))
    p.add_argument('--dataset', nargs='+', required=True, choices=list(DATASETS))
    args = p.parse_args(argv)
    print("versions:", library_versions(), "| device:", DEVICE, flush=True)
    for dataset in args.dataset:
        evaluate_all(args.model, dataset)


if __name__ == '__main__':
    main()
