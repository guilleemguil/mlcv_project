"""Visual examples for the report: the exact images the models saw, with their predictions.

Corrupted images were never stored (except CIFAR-10-C). They are regenerated here with
the same code and per-image seeds as in src/evaluate.py, so each picture is pixel for
pixel the image that was evaluated.

- Selecting images (find_flips, find_disagreements, pick_clean_correct) needs only
  pandas and the prediction CSVs: it runs on a laptop.
- Styles (labels, colours, markers) come from src.analysis, so these figures match part A.
- Drawing images (load_image, corruption_grid, prediction_panel) needs the datasets in
  data/: run it where notebook 01 was run (the HPC).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import MODELS, CORRUPTIONS, MODEL_STYLE, CORRUPTION_NAMES, FIG_DIR

DATASET_NAMES = {'imagenet': 'ImageNet', 'pets': 'Oxford-IIIT Pet', 'cifar10': 'CIFAR-10'}
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']


# =========================================================================
# Class names
# =========================================================================
def _imagenet_class_names():
    """The 1000 names in the models' output order (torchvision metadata; no download).
    Without torchvision installed, falls back to 'class_<index>'."""
    try:
        from torchvision.models import ResNet50_Weights
        return list(ResNet50_Weights.IMAGENET1K_V1.meta['categories'])
    except ImportError:
        return [f'class_{i}' for i in range(1000)]


def class_names(preds, dataset):
    """Class names indexed by label. Pets ids are '<Breed>_<number>', so each breed name
    is read off the ids of the images that carry that label."""
    if dataset == 'cifar10':
        return CIFAR10_CLASSES
    if dataset == 'imagenet':
        return _imagenet_class_names()
    if dataset == 'pets':
        d = preds[preds['dataset'] == 'pets'].drop_duplicates('true_label')
        names = dict(zip(d['true_label'], d['image_id'].str.rsplit('_', n=1).str[0]))
        return [names.get(i, f'class_{i}') for i in range(37)]
    raise ValueError(f'unknown dataset: {dataset}')


def add_class_names(preds):
    """Adds `true_name` and `pred_name` to the table from src.analysis.load_predictions."""
    preds = preds.copy()
    preds['true_name'] = ''
    preds['pred_name'] = ''
    for ds in preds['dataset'].unique():
        mask = preds['dataset'] == ds
        names = np.array(class_names(preds, ds))
        preds.loc[mask, 'true_name'] = names[preds.loc[mask, 'true_label'].to_numpy()]
        preds.loc[mask, 'pred_name'] = names[preds.loc[mask, 'pred_label'].to_numpy()]
    return preds


# =========================================================================
# Selecting images (prediction CSVs only)
# =========================================================================
def image_table(preds, dataset, corruption, severity):
    """One row per image for one condition: true label and, per model, the prediction
    and whether it is correct. Clean is corruption 'none', severity 0.
    `preds` = add_class_names(load_predictions())."""
    d = preds[(preds['dataset'] == dataset) & (preds['corruption'] == corruption)
              & (preds['severity'] == severity)]
    wide = d.pivot(index='image_id', columns='model', values=['pred_name', 'correct'])
    wide.columns = [f'{v}_{m}' for v, m in wide.columns]
    true = d.drop_duplicates('image_id').set_index('image_id')[['true_label', 'true_name']]
    return true.join(wide)


def find_flips(preds, dataset, model, corruption, severity, direction='right_to_wrong'):
    """Image ids whose prediction by `model` flips between clean and the corrupted condition.
    direction: 'right_to_wrong' (the corruption breaks it) or 'wrong_to_right'."""
    clean = image_table(preds, dataset, 'none', 0)[f'correct_{model}']
    corr = image_table(preds, dataset, corruption, severity)[f'correct_{model}']
    if direction == 'right_to_wrong':
        mask = clean & ~corr
    elif direction == 'wrong_to_right':
        mask = ~clean & corr
    else:
        raise ValueError(direction)
    return mask[mask].index.tolist()


def find_disagreements(preds, dataset, corruption, severity, right=('deit_small',),
                       wrong=('resnet50_tv_v1',), clean_correct_for_all=True):
    """Image ids where every model in `right` is correct and every model in `wrong` is wrong
    under the condition. By default only images that all models get right when clean, so the
    difference is caused by the corruption."""
    t = image_table(preds, dataset, corruption, severity)
    mask = np.ones(len(t), dtype=bool)
    for m in right:
        mask &= t[f'correct_{m}'].to_numpy(dtype=bool)
    for m in wrong:
        mask &= ~t[f'correct_{m}'].to_numpy(dtype=bool)
    ids = t.index[mask]
    if clean_correct_for_all:
        c = image_table(preds, dataset, 'none', 0)
        ok = c[[f'correct_{m}' for m in MODELS if f'correct_{m}' in c]].all(axis=1)
        ids = [i for i in ids if ok.get(i, False)]
    return list(ids)


def pick_clean_correct(preds, dataset, n=1, seed=42):
    """n random image ids that every model classifies correctly when clean
    (a fair starting image for the corruption grid)."""
    c = image_table(preds, dataset, 'none', 0)
    ok = c[[f'correct_{m}' for m in MODELS]].all(axis=1)
    ids = ok[ok].index.to_numpy()
    return list(np.random.default_rng(seed).choice(ids, size=n, replace=False))


def sample(ids, n, seed=42):
    """A reproducible random sample of at most n ids (for picking examples from a long list)."""
    ids = list(ids)
    if len(ids) <= n:
        return ids
    return list(np.random.default_rng(seed).choice(ids, size=n, replace=False))


# =========================================================================
# Regenerating images (needs data/)
# =========================================================================
@lru_cache(maxsize=None)
def _pets_test_paths():
    from src.data import get_pets
    return {Path(p).stem: str(p) for p in get_pets('test')._images}


@lru_cache(maxsize=None)
def _cifar_test():
    from src.data import get_cifar10
    return get_cifar10('test').data


def _upsample_like_preprocess(img32):
    """CIFAR: the same bilinear upsampling to 224 that src.evaluate.preprocess applies."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(img32)).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    return (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)


def load_image(dataset, image_id, corruption='none', severity=0, as_model_sees=True):
    """The uint8 (H, W, 3) image that was evaluated, before normalisation.
    Clean = corruption 'none', severity 0. For CIFAR-10, as_model_sees=True returns the
    224x224 upsampled image (what the model saw); False returns the native 32x32 image."""
    if dataset == 'imagenet':
        from src.imagenet import imagenet_corrupted_224
        return imagenet_corrupted_224((image_id, corruption, severity))

    if dataset == 'pets':
        from PIL import Image
        from src.data import PETS_GEOMETRY, corrupt_image
        with Image.open(_pets_test_paths()[image_id]) as img:
            clean = np.array(PETS_GEOMETRY(img.convert('RGB')))
        return clean if corruption == 'none' else corrupt_image(clean, 'pets', image_id, corruption, severity)

    if dataset == 'cifar10':
        from src.data import load_cifar10c
        idx = int(image_id.rsplit('_', 1)[1])          # 'cifar10_test_00007' -> 7
        img = _cifar_test()[idx] if corruption == 'none' else np.asarray(load_cifar10c(corruption, severity)[idx])
        return _upsample_like_preprocess(img) if as_model_sees else img

    raise ValueError(f'unknown dataset: {dataset}')


# =========================================================================
# Figures
# =========================================================================
def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG_DIR / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    return FIG_DIR / f'{name}.pdf'


def _marks(ax, row, models=MODELS):
    """One marker per model under an image (its colour and shape from MODEL_STYLE):
    filled = correct, hollow = wrong."""
    for k, m in enumerate(models):
        ok = bool(row[f'correct_{m}'])
        ax.scatter([0.35 + 0.15 * k], [-0.06], s=40, transform=ax.transAxes, clip_on=False,
                   marker=MODEL_STYLE[m]['marker'], linewidth=1.5,
                   facecolor=MODEL_STYLE[m]['color'] if ok else 'white', edgecolor=MODEL_STYLE[m]['color'])


def corruption_grid(dataset, image_id, severities=(1, 3, 5), corruptions=CORRUPTIONS,
                    preds=None, name=None, size=1.3):
    """Rows: corruptions. Columns: clean, then the given severities. With `preds`, a dot per
    model under each image shows whether that model was right (filled) or wrong (hollow).
    Saves results/figures/<name>.pdf and .png when `name` is given."""
    import matplotlib.pyplot as plt
    cols = [('none', 0)] + [(None, s) for s in severities]
    fig, axes = plt.subplots(len(corruptions), len(cols),
                             figsize=(size * len(cols), size * len(corruptions) * (1.12 if preds is not None else 1)),
                             squeeze=False)
    clean = load_image(dataset, image_id)
    for r, c in enumerate(corruptions):
        for k, (_, s) in enumerate(cols):
            ax = axes[r, k]
            img = clean if s == 0 else load_image(dataset, image_id, c, s)
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title('Clean' if s == 0 else f'Severity {s}', fontsize=8)
            if k == 0:
                ax.set_ylabel(CORRUPTION_NAMES[c], fontsize=8)
            if preds is not None:
                row = image_table(preds, dataset, 'none' if s == 0 else c, s).loc[image_id]
                _marks(ax, row)
    if preds is not None:
        true = image_table(preds, dataset, 'none', 0).loc[image_id, 'true_name']
        handles = [plt.Line2D([], [], marker=MODEL_STYLE[m]['marker'], linestyle='', color=MODEL_STYLE[m]['color'], label=MODEL_STYLE[m]['label'])
                   for m in MODELS]
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, -0.04))
        fig.suptitle(f'{DATASET_NAMES[dataset]}, true class: {true}  (filled = correct, hollow = wrong)',
                     fontsize=8)
    fig.tight_layout()
    if name:
        _save(fig, name)
    return fig


def prediction_panel(dataset, image_ids, corruption, severity, preds, name=None, size=1.6):
    """One column per image: clean on top, corrupted below, then the true class and each
    model's prediction under the corruption (coloured by model, struck through if wrong)."""
    import matplotlib.pyplot as plt
    t = image_table(preds, dataset, corruption, severity)
    n = len(image_ids)
    fig, axes = plt.subplots(2, n, figsize=(size * n, size * 2 + 0.9), squeeze=False)
    for k, i in enumerate(image_ids):
        axes[0, k].imshow(load_image(dataset, i))
        axes[1, k].imshow(load_image(dataset, i, corruption, severity))
        for ax in axes[:, k]:
            ax.set_xticks([]); ax.set_yticks([])
        row = t.loc[i]
        lines = [f'true: {row["true_name"]}'] + [
            ('' if row[f'correct_{m}'] else '✗ ') + str(row[f'pred_name_{m}']) for m in MODELS]
        for j, (text, color) in enumerate(zip(lines, ['black'] + [MODEL_STYLE[m]['color'] for m in MODELS])):
            axes[1, k].text(0.5, -0.08 - 0.13 * j, text[:28], transform=axes[1, k].transAxes,
                            ha='center', va='top', fontsize=6.5, color=color)
    axes[0, 0].set_ylabel('Clean', fontsize=8)
    axes[1, 0].set_ylabel(f'{CORRUPTION_NAMES[corruption]}, s{severity}', fontsize=8)
    handles = [plt.Line2D([], [], marker=MODEL_STYLE[m]['marker'], linestyle='', color=MODEL_STYLE[m]['color'], label=MODEL_STYLE[m]['label'])
               for m in MODELS]
    fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    if name:
        _save(fig, name)
    return fig
