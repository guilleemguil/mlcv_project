"""ImageNet validation subset for the CNN vs ViT robustness study.

ImageNet (ILSVRC-2012) is downloaded from the Hugging Face dataset
`ILSVRC/imagenet-1k`. It is gated: every user must accept the terms on the
dataset page and use a Hugging Face access token. Only the validation split is
used; the pre-trained models were trained on the train split and never saw it.

A class-balanced, seeded subset (N_PER_CLASS images per class) is kept as the
original JPEG files; the ~6.7 GB of downloaded parquet shards are deleted.
Corruptions are generated with the same code as for Oxford-IIIT Pet
(src.data.corrupt_image), following the ImageNet-C protocol.

Drafted with the assistance of Claude (Anthropic); to be reviewed and tested by the authors.
"""
from pathlib import Path
import json
import re
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from src.data import DATA, SEED, PETS_GEOMETRY

# --- Paths and configuration ------------------------------------------------
IMAGENET_REPO = 'ILSVRC/imagenet-1k'            # gated Hugging Face dataset
IMAGENET_DIR = DATA / 'imagenet'
SUBSET_DIR = IMAGENET_DIR / 'val_subset'        # selected original JPEG files
VAL_INDEX = IMAGENET_DIR / 'val_index.csv'      # image_id + label of all 50,000 images
SUBSET_INDEX = IMAGENET_DIR / 'val_subset.csv'  # the selected subset
HF_NAMES = IMAGENET_DIR / 'hf_label_names.json' # class names stored in the parquet metadata
SHARD_DIR = DATA / 'tmp' / 'imagenet_val'       # temporary download location
SHARDS_DONE = SHARD_DIR / '.download_complete'  # written only after a complete download

N_CLASSES = 1000
N_PER_CLASS = 10          # 10,000 images; 50 would be the full validation set

# Same geometry as Oxford-IIIT Pet and as ImageNet-C:
# shorter side 256 (bilinear), center crop 224.
GEOMETRY_224 = PETS_GEOMETRY

# Validation file names look like ILSVRC2012_val_00000001(.JPEG), sometimes
# followed by the WordNet ID of the class (e.g. _n01751748).
_VAL_NAME = re.compile(r'(ILSVRC2012_val_\d{8})(?:_(n\d{8}))?')


# =========================================================================
# Download and indexing
# =========================================================================
def _download_val_shards(token=None):
    """Download only the validation parquet shards (~6.7 GB). Skipped entirely (no network
    access) if a previous download completed; an interrupted download resumes."""
    shards = sorted(SHARD_DIR.glob('data/validation-*.parquet'))
    if SHARDS_DONE.exists() and shards:
        return shards
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=IMAGENET_REPO, repo_type='dataset',
                      allow_patterns=['data/validation-*.parquet'],
                      local_dir=SHARD_DIR, token=token)
    shards = sorted(SHARD_DIR.glob('data/validation-*.parquet'))
    if not shards:
        raise FileNotFoundError(
            f"No validation shards found in {SHARD_DIR}. Check that you accepted the "
            f"terms of {IMAGENET_REPO} and that your token has read access.")
    SHARDS_DONE.touch()
    return shards


def _parse_name(path, fallback):
    """(image_id, wnid) from a validation file name; fallback id if no name is stored."""
    m = _VAL_NAME.search(Path(path or '').name)
    return (m.group(1), m.group(2)) if m else (fallback, None)


def _index_shards(shards):
    """One row per validation image: image_id, label, wnid, and where it is stored."""
    import pyarrow.parquet as pq
    rows, g = [], 0
    for s, path in enumerate(shards):
        r = 0
        for batch in pq.ParquetFile(path).iter_batches(columns=['image', 'label'], batch_size=512):
            d = batch.to_pydict()
            for img, label in zip(d['image'], d['label']):
                image_id, wnid = _parse_name(img.get('path'), f'imagenet_val_{g:05d}')
                rows.append((image_id, int(label), wnid, s, r))
                r += 1
                g += 1
    return pd.DataFrame(rows, columns=['image_id', 'label', 'wnid', 'shard', 'row'])


def _hf_label_names(shard):
    """Class names stored by Hugging Face in the parquet metadata (None if absent)."""
    import pyarrow.parquet as pq
    meta = pq.read_schema(shard).metadata or {}
    try:
        return json.loads(meta[b'huggingface'])['info']['features']['label']['names']
    except (KeyError, ValueError, TypeError):
        return None


# =========================================================================
# Subset selection and extraction
# =========================================================================
def select_subset(val_index, n_per_class=N_PER_CLASS, seed=SEED):
    """Seeded, class-balanced subset. Images are sorted by image_id first, so the
    selection does not depend on how the shards are ordered."""
    rng = np.random.default_rng(seed)
    df = val_index.sort_values('image_id', ignore_index=True)
    chosen = []
    for c in range(N_CLASSES):
        ids = df.loc[df['label'] == c, 'image_id'].to_numpy()
        chosen.extend(rng.choice(ids, size=n_per_class, replace=False))
    subset = df[df['image_id'].isin(set(chosen))]
    return subset.sort_values(['label', 'image_id'], ignore_index=True)


def _extract(shards, subset):
    """Write the selected images as their original JPEG bytes (no re-encoding)."""
    import pyarrow.parquet as pq
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    for s, group in subset.groupby('shard'):
        images = pq.read_table(shards[s], columns=['image']).column('image')
        for image_id, img in zip(group['image_id'], images.take(group['row'].to_numpy()).to_pylist()):
            (SUBSET_DIR / f'{image_id}.JPEG').write_bytes(img['bytes'])


def imagenet_subset_ready(n_per_class=N_PER_CLASS):
    """True if the subset index and every selected JPEG are already on disk,
    i.e. nothing needs to be downloaded (no network or token needed)."""
    if not SUBSET_INDEX.exists():
        return False
    subset = pd.read_csv(SUBSET_INDEX)
    return (len(subset) == n_per_class * N_CLASSES and
            all((SUBSET_DIR / f'{i}.JPEG').exists() for i in subset['image_id']))


def get_imagenet_val_subset(token=None, n_per_class=N_PER_CLASS, keep_shards=False):
    """Download (only if needed), index, select and extract the validation subset.
    Every step is skipped if its result is already on disk: subset ready -> nothing to do;
    complete shard download -> no download; val_index.csv -> no re-indexing.
    Returns a DataFrame with one row per selected image (image_id, label, wnid, shard, row)."""
    if imagenet_subset_ready(n_per_class):
        return pd.read_csv(SUBSET_INDEX)

    shards = _download_val_shards(token)
    IMAGENET_DIR.mkdir(parents=True, exist_ok=True)
    names = _hf_label_names(shards[0])
    if names is not None:
        HF_NAMES.write_text(json.dumps(names))
    if VAL_INDEX.exists():                          # indexing already done in an earlier run
        val_index = pd.read_csv(VAL_INDEX)
    else:
        val_index = _index_shards(shards)
        val_index.to_csv(VAL_INDEX, index=False)

    subset = select_subset(val_index, n_per_class)
    _extract(shards, subset)
    subset.to_csv(SUBSET_INDEX, index=False)
    if not keep_shards:
        shutil.rmtree(SHARD_DIR)                     # free ~6.7 GB
    return subset


# =========================================================================
# Loading
# =========================================================================
def imagenet_clean_224(image_id):
    """Clean 224x224 uint8 RGB image (H, W, 3). Some ImageNet files are grayscale
    or CMYK, so every image is converted to RGB first."""
    with Image.open(SUBSET_DIR / f'{image_id}.JPEG') as img:
        return np.array(GEOMETRY_224(img.convert('RGB')))


def imagenet_class_names():
    """The 1000 class names in the models' output order (from torchvision's metadata,
    no download needed)."""
    from torchvision.models import ResNet50_Weights
    return list(ResNet50_Weights.IMAGENET1K_V1.meta['categories'])


def imagenet_corrupted_224(args):
    """(image_id, corruption, severity) -> corrupted uint8 (224, 224, 3); severity 0 = clean.
    Top-level function so it can be used with a process pool (corruption runs on the CPU)."""
    from src.data import corrupt_image
    image_id, corruption, severity = args
    img = imagenet_clean_224(image_id)
    if corruption == 'none':
        return img
    return corrupt_image(img, 'imagenet', image_id, corruption, severity)
