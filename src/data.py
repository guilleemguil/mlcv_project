"""Shared data utilities for the CNN vs ViT robustness study.

Every function downloads data from its official source only if it is not
already present, so the notebooks can be re-run on any machine
(Colab, laptop, HPC). Data lives in <repo>/data/, which is ignored by git.

Drafted with the assistance of Claude (Anthropic); reviewed and tested by the authors.
"""
from pathlib import Path
import tarfile
import zlib

import numpy as np
from torchvision import transforms
from torchvision.datasets import CIFAR10, OxfordIIITPet
from torchvision.datasets.utils import download_url

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]   # repository root (src/ -> repo)
DATA = ROOT / 'data'

# --- Study configuration (single source of truth) -------------------------
SEED = 42
CORRUPTIONS = ['gaussian_noise', 'defocus_blur', 'brightness', 'contrast']
SEVERITIES = [1, 2, 3, 4, 5]


# =========================================================================
# CIFAR-10  (Krizhevsky, 2009)
# =========================================================================
def get_cifar10(split):
    """Raw CIFAR-10 split ('train' or 'test'): uint8 32x32 images, no transforms."""
    return CIFAR10(root=DATA / 'cifar10', train=(split == 'train'), download=True)


# =========================================================================
# CIFAR-10-C  (Hendrycks & Dietterich, 2019) - https://zenodo.org/records/2535967
# =========================================================================
C10C_URL = 'https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1'
C10C_MD5 = '56bf5dcef84df0e2308c6dcbcbbd8499'   # checksum published on Zenodo
C10C_DIR = DATA / 'cifar10c'
N_TEST = 10_000                                 # images per severity block


def get_cifar10c(corruptions=CORRUPTIONS):
    """Download the archive, verify MD5, extract only the needed files, delete the archive."""
    needed = [f'{c}.npy' for c in corruptions] + ['labels.npy']
    if all((C10C_DIR / f).exists() for f in needed):
        return C10C_DIR
    tmp = DATA / 'tmp'
    download_url(C10C_URL, root=tmp, filename='CIFAR-10-C.tar', md5=C10C_MD5)
    tar_path = tmp / 'CIFAR-10-C.tar'
    with tarfile.open(tar_path) as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in needed:
                member.name = name                       # drop the inner folder
                tar.extract(member, path=C10C_DIR, filter='data')
    tar_path.unlink()                                    # free ~2.9 GB
    return C10C_DIR


def load_cifar10c(corruption, severity):
    """The 10,000 CIFAR-10-C images for one corruption and severity (1-5).
    Row i corresponds to CIFAR-10 test image i (verified in 01_data_preparation)."""
    arr = np.load(C10C_DIR / f'{corruption}.npy', mmap_mode='r')
    return arr[(severity - 1) * N_TEST: severity * N_TEST]


def load_cifar10c_labels():
    """Labels of one severity block (identical to the CIFAR-10 test labels)."""
    return np.load(C10C_DIR / 'labels.npy')[:N_TEST]


# =========================================================================
# Oxford-IIIT Pet  (Parkhi et al., 2012)
# =========================================================================
def get_pets(split):
    """Raw Oxford-IIIT Pet split ('trainval' or 'test'); label = breed (0-36)."""
    return OxfordIIITPet(root=DATA / 'pets', split=split,
                         target_types='category', download=True)


# Fixed geometry: resize shorter side to 256, center-crop 224 (ImageNet protocol).
# This crop is both the clean baseline and the input to every corruption.
PETS_GEOMETRY = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
])


def pets_image_id(ds, i):
    """Stable identifier: original file name without extension (e.g. 'Abyssinian_201')."""
    return Path(ds._images[i]).stem


def pets_clean_224(ds, i):
    """Clean 224x224 uint8 image (H, W, 3) and its label."""
    img, label = ds[i]
    return np.array(PETS_GEOMETRY(img)), label


# =========================================================================
# Reproducible corruptions  (imagecorruptions; Michaelis et al., 2019)
# =========================================================================
def corruption_seed(dataset, image_id, corruption, severity):
    """Deterministic 32-bit seed; zlib.crc32 is stable across sessions, unlike hash()."""
    return zlib.crc32(f"{dataset}|{image_id}|{corruption}|{severity}".encode())


def corrupt_image(img224, dataset, image_id, corruption, severity):
    """Apply one corruption with a per-image seed -> identical result on any machine
    and in any generation order. Returns uint8 (224, 224, 3)."""
    from imagecorruptions import corrupt   # imported here: only needed for Pets
    np.random.seed(corruption_seed(dataset, image_id, corruption, severity))
    out = corrupt(img224, corruption_name=corruption, severity=severity)
    return np.clip(out, 0, 255).astype(np.uint8)
