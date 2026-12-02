"""Oxford-IIIT Pet helpers for parallel corruption generation.

The images, geometry and seeds are exactly those of src.data
(get_pets, PETS_GEOMETRY, corrupt_image with dataset='pets'), so the corrupted
images are identical to the ones checked in 01b_imagenet_preparation.

Drafted with the assistance of Claude (Anthropic); to be reviewed and tested by the authors.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import PETS_GEOMETRY, corrupt_image


def pets_items(ds):
    """(image_path, image_id, label) for every image of a get_pets() split, in dataset order."""
    return [(str(p), Path(p).stem, int(l)) for p, l in zip(ds._images, ds._labels)]


def pets_corrupted_224(args):
    """(image_path, image_id, corruption, severity) -> uint8 (224, 224, 3); 'none' = clean.
    Same steps as src.data.pets_clean_224 (RGB, resize 256, center crop 224) + corrupt_image.
    Top-level function so it can be used with a process pool (corruption runs on the CPU)."""
    path, image_id, corruption, severity = args
    with Image.open(path) as img:
        clean = np.array(PETS_GEOMETRY(img.convert('RGB')))
    if corruption == 'none':
        return clean
    return corrupt_image(clean, 'pets', image_id, corruption, severity)
