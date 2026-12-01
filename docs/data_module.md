# `src/data.py` — explained

> *Drafted with the assistance of Claude (Anthropic) as a learning aid; reviewed and tested by the authors.*

*Shared data module of the CNN vs ViT robustness project. Written to explain the code to teammates.*

---

## 1. Why this module exists

All notebooks (`01_data_preparation`, `02_evaluate`, later `03_analysis`) need the same data.
Instead of copying download/loading code into every notebook, it lives **in one place**:

- **Fair comparison:** every model sees *exactly* the same images, splits and corruptions, because they all go through the same functions.
- **No duplicated code:** a change (e.g. a new corruption) is made once and every notebook picks it up.
- **Reproducible anywhere:** each function downloads data from the **official source only if it is not already there**, so the same code works on Colab, a laptop or the HPC.

`01_data_preparation` **checks and documents** what these functions produce (shapes, labels, image order, determinism, figures).
`02_evaluate` just **uses** them.

```python
from src.data import get_cifar10, get_cifar10c, load_cifar10c, get_pets, corrupt_image
```

---

## 2. Design principles

| Principle | How it shows up in the code |
|---|---|
| **Model-agnostic data** | No normalisation or model-specific preprocessing here. That happens in `02_evaluate`, with each model's mean/std. |
| **Download only if missing** | Every `get_*` function checks first; re-running is cheap. |
| **Single source of truth** | `SEED`, `CORRUPTIONS`, `SEVERITIES` are defined once here. |
| **No hidden side effects** | Importing the module does not change global random state; seeds are set in each notebook. |
| **Data outside git** | Everything is written to `<repo>/data/`, which is in `.gitignore`. Data is re-created by the code, never committed. |

---

## 3. Structure of the file

### 3.1 Paths and configuration

```python
ROOT = Path(__file__).resolve().parents[1]   # repository root
DATA = ROOT / 'data'
SEED = 42
CORRUPTIONS = ['gaussian_noise', 'defocus_blur', 'brightness', 'contrast']
SEVERITIES = [1, 2, 3, 4, 5]
```

- **`ROOT`** is computed from the location of `data.py` itself (`src/data.py` → two levels up = repository root). No hard-coded personal paths, so it works on any machine.
- **`CORRUPTIONS`**: Gaussian noise (adds high frequencies), defocus blur (removes high frequencies), brightness and contrast (global photometric changes). Chosen to cover different kinds of perturbation.
- To add a corruption or change the seed for the whole project, edit only these lines.

### 3.2 CIFAR-10 — `get_cifar10(split)`

- Downloads CIFAR-10 with torchvision from the official source (University of Toronto) and returns the `'train'` (50,000) or `'test'` (10,000) split.
- **No transforms:** images stay raw (`uint8`, 32×32×3).
- Train → fits the linear probe. Test → clean baseline (and source of CIFAR-10-C).
- Note: torchvision downloads one archive (~170 MB) containing both splits; the Toronto server can be very slow (~23 min observed on Colab).

### 3.3 CIFAR-10-C — `get_cifar10c()`, `load_cifar10c()`, `load_cifar10c_labels()`

**What CIFAR-10-C is:** the 10,000 CIFAR-10 *test* images corrupted with 15 standard (+4 extra) corruptions at 5 severities (Hendrycks & Dietterich, 2019). Each corruption is one `.npy` file with 50,000 images: 10,000 per severity, severity 1 first, severity 5 last.

**`get_cifar10c()`**
1. If the 4 needed files + `labels.npy` already exist → do nothing.
2. Otherwise download the 2.9 GB archive from Zenodo and **verify its MD5 checksum** (the value published by the authors). A corrupted or incomplete download fails loudly instead of silently giving wrong data.
3. Extract **only** the 4 corruptions we use + `labels.npy` (~0.6 GB instead of 2.9 GB). `filter='data'` protects against malicious archive paths.
4. Delete the archive to free disk space.

**`load_cifar10c(corruption, severity)`**
- Returns the 10,000 images of one corruption and severity by slicing the right block of the file.
- Uses `mmap_mode='r'`: NumPy reads from disk only the part that is needed instead of loading the whole file into memory.
- **Row *i* corresponds to CIFAR-10 test image *i*** — verified in `01` (labels identical; each corrupted image is much closer to its own clean image than to a different one). This is what allows image-by-image comparisons.

**`load_cifar10c_labels()`** returns the labels of one severity block (identical to the CIFAR-10 test labels).

### 3.4 Oxford-IIIT Pet — `get_pets()`, `pets_image_id()`, `pets_clean_224()`

- **`get_pets(split)`**: downloads the dataset with torchvision (official Oxford source) and returns the official `'trainval'` (3,680) or `'test'` (3,669) split. Label = breed (0–36). 37 breeds (25 dogs, 12 cats), variable image sizes.
- **`PETS_GEOMETRY`**: resize the shorter side to 256 (bilinear) + center-crop 224×224 — the standard ImageNet evaluation geometry.
- **`pets_clean_224(ds, i)`**: returns the clean 224×224 `uint8` crop and its label. **This crop is both the clean baseline and the input to every corruption**, so clean and corrupted images differ *only* by the corruption.
- **`pets_image_id(ds, i)`**: identifier = original file name without extension (e.g. `Abyssinian_201`). Stable on any machine, unlike a list index. It is the key used in the manifests, in the prediction files and in the corruption seeds.

**Why crop to 224 *before* corrupting?** The corruption parameters come from ImageNet-C and are calibrated for 224×224 images. Corrupting a 500×375 image and then shrinking it would smooth the corruption, so "severity 3" would no longer mean the same thing.

### 3.5 Reproducible corruptions — `corruption_seed()`, `corrupt_image()`

There is no official corrupted version of Pets, so we generate it with the `imagecorruptions` package (Michaelis et al., 2019), which reimplements the ImageNet-C corruptions for images of any size.

- **`corruption_seed(dataset, image_id, corruption, severity)`** → a deterministic 32-bit seed computed with `zlib.crc32`.
- **`corrupt_image(img224, dataset, image_id, corruption, severity)`** → seeds NumPy *right before* calling `imagecorruptions.corrupt`, then returns a `uint8` (224, 224, 3) image.

**Why one seed per image (and not just a global seed)?**
With a single global seed, the noise of each image depends on how many random numbers were drawn before it. Generating images in a different order (or a different subset) would give different images. With a per-image seed, each corrupted image is **always the same, in any order, on any machine** — verified in `01` (forward vs reverse order give identical results).

**Why `zlib.crc32` and not Python's `hash()`?** `hash()` of a string is randomised in every Python session (a security feature), so it would change seeds between runs. `crc32` always returns the same value.

**Why `dataset` is part of the seed:** if another dataset is added later and two files happen to have the same name, they will not share a seed.

**Why regenerate instead of storing?** Storing 3,669 test images × 20 versions at 224×224×3 would take ~11 GB (noise does not compress well; JPEG would alter the corruptions). Since generation is deterministic, regenerating gives exactly the same images. On the HPC they can be stored as a cache, but generation stays seeded.

**Verified in `01`:** `imagecorruptions` brightness is identical (max difference 0) to the original `make_imagenet_c.py` implementation. On dark regions, brightness produces a purple/blue tint (it raises the HSV value of near-black pixels, revealing their unstable hue) — this is the defined corruption, not a bug.

`imagecorruptions` is imported *inside* `corrupt_image`, so code that only needs CIFAR can import the module without having the package installed.

---

## 4. Likely questions (and short answers)

- **Why not normalise images here?** Each model has its own normalisation; data must stay model-agnostic so any model can reuse it.
- **Why is CIFAR stored at 32×32?** Upsampling to 224 is done at load time (in `02`); storing it at 224 would take ~49× more space and fix a single resolution.
- **What if the data is lost (Colab session ends, HPC fails)?** Nothing is lost that cannot be recreated: re-running the code downloads and regenerates identical data. Only code and results are precious — they live in git.
- **How do I add a new dataset?** Add a `get_<dataset>()` function (and, if needed, a geometry function); nothing else in the module changes.
- **How do I use it in a notebook?** Clone the repo, add its root to `sys.path`, then `from src.data import ...` (see the setup cell of `01`/`02`).

---

## 5. Known caveats

- `imagecorruptions` 1.1.2 imports `pkg_resources`, which **setuptools ≥ 81 removes** → pin `setuptools<81` in `requirements.txt`.
- `pets_image_id` uses torchvision's internal attribute `_images` (and `01` uses `_labels`); a future torchvision version could rename it.
- Exact reproducibility of regenerated corruptions requires the **same `imagecorruptions` and NumPy versions** (recorded in each notebook).
- The CIFAR-10 server (Toronto) is slow; a checksum-verified mirror could speed up repeated Colab sessions.

---

## 6. Sources

- CIFAR-10: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, tech. report, University of Toronto, 2009.
- CIFAR-10-C / ImageNet-C: D. Hendrycks, T. Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019. Data: https://zenodo.org/records/2535967
- Oxford-IIIT Pet: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, CVPR 2012.
- `imagecorruptions`: C. Michaelis et al., *Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming*, arXiv:1907.07484, 2019. https://github.com/bethgelab/imagecorruptions
