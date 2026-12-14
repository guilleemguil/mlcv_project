"""Analysis of the prediction files written by src/evaluate.py (part A: quantitative results).

Only needs pandas, numpy and matplotlib: it reads results/predictions/ and never
loads images or models, so it runs on a laptop without a GPU.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / 'results' / 'predictions'
TABLE_DIR = ROOT / 'results' / 'tables'

# Same values as in src/data.py and src/models.py. They are not imported from there
# because those modules need torch/torchvision, which the analysis does not.
DATASETS = ['imagenet', 'pets', 'cifar10']
MODELS = ['resnet50_tv_v1', 'resnet50_timm_a1', 'deit_small']
CORRUPTIONS = ['gaussian_noise', 'defocus_blur', 'brightness', 'contrast']
SEVERITIES = [1, 2, 3, 4, 5]
N_TEST = {'imagenet': 10_000, 'pets': 3_669, 'cifar10': 10_000}   # test images per condition
N_CORRUPTED = len(CORRUPTIONS) * len(SEVERITIES)                    # 20 corrupted conditions

SEED = 42          # same seed as the rest of the project
N_BOOT = 1000      # bootstrap repetitions for the confidence intervals
METRICS = ['clean_acc', 'corrupt_acc', 'rel_acc']


# =========================================================================
# Loading
# =========================================================================
def load_predictions(pred_dir=PRED_DIR):
    """All prediction files in one long table: one row per (dataset, model, condition, image).

    Adds a boolean column `correct` (true_label == pred_label); every metric of part A
    is a mean of this column over some group of rows.
    """
    frames = [pd.read_csv(pred_dir / f'{d}_{m}.csv') for d in DATASETS for m in MODELS]
    df = pd.concat(frames, ignore_index=True)
    df['correct'] = df['true_label'] == df['pred_label']
    return df


def load_run_info(pred_dir=PRED_DIR):
    """The .json file written next to each prediction file (probe settings, library versions)."""
    return {(d, m): json.loads((pred_dir / f'{d}_{m}.json').read_text())
            for d in DATASETS for m in MODELS}


# =========================================================================
# Sanity checks (run before computing anything)
# =========================================================================
def check_predictions(df, info):
    """Stop with a clear message if the prediction files are incomplete or inconsistent."""
    expected_conditions = {('none', 0)} | {(c, s) for c in CORRUPTIONS for s in SEVERITIES}

    # Checks within each file (one dataset x model)
    for (dataset, model), g in df.groupby(['dataset', 'model']):
        name = f'{dataset} / {model}'
        n = N_TEST[dataset]

        # 1. Complete: the 21 conditions, n images in each, no duplicated rows, no missing values
        conditions = set(zip(g['corruption'], g['severity']))
        assert conditions == expected_conditions, f'{name}: unexpected conditions {sorted(conditions)}'
        sizes = g.groupby(['corruption', 'severity']).size()
        assert (sizes == n).all(), f'{name}: images per condition {sorted(sizes.unique())}, expected {n}'
        assert not g.duplicated(['corruption', 'severity', 'image_id']).any(), f'{name}: duplicated rows'
        assert not g.isna().any().any(), f'{name}: missing values'

        # 3b. An image keeps the same true label in every condition
        assert (g.groupby('image_id')['true_label'].nunique() == 1).all(), \
            f'{name}: the true label of an image changes between conditions'

    # Checks across models (within each dataset)
    for dataset, g in df.groupby('dataset'):
        clean = g[g['corruption'] == 'none']
        labels = clean.pivot(index='image_id', columns='model', values='true_label')
        assert set(labels.columns) == set(MODELS), f'{dataset}: models found {list(labels.columns)}'

        # 2. Every model was evaluated on exactly the same images
        #    (an image missing for one model shows up as an empty cell after the pivot)
        assert not labels.isna().any().any(), f'{dataset}: the models were evaluated on different images'

        # 3a. An image has the same true label for every model
        assert (labels.nunique(axis=1) == 1).all(), f'{dataset}: true labels differ between models'

    # 4. Linear probe (CIFAR-10 and Pets; ImageNet uses the original 1000-class head, no probe)
    for (dataset, model), run in info.items():
        if dataset == 'imagenet':
            continue
        probe = run['probe']
        assert probe['converged'], f'{dataset} / {model}: the probe did not converge'
        assert not probe['best_C_at_grid_edge'], \
            f'{dataset} / {model}: best C ({probe["best_C"]}) is at the edge of the grid'

    print('All checks passed.')


# =========================================================================
# Summary table with bootstrap confidence intervals
# =========================================================================
def per_image_counts(df):
    """Summarise the 21 rows of each (dataset, model, image) into two numbers:
    `clean`   = 1 if the clean image is classified correctly, else 0
    `corrupt` = number of the 20 corrupted versions classified correctly (0-20)
    """
    keys = ['dataset', 'model', 'image_id']
    clean = df[df['corruption'] == 'none'].set_index(keys)['correct'].astype(int)
    corrupt = df[df['corruption'] != 'none'].groupby(keys)['correct'].sum()
    return pd.DataFrame({'clean': clean, 'corrupt': corrupt})


def _metrics(clean, corrupt):
    """The three summary metrics for every model at once.

    clean, corrupt: arrays of shape (images, models) from per_image_counts.
    clean_acc   = accuracy on the clean images
    corrupt_acc = mean accuracy over the 20 corrupted conditions
    rel_acc     = corrupt_acc / clean_acc (share of the clean accuracy that is kept)
    """
    clean_acc = clean.mean(axis=0)
    corrupt_acc = corrupt.sum(axis=0) / (N_CORRUPTED * len(corrupt))
    return {'clean_acc': clean_acc, 'corrupt_acc': corrupt_acc, 'rel_acc': corrupt_acc / clean_acc}


def summary_table(df, n_boot=N_BOOT, seed=SEED):
    """Clean, mean corrupted and mean relative accuracy per (dataset, model), with 95% CIs.

    CIs come from a bootstrap over test images: the images are resampled with replacement
    n_boot times and the metrics recomputed each time. An image is resampled together with
    all its conditions, and the same resampled images are used for every model, because
    that is how the evaluation was done (same images, every condition, every model).
    The interval is the 2.5th-97.5th percentile of the n_boot values.
    """
    counts = per_image_counts(df)
    rows = []
    for dataset in DATASETS:
        c = counts.loc[dataset]                                    # index: (model, image_id)
        clean = c['clean'].unstack('model')[MODELS].to_numpy()     # (images, models)
        corrupt = c['corrupt'].unstack('model')[MODELS].to_numpy()
        n_images = len(clean)

        point = _metrics(clean, corrupt)                           # on the real test set
        rng = np.random.default_rng(seed)
        boot = {m: np.empty((n_boot, len(MODELS))) for m in METRICS}
        for b in range(n_boot):
            idx = rng.integers(0, n_images, n_images)              # same images for every model
            for m, values in _metrics(clean[idx], corrupt[idx]).items():
                boot[m][b] = values

        for j, model in enumerate(MODELS):
            row = {'dataset': dataset, 'model': model, 'n_images': n_images}
            for m in METRICS:
                low, high = np.percentile(boot[m][:, j], [2.5, 97.5])
                row[m], row[f'{m}_low'], row[f'{m}_high'] = point[m][j], low, high
            rows.append(row)
    return pd.DataFrame(rows).set_index(['dataset', 'model'])


def format_summary(table):
    """Readable version of summary_table: '79.5 [78.7, 80.3]' in %."""
    names = {'clean_acc': 'Clean acc. (%)', 'corrupt_acc': 'Corrupted acc. (%)',
             'rel_acc': 'Relative acc. (%)'}
    out = pd.DataFrame(index=table.index)
    for m, name in names.items():
        out[name] = [f'{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]'
                     for v, lo, hi in zip(table[m], table[f'{m}_low'], table[f'{m}_high'])]
    return out


# =========================================================================
# Accuracy per condition (corruption x severity) with bootstrap CIs
# =========================================================================
FIG_DIR = ROOT / 'results' / 'figures'
CONDITIONS = [('none', 0)] + [(c, s) for c in CORRUPTIONS for s in SEVERITIES]


def condition_table(df, n_boot=N_BOOT, seed=SEED):
    """Accuracy and relative accuracy for every (dataset, model, corruption, severity), with 95% CIs.

    Same bootstrap as summary_table (same seed, so the same resampled images): every
    resample reweights the test images, and the same weights are used for every model
    and every condition.
    """
    rows = []
    for dataset in DATASETS:
        g = df[df['dataset'] == dataset]
        # correct[i, k] = 1 if image i is classified correctly in column k = (model, condition)
        wide = g.pivot_table(index='image_id', columns=['model', 'corruption', 'severity'],
                             values='correct', aggfunc='first')
        columns = [(m, c, s) for m in MODELS for c, s in CONDITIONS]
        correct = wide[columns].to_numpy(dtype=float)              # (images, 3 models x 21 conditions)
        n_images, n_cond = len(correct), len(CONDITIONS)

        rng = np.random.default_rng(seed)
        boot_acc = np.empty((n_boot, len(columns)))
        for b in range(n_boot):
            idx = rng.integers(0, n_images, n_images)              # same draws as summary_table
            weights = np.bincount(idx, minlength=n_images)         # how often each image was drawn
            boot_acc[b] = weights @ correct / n_images
        acc = correct.mean(axis=0)

        # relative accuracy: divide each condition by the clean accuracy of the same model
        clean_cols = np.repeat(np.arange(len(MODELS)) * n_cond, n_cond)
        rel = acc / acc[clean_cols]
        boot_rel = boot_acc / boot_acc[:, clean_cols]

        acc_low, acc_high = np.percentile(boot_acc, [2.5, 97.5], axis=0)
        rel_low, rel_high = np.percentile(boot_rel, [2.5, 97.5], axis=0)
        for k, (model, corruption, severity) in enumerate(columns):
            rows.append({'dataset': dataset, 'model': model, 'corruption': corruption,
                         'severity': severity, 'acc': acc[k], 'acc_low': acc_low[k],
                         'acc_high': acc_high[k], 'rel_acc': rel[k], 'rel_acc_low': rel_low[k],
                         'rel_acc_high': rel_high[k]})
    return pd.DataFrame(rows)


# =========================================================================
# Figures
# =========================================================================
# Same names, colours and markers in every figure. The two CNNs are blues (light = classic
# recipe, dark = modern recipe), the ViT is orange: the main comparison is CNN vs ViT.
MODEL_STYLE = {
    'resnet50_tv_v1':   {'label': 'ResNet-50 V1 (CNN, classic recipe)', 'color': '#6baed6', 'marker': 'o'},
    'resnet50_timm_a1': {'label': 'ResNet-50 A1 (CNN, modern recipe)',  'color': '#08519c', 'marker': 's'},
    'deit_small':       {'label': 'DeiT-Small (ViT)',                   'color': '#e6550d', 'marker': '^'},
}
CORRUPTION_NAMES = {'gaussian_noise': 'Gaussian noise', 'defocus_blur': 'Defocus blur',
                    'brightness': 'Brightness', 'contrast': 'Contrast'}


def plot_relative_accuracy(cond, dataset, save=True):
    """2x2 figure for one dataset: relative accuracy vs severity, one panel per corruption.

    Severity 0 is the clean image (relative accuracy 100% by definition). Lines are the
    values on the real test set, bands the 95% bootstrap CIs. Same y-axis for every panel
    and every dataset, so figures can be compared directly.
    """
    import matplotlib.pyplot as plt

    d = cond[cond['dataset'] == dataset]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5), sharex=True, sharey=True)
    for ax, corruption in zip(axes.flat, CORRUPTIONS):
        for model in MODELS:
            style = MODEL_STYLE[model]
            m = d[d['model'] == model]
            # the clean point (severity 0) followed by the five severities of this corruption
            line = pd.concat([m[m['corruption'] == 'none'], m[m['corruption'] == corruption]])
            x = line['severity']
            ax.fill_between(x, 100 * line['rel_acc_low'], 100 * line['rel_acc_high'],
                            color=style['color'], alpha=0.2, linewidth=0)
            ax.plot(x, 100 * line['rel_acc'], color=style['color'], marker=style['marker'],
                    markersize=4, linewidth=1.5, label=style['label'])
        ax.axhline(100, color='grey', linewidth=0.8, linestyle='--')
        ax.set_title(CORRUPTION_NAMES[corruption], fontsize=10)
        ax.set_xticks(range(6), ['clean', '1', '2', '3', '4', '5'])
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel('Severity')
    for ax in axes[:, 0]:
        ax.set_ylabel('Relative accuracy (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f'relative_accuracy_{dataset}.pdf', bbox_inches='tight')
    return fig


def plot_c_validation(info, save=True):
    """Validation accuracy of the linear probe for every C of the grid (CIFAR-10 and Pets).

    Shows that every model went through the same C selection and that the chosen C
    (larger marker) is a real maximum inside the grid. ImageNet has no probe.
    """
    import matplotlib.pyplot as plt

    probe_datasets = [d for d in DATASETS if d != 'imagenet']
    fig, axes = plt.subplots(1, len(probe_datasets), figsize=(6.5, 2.8), sharey=False)
    for ax, dataset in zip(axes, probe_datasets):
        for model in MODELS:
            style = MODEL_STYLE[model]
            probe = info[(dataset, model)]['probe']
            c_values = [float(c) for c in probe['val_acc']]
            val_acc = [100 * a for a in probe['val_acc'].values()]
            ax.plot(c_values, val_acc, color=style['color'], marker=style['marker'],
                    markersize=4, linewidth=1.5, label=style['label'])
            best = float(probe['best_C'])
            ax.plot(best, 100 * probe['val_acc'][str(probe['best_C'])], color=style['color'],
                    marker=style['marker'], markersize=10, markeredgecolor='black')
        ax.set_xscale('log')
        ax.set_title({'cifar10': 'CIFAR-10', 'pets': 'Oxford-IIIT Pet'}[dataset], fontsize=10)
        ax.set_xlabel('C (inverse regularisation strength)')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Validation accuracy (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / 'c_validation.pdf', bbox_inches='tight')
    return fig