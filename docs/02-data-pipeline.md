# 2. Data pipeline

[Back to README](../README.md) · Previous: [1. Problem and data](01-problem-and-data.md) ·
Next: [3. Models](03-models.md)

All the data handling lives in one Python package, `xray/`, not scattered across notebooks.
The notebooks stay short and only do modelling. Every model reads the same frozen build of the
data through one call, `data.load("v2")`, so all six models see identical images, folds and
labels, whenever and wherever they are trained.

```
raw images ──► discover ──► integrity ──► quality filter ──► deduplicate
                                                                  │
   verify ◄── features ◄── CLAHE / resize ◄── lung crop ◄── patient-grouped folds
     │
     ▼
 frozen build v2: manifest, two image stores, eight feature sets, provenance record
```

| Module | What it does |
|---|---|
| `discover.py` | Walks the raw folders and records each image's label, split and patient ID |
| `integrity.py` | Opens every file, hashes it and records its size and brightness |
| `quality.py` | Drops images that are too small, badly shaped, blank or washed out |
| `dedup.py` | Finds exact and near-duplicate images and decides which copy to keep |
| `splits.py` | Assigns the patient-grouped cross-validation folds |
| `geometry.py` | Finds the lungs, crops, and resizes to 224 × 224 without stretching |
| `variants.py` | Applies CLAHE contrast enhancement |
| `features.py` | Computes the hand-built features for the classical models |
| `verify.py` | Runs 11 checks on the finished build. Any failure stops the build |
| `build.py` | Runs the steps above in order and records exactly how the build was made |
| `data.py`, `keras_data.py` | What the notebooks use to load data, augment it and weight the classes |
| `metrics.py`, `report.py` | Evaluation, threshold choice, saved result records and plots |

Every setting (seed, image size, every threshold) lives in one frozen config object, and the
build writes a provenance record with the settings and library versions it used.

## Integrity and quality

Each file is opened, checked, converted to greyscale and measured. Images were dropped if the
shorter side was under 256 pixels, the aspect ratio was outside 0.5 to 2.5, or the image was
almost blank, almost white or almost flat.

## Deduplication

Duplicates are found in two stages:

1. **Exact copies.** I compared a SHA-256 hash of every file's bytes. Identical bytes means an
   identical file.
2. **Near copies.** A perceptual hash summarises what an image looks like. Two versions of the
   same X-ray, saved differently, get hashes that differ by only a few bits. Pairs within 4 bits
   were treated as candidates, and each candidate was **confirmed by comparing the actual pixels**
   of small thumbnails. Without that second step, two different children's X-rays that happen
   to look alike could be wrongly merged.

If a group of duplicates had conflicting labels, the whole group was dropped rather than
guessing. If a duplicate group spanned the training and test folders, **the test copy was kept**,
so cleaning never quietly thinned the test set.

Between the final training pool and the test set, 21 pairs looked close by hash, and none of
them was confirmed when the pixels were compared.

## Patient grouping

Many children have several X-rays. The pipeline reads a patient ID from each filename
(`person42_bacteria_17.jpeg` becomes `person42`) and a study ID for the normal images. Then
`StratifiedGroupKFold` splits the training pool into five folds:

- **Grouped** means every image of one patient goes into the same fold, so a model is never
  validated on a child it was trained on.
- **Stratified** means every fold keeps the same pneumonia share. The worst fold is within
  0.0002 of the pool's 73.88%.

| Fold | Images | Pneumonia share | Patient groups |
|---|--:|--:|--:|
| 0 | 1,026 | 73.88% | 565 |
| 1 | 1,027 | 73.90% | 567 |
| 2 | 1,026 | 73.88% | 566 |
| 3 | 1,026 | 73.88% | 567 |
| 4 | 1,026 | 73.88% | 567 |
| Held-out test | 617 | 62.56% | 426 |

The training pool holds 2,832 patient groups, and no group spans two folds.

**One thing I couldn't check.** Within the training pool, patients are kept apart. Between the
pool and the test set, 169 patient numbers appear on both sides, covering 315 of the 386
pneumonia test images. The evidence says these are different children who happen to share a
number. The original authors seem to have numbered patients separately in each folder. For
example, `person1` in the test folder has seven viral pneumonia images numbered 6 to 13, while
`person1` in the training folder has two bacterial images numbered 1 and 2. But the dataset
ships no key linking patients across folders, so I can't prove there is no overlap. All I claim
is that no patient group spans folds within the training pool.

## Preprocessing

Each image is made square by padding with black and then resized to 224 × 224. Padding first
means a tall X-ray keeps its proportions instead of being squashed. Two versions of every image
are stored: the full film and a lung crop.

**The lung crop.** The detector blurs the image, thresholds the centre for the dark lung fields,
cleans the result, and takes the two largest regions as the lungs. If it can't find two usable
regions, or the box comes out too small or too narrow, it falls back to a plain crop of the
central 80% of the image.

| Detected lung boxes | Fallback centre crops |
|---|---|
| ![Lung boxes](images/lung_boxes.png) | ![Fallbacks](images/lung_fallbacks.png) |

**The fallback fired for 70.2% of images.** So for most images the "lung crop" is really a
centre crop. I don't claim it isolates the lungs; it mostly trims the borders.

**CLAHE** (contrast-limited adaptive histogram equalisation) boosts contrast inside each tile of
an 8 × 8 grid, with a limit so noise isn't amplified. On an X-ray it brings out faint lung
texture in both the bright and the dark parts of the film.

![Preprocessing views](images/preprocessing_views.png)

## Features for the classical models

The deep models read pixels directly. The classical models need numbers describing the image,
and three families were computed, each from the full film and the lung crop, with and without
CLAHE:

| Family | What it captures | Size |
|---|---|---|
| `pixels` | The image shrunk to 64 × 64, as raw brightness values | 4,096 values |
| `hog` | Histogram of oriented gradients: the direction of edges across the image | 1,764 values |
| `texture` | Brightness statistics, local binary patterns and grey-level co-occurrence measures, which together describe surface texture | 56 values |

## Verification

The build checks itself and stops if any check fails. All 11 passed on the final build:

| Check | Result |
|---|---|
| Every file accounted for | 5,748 kept + 108 dropped = 5,856 found |
| Every kept image has a fold | 617 test, 5,131 pool |
| No exact duplicate between test and pool | 0 shared hashes |
| No near-duplicate between test and pool | 0 confirmed out of 21 close pairs |
| No patient group spans two folds | 0 |
| Folds keep the class balance | worst fold within 0.0002 |
| Five folds present | yes |
| Full-film store shape | 5,748 × 224 × 224 |
| Full-film store has no blank images | 0 blank |
| Lung-crop store shape | 5,748 × 224 × 224 |
| Lung-crop store has no blank images | 0 blank |

## What was removed

| Reason | Images |
|---|--:|
| Smaller than 256 pixels on the short side | 58 |
| Exact duplicate of another image | 32 |
| From the 16-image validation folder, discarded | 16 |
| Aspect ratio out of range | 2 |
| **Total** | **108** |

85 of these came from the training folder, 16 from the validation folder and 7 from the test
folder.
