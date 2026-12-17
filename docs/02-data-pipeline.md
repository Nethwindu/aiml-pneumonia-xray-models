# 2. Data pipeline

[Back to README](../README.md) · Previous: [1. Problem and data](01-problem-and-data.md) ·
Next: [3. Models](03-models.md)

A data pipeline is the set of steps that turns raw images into clean data a model can use. All
of these steps live in one Python package, `xray/`, instead of being spread across notebooks.
This keeps the notebooks short: they only train models.

Every model loads the same fixed copy of the data with one line, `data.load("v2")`. So all six
models see the same images, folds and labels, wherever and whenever they are trained.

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
| `discover.py` | Goes through the raw folders and records each image's label, folder and patient ID |
| `integrity.py` | Opens every file, makes a fingerprint (hash) of it, and records its size and brightness |
| `quality.py` | Removes images that are too small, the wrong shape, blank or washed out |
| `dedup.py` | Finds exact copies and near copies, and decides which copy to keep |
| `splits.py` | Puts images into cross-validation folds, keeping each patient in one fold |
| `geometry.py` | Finds the lungs, crops, and resizes to 224 × 224 without stretching |
| `variants.py` | Applies CLAHE, a method that makes contrast stronger |
| `features.py` | Calculates the numbers that the classical models use instead of the image |
| `verify.py` | Runs 11 checks on the finished data. If any check fails, the build stops |
| `build.py` | Runs all the steps above in order and records exactly how the data was made |
| `data.py`, `keras_data.py` | What the notebooks use to load data, add small random changes for training, and set class weights |
| `metrics.py`, `report.py` | Scoring, choosing the threshold, saving results and drawing charts |

Every setting (random seed, image size, every limit) is stored in one fixed settings object. The
build also saves a record of the settings and library versions it used, so it can be repeated.

## Integrity and quality

Each file is opened, checked, turned into greyscale and measured. An image was removed if its
shorter side was under 256 pixels, if its width-to-height ratio was outside 0.5 to 2.5, or if it
was almost blank, almost all white or almost flat (no detail).

## Deduplication

Deduplication means removing copies. Copies are found in two steps:

1. **Exact copies.** I made a SHA-256 hash of every file. A hash is like a fingerprint of the
   file's contents. If two files have the same hash, they are the same file.

2. **Near copies.** A perceptual hash is a short summary of what an image looks like. Two
   versions of the same X-ray, saved in different ways, get hashes that differ by only a few
   bits. Pairs that differ by 4 bits or less became candidates.

   Then each candidate was **confirmed by comparing the real pixels** of small versions of both
   images. Without this second check, X-rays of two different children that just look alike
   could be wrongly treated as the same.

If a group of copies had different labels, I removed the whole group instead of guessing which
label was right. If a group of copies was in both the training and test folders, **I kept the
test copy**. This way, cleaning never made the test set smaller without me noticing.

Between the final training data and the test set, 21 pairs looked close by hash. When the pixels
were compared, none of them was a real copy.

## Patient grouping

Many children have several X-rays. The pipeline reads a patient ID from each file name
(`person42_bacteria_17.jpeg` becomes `person42`) and a study ID for the normal images. Then
`StratifiedGroupKFold` splits the training data into five folds:

- **Grouped** means all images of one patient go into the same fold. So a model is never checked
  on a child it was trained on.
- **Stratified** means every fold has the same share of pneumonia. The worst fold is within
  0.0002 of the training data's 73.88%.

| Fold | Images | Pneumonia share | Patient groups |
|---|--:|--:|--:|
| 0 | 1,026 | 73.88% | 565 |
| 1 | 1,027 | 73.90% | 567 |
| 2 | 1,026 | 73.88% | 566 |
| 3 | 1,026 | 73.88% | 567 |
| 4 | 1,026 | 73.88% | 567 |
| Held-out test | 617 | 62.56% | 426 |

The training data has 2,832 patient groups, and no group is split across two folds.

**One thing I could not check.** Inside the training data, patients are kept apart. But 169
patient numbers appear in both the training data and the test set. They cover 315 of the 386
pneumonia test images.

The evidence says these are different children who happen to have the same number. It looks like
the original authors numbered patients separately in each folder.

For example, `person1` in the test folder has seven viral pneumonia images numbered 6 to 13. But
`person1` in the training folder has two bacterial images numbered 1 and 2.

Still, the dataset has no list that links patients across folders, so I cannot prove there is no
overlap. My only claim is that no patient group is split across folds inside the training data.

## Preprocessing

Preprocessing means preparing each image before a model sees it. Each image is first made square
by adding black borders, and then resized to 224 × 224. Adding borders first means a tall X-ray
keeps its shape instead of being squashed.

Two versions of every image are saved: the full film (the whole X-ray) and a lung crop.

**The lung crop.** The lung finder blurs the image, looks for the dark lung areas in the centre,
cleans up the result, and takes the two biggest areas as the lungs.

If it cannot find two usable areas, or the box it finds is too small or too narrow, it falls
back to a simple crop of the middle 80% of the image.

| Detected lung boxes | Fallback centre crops |
|---|---|
| ![Lung boxes](images/lung_boxes.png) | ![Fallbacks](images/lung_fallbacks.png) |

**The fallback was used for 70.2% of images.** So for most images, the "lung crop" is really a
centre crop. I do not claim it isolates the lungs. Mostly, it just cuts off the edges.

**CLAHE** (contrast-limited adaptive histogram equalisation) makes contrast stronger in each
small square of an 8 × 8 grid. It has a limit, so it does not make noise stronger too. On an
X-ray, it makes faint lung texture easier to see in both the bright and the dark parts.

![Preprocessing views](images/preprocessing_views.png)

## Features for the classical models

The deep learning models read the pixels directly. The classical models need a list of numbers
that describe the image. These numbers are called features.

I made three kinds. Each was made from the full film and from the lung crop, with and without
CLAHE:

| Family | What it measures | Size |
|---|---|---|
| `pixels` | The image made smaller (64 × 64), as plain brightness values | 4,096 values |
| `hog` | Histogram of oriented gradients: which direction the edges point across the image | 1,764 values |
| `texture` | Brightness statistics, local binary patterns and grey-level co-occurrence measures. Together they describe how smooth or rough the surface looks | 56 values |

## Verification

The build checks itself and stops if any check fails. All 11 checks passed on the final data:

| Check | Result |
|---|---|
| Every file accounted for | 5,748 kept + 108 removed = 5,856 found |
| Every kept image has a fold | 617 test, 5,131 training |
| No exact copy shared by test and training | 0 shared hashes |
| No near copy shared by test and training | 0 confirmed out of 21 close pairs |
| No patient group split across two folds | 0 |
| Folds keep the class balance | worst fold within 0.0002 |
| Five folds present | yes |
| Full-film image store size | 5,748 × 224 × 224 |
| Full-film store has no blank images | 0 blank |
| Lung-crop image store size | 5,748 × 224 × 224 |
| Lung-crop store has no blank images | 0 blank |

## What was removed

| Reason | Images |
|---|--:|
| Shorter side under 256 pixels | 58 |
| Exact copy of another image | 32 |
| From the 16-image validation folder, not used | 16 |
| Width-to-height ratio out of range | 2 |
| **Total** | **108** |

85 of these came from the training folder, 16 from the validation folder and 7 from the test
folder.
