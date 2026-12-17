# 1. Problem and data

[Back to README](../README.md) · Next: [2. Data pipeline](02-data-pipeline.md)

## The problem

Pneumonia is one of the leading causes of death in young children worldwide. A chest X-ray is
one of the main ways it gets diagnosed, but reading one takes a trained eye, and that isn't
always available quickly.

The question this project asks is narrow on purpose: **given a chest X-ray of a young child, can
a model say whether it shows pneumonia?** The answer is a label, NORMAL or PNEUMONIA, and
nothing else. Bacterial and viral pneumonia are both just PNEUMONIA here.

I treated this as a screening aid, the kind of tool that flags X-rays for a clinician to look at
first. It is not a diagnosis. That framing shaped how I judged the models:

- **Recall comes first.** Recall is the share of pneumonia cases the model catches. A missed
  case is the dangerous mistake, because a sick child goes home.
- **Specificity comes second, and it still matters.** Specificity is the share of healthy
  children the model correctly clears. Every healthy child flagged by mistake costs a
  clinician's time and worries a family.
- **Accuracy on its own is misleading.** Most of the images show pneumonia, so a model that
  answers "pneumonia" every time scores 74% accuracy on the training data and 63% on the test
  set while being useless.

## The dataset

| | |
|---|---|
| **Name** | Chest X-Ray Images (Pneumonia), on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| **Source study** | Kermany et al. (2018), *Cell* 172(5) |
| **Collected at** | Guangzhou Women and Children's Medical Center, Guangzhou, China |
| **Patients** | Children aged one to five |
| **Labels** | Graded by two expert physicians, with a third checking the evaluation set |
| **Format** | JPEG, front-on chest X-rays, greyscale, from about 400 to 2,000 pixels on a side |
| **License** | CC BY 4.0 |

As downloaded, the data comes in three folders:

| Folder | NORMAL | PNEUMONIA | Total |
|---|--:|--:|--:|
| train | 1,341 | 3,875 | 5,216 |
| test | 234 | 390 | 624 |
| val | 8 | 8 | 16 |
| **Total** | **1,583** | **4,273** | **5,856** |

## What I found when I looked closely

Before training anything, I went through the data properly. Six things shaped the rest of the
project.

**1. The validation folder is too small to use.** Sixteen images can't tell you anything
reliable about a model. I discarded it, and every validation score in this project comes from
cross-validation folds cut out of the training folder instead.

**2. Some images appear more than once.** Some are byte-for-byte copies, and others are the
same X-ray saved again. A duplicate that lands on both sides of a train and test split lets a
model "recognise" an answer instead of working it out. The pipeline removes duplicates and
checks that none cross between the training pool and the test set
([details](02-data-pipeline.md#deduplication)).

**3. Many children have more than one X-ray.** The pneumonia filenames carry a patient number
(`person42_bacteria_17.jpeg`). If one child's X-rays end up in both the training and
validation parts of a fold, the validation score measures memory, not skill. Every patient's
images are kept inside a single fold ([details](02-data-pipeline.md#patient-grouping)).

**4. The classes are unbalanced.** About three quarters of the training images show pneumonia.
Left alone, a model learns that guessing "pneumonia" is usually right. I handled this with
class weights during training and by never judging a model on accuracy alone.

**5. The test set is balanced differently from the training data.** This turned out to matter
most. After cleaning, the training pool is 73.9% pneumonia and the test set is 62.6%. The
original authors assembled the two sets separately. Cross-validation only ever resamples the
training pool, so it cannot see this difference.

![Class balance](images/class_balance.png)

**6. All the images come from one hospital.** Every child is aged one to five, from one city,
X-rayed on that hospital's equipment. A model trained here has no evidence behind it for
adults, other hospitals or other scanners. I keep every claim in this project within that
scope.

## Kept after cleaning

| | NORMAL | PNEUMONIA | Total | Pneumonia share |
|---|--:|--:|--:|--:|
| Training pool (5 folds) | 1,340 | 3,791 | 5,131 | 73.9% |
| Held-out test | 231 | 386 | 617 | 62.6% |

108 images were removed. [The pipeline page](02-data-pipeline.md#what-was-removed) explains why.
