# 1. Problem and data

[Back to README](../README.md) · Next: [2. Data pipeline](02-data-pipeline.md)

## The problem

Pneumonia is one of the main causes of death in young children around the world. Doctors often
use a chest X-ray to find it. But reading an X-ray needs a trained expert, and one is not always
available quickly.

This project asks one simple question: **can a model look at a young child's chest X-ray and say
if it shows pneumonia?** The answer is one label, NORMAL or PNEUMONIA. Bacterial and viral
pneumonia both count as PNEUMONIA here.

I treated the model as a screening helper. Its job is to flag X-rays so a doctor looks at them
first. It does not make a diagnosis. This decided how I judged the models:

- **Recall comes first.** Recall is the share of pneumonia cases the model catches. Missing a
  case is the dangerous mistake, because a sick child is sent home.
- **Specificity comes second, but it still matters.** Specificity is the share of healthy
  children the model correctly clears. Each healthy child flagged by mistake wastes a doctor's
  time and worries a family.
- **Accuracy alone is misleading.** Most images show pneumonia. So a useless model that always
  says "pneumonia" still gets 74% accuracy on the training data and 63% on the test set.

## The dataset

| | |
|---|---|
| **Name** | Chest X-Ray Images (Pneumonia), on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| **Source study** | Kermany et al. (2018), *Cell* 172(5) |
| **Collected at** | Guangzhou Women and Children's Medical Center, Guangzhou, China |
| **Patients** | Children aged one to five |
| **Labels** | Given by two expert doctors, with a third doctor checking the test set |
| **Format** | JPEG, front view chest X-rays, greyscale, about 400 to 2,000 pixels on each side |
| **License** | CC BY 4.0 |

When you download it, the data comes in three folders:

| Folder | NORMAL | PNEUMONIA | Total |
|---|--:|--:|--:|
| train | 1,341 | 3,875 | 5,216 |
| test | 234 | 390 | 624 |
| val | 8 | 8 | 16 |
| **Total** | **1,583** | **4,273** | **5,856** |

## What I found when I looked closely

Before training any model, I studied the data carefully. I found six things that shaped the rest
of the project.

**1. The validation folder is too small to use.** You cannot learn anything reliable about a
model from 16 images. So I did not use it.

Every validation score in this project comes from cross-validation folds made from the training
folder instead. (Cross-validation means splitting the training data into parts, then training on
some parts and checking on the part left out.)

**2. Some images appear more than once.** Some are exact copies of the same file. Others are the
same X-ray saved again in a different way.

If a copy is in both the training data and the test data, the model can simply "remember" the
answer instead of working it out. The pipeline removes copies and checks that none are shared
between the training data and the test set ([details](02-data-pipeline.md#deduplication)).

**3. Many children have more than one X-ray.** The pneumonia file names include a patient number
(`person42_bacteria_17.jpeg`).

If one child's X-rays are on both the training side and the checking side of a fold, the score
shows memory, not skill. So I kept all of one patient's images inside a single fold
([details](02-data-pipeline.md#patient-grouping)).

**4. The two classes are not balanced.** About three quarters of the training images show
pneumonia. Without help, a model learns that guessing "pneumonia" is usually right.

I dealt with this in two ways. I used class weights during training, which make mistakes on the
smaller class count more. And I never judged a model on accuracy alone.

**5. The test set has a different balance from the training data.** This turned out to matter
the most. After cleaning, the training data is 73.9% pneumonia and the test set is 62.6%.

The original authors put the two sets together separately. Cross-validation only ever uses the
training data, so it cannot see this difference.

![Class balance](images/class_balance.png)

**6. All the images come from one hospital.** Every child is between one and five years old,
from one city, and was X-rayed on that hospital's machines.

So there is no evidence that a model trained here works for adults, other hospitals or other
machines. I keep every claim in this project inside those limits.

## Kept after cleaning

| | NORMAL | PNEUMONIA | Total | Pneumonia share |
|---|--:|--:|--:|--:|
| Training pool (5 folds) | 1,340 | 3,791 | 5,131 | 73.9% |
| Held-out test | 231 | 386 | 617 | 62.6% |

108 images were removed. [The pipeline page](02-data-pipeline.md#what-was-removed) explains why.
