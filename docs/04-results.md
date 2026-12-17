# 4. Results

[Back to README](../README.md) · Previous: [3. Models](03-models.md) ·
Next: [5. Findings and limitations](05-findings-and-limitations.md)

Every number on this page comes from the saved result records in
[`results/outputs/`](../results/outputs). The side-by-side tables and charts are produced by
[`notebooks/model_comparison.ipynb`](../notebooks/model_comparison.ipynb).

Two thresholds appear throughout:

- **0.50**, the default cut-off. No model actually uses it, but it makes models directly
  comparable.
- **Calibrated**, the cut-off each model chose from its own cross-validation scores. This is
  the operating point each model would actually be used at.

Each table says which one it uses.

## Cross-validation (5 folds, threshold 0.50)

Mean across the five patient-grouped folds of the training pool.

| Model | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|--:|--:|--:|--:|--:|
| EfficientNetB0 | 0.976 | 0.984 | 0.953 | 0.984 | 0.997 |
| DenseNet121 | 0.970 | 0.967 | 0.979 | 0.979 | 0.997 |
| SVM (RBF) | 0.970 | 0.978 | 0.946 | 0.979 | 0.995 |
| Logistic regression | 0.953 | 0.956 | 0.944 | 0.968 | 0.987 |
| Random forest | 0.930 | 0.958 | 0.849 | 0.953 | 0.975 |
| Custom CNN | 0.893 | 0.868 | 0.966 | 0.915 | 0.994 |
| *Always says pneumonia* | *0.739* | *1.000* | *0.000* | *0.850* | *0.500* |

On this evidence, every model looks excellent. Most of them clear 95% of healthy children.

## Held-out test (617 images, calibrated threshold)

| Model | Threshold | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|--:|--:|--:|--:|--:|--:|
| EfficientNetB0 | 0.763 | 0.859 | 0.995 | 0.632 | **0.898** | 0.966 |
| DenseNet121 | 0.534 | 0.859 | 0.992 | 0.636 | **0.898** | 0.966 |
| SVM (RBF) | 0.701 | 0.815 | 0.990 | 0.524 | 0.870 | 0.935 |
| Logistic regression | 0.558 | 0.815 | 0.979 | 0.541 | 0.869 | 0.933 |
| Random forest | 0.783 | 0.820 | 0.886 | **0.710** | 0.860 | 0.893 |
| Custom CNN | 0.311 | 0.796 | 0.997 | 0.459 | 0.859 | 0.940 |
| *Always says pneumonia* | | *0.626* | *1.000* | *0.000* | *0.770* | *0.500* |

![Confusion matrices for all six models](images/confusion_grid.png)

The pattern is the same in every matrix. The bottom-left cell (pneumonia missed) is tiny for
five of the six models. The top-right cell (healthy children flagged) is large for all of them.

## Cross-validation against the test set (both at 0.50)

| Model | CV F1 | Test F1 | F1 drop | CV specificity | Test specificity | Specificity drop |
|---|--:|--:|--:|--:|--:|--:|
| EfficientNetB0 | 0.984 | 0.884 | 0.100 | 0.953 | 0.571 | 0.382 |
| DenseNet121 | 0.979 | 0.896 | 0.083 | 0.979 | 0.628 | 0.351 |
| SVM (RBF) | 0.979 | 0.858 | 0.121 | 0.946 | 0.459 | 0.487 |
| Logistic regression | 0.968 | 0.868 | 0.100 | 0.944 | 0.524 | 0.420 |
| Random forest | 0.953 | 0.859 | 0.094 | 0.849 | 0.498 | 0.351 |
| Custom CNN | 0.915 | 0.882 | 0.032 | 0.966 | 0.571 | 0.395 |
| **Mean** | | | **0.088** | | | **0.398** |

Recall did not fall at all. On average it went up by 0.038 between cross-validation and test.

![Cross-validation against held-out test](images/cv_vs_test.png)

## How well each model ranks cases

ROC-AUC measures how well a model ranks sick above healthy, regardless of where the threshold
sits. It stayed high on the test set, between 0.893 and 0.966.

![ROC curves for all six models](images/roc_all_models.png)

## The top two: a statistical tie

EfficientNetB0 and DenseNet121 finished 0.0002 apart on test F1. To see whether either is
really better, I compared them on the same 617 films, at their calibrated thresholds:

| | Films |
|---|--:|
| Both right | 519 |
| EfficientNetB0 right, DenseNet121 wrong | 11 |
| DenseNet121 right, EfficientNetB0 wrong | 11 |
| Both wrong | 76 |

McNemar's test only looks at the films where the two disagree. Here that is an exact 11 and 11
split, so p = 1.00. There is no evidence that either model is better, and I report them as joint
best.

## Do the models fail on the same films?

Counting how many of the six get each test film wrong, at each model's calibrated threshold:

| Models wrong | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Films | 410 | 68 | 33 | 21 | 17 | 34 | 34 |

410 films are right for every model and 34 are wrong for every model. Those 34 are hard
examples rather than a weakness of one model.

The correlation between the models' test scores tells the same story from another angle:

| | DenseNet121 | EfficientNetB0 | Custom CNN | SVM | Logistic reg. | Random forest |
|---|--:|--:|--:|--:|--:|--:|
| **DenseNet121** | 1 | 0.92 | 0.87 | 0.83 | 0.80 | 0.72 |
| **EfficientNetB0** | 0.92 | 1 | 0.85 | 0.86 | 0.75 | 0.70 |
| **Custom CNN** | 0.87 | 0.85 | 1 | 0.81 | 0.82 | 0.68 |
| **SVM** | 0.83 | 0.86 | 0.81 | 1 | 0.77 | 0.70 |
| **Logistic reg.** | 0.80 | 0.75 | 0.82 | 0.77 | 1 | 0.63 |
| **Random forest** | 0.72 | 0.70 | 0.68 | 0.70 | 0.63 | 1 |

The two pretrained networks agree most closely (0.92). The random forest is the odd one out:
0.63 to 0.72 against everything else. It is also the only model trained on texture features.

## The random forest's trade-off

The random forest has one of the lowest F1 scores and the lowest ROC-AUC, but the **best
specificity** (0.710) and the
fewest false alarms: 67 healthy children flagged, against 84 for DenseNet121. It pays for that
with 44 missed pneumonia cases, against DenseNet121's 3. For a screening tool, where a missed
case is the worse mistake, that's the wrong way round. That's why I rank on recall and F1, not
on specificity alone.
