# 4. Results

[Back to README](../README.md) · Previous: [3. Models](03-models.md) ·
Next: [5. Findings and limitations](05-findings-and-limitations.md)

Every number on this page comes from the saved result files in
[`results/outputs/`](../results/outputs). The side-by-side tables and charts are made by
[`notebooks/model_comparison.ipynb`](../notebooks/model_comparison.ipynb).

Two thresholds are used on this page. A threshold is the score where a model switches its answer
from "normal" to "pneumonia".

- **0.50** is the default threshold. No model really uses it, but it lets us compare the models
  directly.
- **Calibrated** is the threshold each model chose from its own cross-validation scores. This is
  the threshold each model would really be used with.

Each table says which one it uses.

## Cross-validation (5 folds, threshold 0.50)

The average over the five patient-grouped folds of the training data.

| Model | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|--:|--:|--:|--:|--:|
| EfficientNetB0 | 0.976 | 0.984 | 0.953 | 0.984 | 0.997 |
| DenseNet121 | 0.970 | 0.967 | 0.979 | 0.979 | 0.997 |
| SVM (RBF) | 0.970 | 0.978 | 0.946 | 0.979 | 0.995 |
| Logistic regression | 0.953 | 0.956 | 0.944 | 0.968 | 0.987 |
| Random forest | 0.930 | 0.958 | 0.849 | 0.953 | 0.975 |
| Custom CNN | 0.893 | 0.868 | 0.966 | 0.915 | 0.994 |
| *Always says pneumonia* | *0.739* | *1.000* | *0.000* | *0.850* | *0.500* |

From these numbers alone, every model looks excellent. Most of them clear 95% of healthy
children.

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

A confusion matrix is a small table that counts right and wrong answers of each kind:

![Confusion matrices for all six models](images/confusion_grid.png)

Every matrix shows the same pattern. The bottom-left box (pneumonia missed) is very small for
five of the six models. The top-right box (healthy children wrongly flagged) is large for all of
them.

## Cross-validation compared with the test set (both at 0.50)

| Model | CV F1 | Test F1 | F1 drop | CV specificity | Test specificity | Specificity drop |
|---|--:|--:|--:|--:|--:|--:|
| EfficientNetB0 | 0.984 | 0.884 | 0.100 | 0.953 | 0.571 | 0.382 |
| DenseNet121 | 0.979 | 0.896 | 0.083 | 0.979 | 0.628 | 0.351 |
| SVM (RBF) | 0.979 | 0.858 | 0.121 | 0.946 | 0.459 | 0.487 |
| Logistic regression | 0.968 | 0.868 | 0.100 | 0.944 | 0.524 | 0.420 |
| Random forest | 0.953 | 0.859 | 0.094 | 0.849 | 0.498 | 0.351 |
| Custom CNN | 0.915 | 0.882 | 0.032 | 0.966 | 0.571 | 0.395 |
| **Mean** | | | **0.088** | | | **0.398** |

Recall did not go down at all. On average, it went up by 0.038 from cross-validation to the test
set.

![Cross-validation against held-out test](images/cv_vs_test.png)

## How well each model ranks cases

ROC-AUC measures how well a model ranks sick children above healthy ones, whatever the threshold
is. It stayed high on the test set, between 0.893 and 0.966.

![ROC curves for all six models](images/roc_all_models.png)

## The top two: a statistical tie

EfficientNetB0 and DenseNet121 finished only 0.0002 apart on test F1. To see if either one is
really better, I compared them on the same 617 X-rays, each at its calibrated threshold:

| | X-rays |
|---|--:|
| Both right | 519 |
| EfficientNetB0 right, DenseNet121 wrong | 11 |
| DenseNet121 right, EfficientNetB0 wrong | 11 |
| Both wrong | 76 |

McNemar's test looks only at the X-rays where the two models disagree. Here that is exactly 11
and 11, so p = 1.00. There is no evidence that either model is better, so I report them as joint
best.

## Do the models fail on the same X-rays?

For each test X-ray, I counted how many of the six models got it wrong, each at its calibrated
threshold:

| Models wrong | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|--:|--:|--:|--:|--:|--:|--:|
| X-rays | 410 | 68 | 33 | 21 | 17 | 34 | 34 |

410 X-rays are right for every model, and 34 are wrong for every model. Those 34 are hard cases,
not the weakness of one model.

The correlation between the models' test scores shows the same thing in another way. A
correlation near 1 means two models give very similar scores:

| | DenseNet121 | EfficientNetB0 | Custom CNN | SVM | Logistic reg. | Random forest |
|---|--:|--:|--:|--:|--:|--:|
| **DenseNet121** | 1 | 0.92 | 0.87 | 0.83 | 0.80 | 0.72 |
| **EfficientNetB0** | 0.92 | 1 | 0.85 | 0.86 | 0.75 | 0.70 |
| **Custom CNN** | 0.87 | 0.85 | 1 | 0.81 | 0.82 | 0.68 |
| **SVM** | 0.83 | 0.86 | 0.81 | 1 | 0.77 | 0.70 |
| **Logistic reg.** | 0.80 | 0.75 | 0.82 | 0.77 | 1 | 0.63 |
| **Random forest** | 0.72 | 0.70 | 0.68 | 0.70 | 0.63 | 1 |

The two pretrained networks agree the most (0.92). The random forest is the most different: only
0.63 to 0.72 with every other model. It is also the only model trained on texture features.

## The random forest's trade-off

The random forest has one of the lowest F1 scores and the lowest ROC-AUC. But it has the **best
specificity** (0.710) and the fewest false alarms: 67 healthy children flagged, compared with 84
for DenseNet121. The cost is 44 missed pneumonia cases, compared with only 3 for DenseNet121.

For a screening tool, a missed case is the worse mistake, so this trade-off goes the wrong way.
That is why I rank the models on recall and F1, not on specificity alone.
