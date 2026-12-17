# Pneumonia in Children's Chest X-Rays: Six AI Models Compared

![Eight held-out test X-rays with DenseNet121's score on each](docs/images/hero.png)

I built a data pipeline and trained six machine learning models to tell a normal chest X-ray
from one showing pneumonia, using 5,856 X-rays of children aged one to five. The models range
from logistic regression to fine-tuned DenseNet121 and EfficientNetB0 networks. All six were
trained on exactly the same cleaned data and evaluated the same way, so the comparison is fair.

The most useful result was not which model won. It was finding out how far cross-validation
overstated every one of them, and where that gap came from.

![Cross-validation against held-out test](docs/images/cv_vs_test.png)

*Every model scores lower on the held-out test set than in cross-validation (left). The loss is
almost all in specificity, the ability to clear a healthy child (right). Threshold 0.50.*

> This is a research project, not a medical device. None of these models has been clinically
> tested, and none should be used to make decisions about real patients.

## At a glance

| | |
|---|---|
| **Task** | Binary image classification: NORMAL or PNEUMONIA |
| **Data** | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), Kermany et al. (2018). 5,748 images kept after cleaning |
| **Split** | 5,131 images for 5-fold cross-validation, grouped by patient. 617 held out for the final test |
| **Models** | DenseNet121, EfficientNetB0, a custom CNN, SVM (RBF kernel), logistic regression, random forest |
| **Variations trained** | 27 in total: preprocessing and hyperparameter variations across the six models |
| **Best test result** | DenseNet121 and EfficientNetB0, joint best: F1 0.898, recall 0.99, ROC-AUC 0.966 |
| **Main finding** | Cross-validation overstated performance. Mean specificity fell by 0.40 on the test set while recall held |

## What I did

**Built a data pipeline that checks itself.** The raw dataset has duplicate images, an unusable
16-image validation split, and several images from the same patient. I wrote a Python package
(`xray/`) to handle all of that:
- It finds exact and near-duplicate images, confirming near-duplicates pixel by pixel.
- It keeps every patient's images inside a single cross-validation fold.
- It produces a frozen, versioned build of the data.
- It refuses to finish unless 11 verification checks pass. All 11 passed on the final build.

**Trained six different kinds of model on the same data.** Three work on the image directly
(two pretrained networks fine-tuned for this task, and a CNN trained from scratch). Three are
classical models that work on hand-built features: pixel values, edge directions (HOG) or
texture measures. Each model was tried in four or five variations, changing the preprocessing
(full film or lung crop, with or without contrast enhancement) or the training settings.

**Evaluated the models honestly.**
- I picked each model's best variation by a rule fixed before looking at test results.
- The decision threshold came from cross-validation scores only.
- I scored the held-out test set at both the default threshold and the calibrated one.
- I used a paired statistical test (McNemar's) before calling any model better than another.

**Looked inside the models.** I used occlusion maps for the deep models, a weight map for
logistic regression, and feature importance for the random forest.

![Occlusion maps for DenseNet121](docs/images/densenet121_occlusion.png)

*Occlusion maps on test films: I covered one patch of the film at a time and measured how much
DenseNet121's pneumonia score fell. Red marks the patches where it fell most, blue the least.
Each map is scaled on its own, so colours compare patches within a film, not across films.*

## Results

Held-out test set (617 images), each model at the threshold it chose from its own
cross-validation scores:

| Model | Input | F1 | Recall | Specificity | Accuracy | ROC-AUC |
|---|---|--:|--:|--:|--:|--:|
| EfficientNetB0 | full film, CLAHE | **0.898** | 0.995 | 0.632 | 0.859 | 0.966 |
| DenseNet121 | full film, CLAHE | **0.898** | 0.992 | 0.636 | 0.859 | 0.966 |
| SVM (RBF) | HOG features | 0.870 | 0.990 | 0.524 | 0.815 | 0.935 |
| Logistic regression | pixels, CLAHE | 0.869 | 0.979 | 0.541 | 0.815 | 0.933 |
| Random forest | texture features | 0.860 | 0.886 | **0.710** | 0.820 | 0.893 |
| Custom CNN | full film, CLAHE | 0.859 | 0.997 | 0.459 | 0.796 | 0.940 |
| *Always says pneumonia* | | *0.770* | *1.000* | *0.000* | *0.626* | *0.500* |

**The top two are a tie.** EfficientNetB0 and DenseNet121 differ by 0.0002 in F1. Out of 617
films, they disagree on 22, and each is right on exactly 11 of those. McNemar's test gives
p = 1.00, so neither one is better.

![Recall and specificity per model](docs/images/recall_vs_specificity.png)

Every model catches almost every pneumonia case. Where they differ, and where they all
struggle, is clearing healthy children. A model that flags a third of healthy X-rays would send
a lot of children for review they didn't need.

## What I learned

1. **Cross-validation can't see a shift it never samples.** The training pool is 73.9%
   pneumonia; the test set is 62.6%. The original authors assembled the two sets separately.
   Cross-validation only reshuffles the training pool, so it had no way to warn me. Across the
   six models, F1 fell by 0.088 on average and specificity by 0.398, while recall went up.
2. **The threshold matters as much as the model.** Test ROC-AUC stayed between 0.893 and 0.966,
   so the models still ranked sick above healthy. What broke was where to draw the line.
   Calibrating the threshold for each place a model is used looks like a better fix than
   retraining.
3. **Model rankings depend on the threshold.** At a fixed 0.50 threshold, cross-validation and
   test rankings barely agree (Spearman 0.14). At each model's calibrated threshold they agree
   closely (0.94). So I don't claim that cross-validation got the order wrong; it got the size
   of the numbers wrong.
4. **Different models fail differently.** The random forest, the only model trained on texture
   features, has the most independent errors and the best specificity. Pairing it with a
   pixel-based model would likely help more than adding another pixel-based model.

The full reasoning, with the figures, is in [Findings and limitations](docs/05-findings-and-limitations.md).

## Limitations

- **One hospital, one age group.** All the images come from one hospital in Guangzhou and show
  children aged one to five. Nothing here says how the models would do on adults, other scanners
  or other hospitals.
- **The "lung crop" is mostly a centre crop.** The lung detector fell back to a plain centre
  crop for 70.2% of images, so I don't claim it isolates the lungs.
- **Patient identity across sets can't be fully checked.** Patients are kept apart within
  cross-validation. Between the training pool and the test set, the dataset gives no way to
  link patients, so absence of overlap can't be proven. See
  [the data pipeline notes](docs/02-data-pipeline.md#patient-grouping).
- **The test set was used more than once during development.** An earlier round of runs scored
  it before the final training recipe was set, so treat the test numbers as slightly optimistic.

## Documentation

| Page | What it covers |
|---|---|
| [1. Problem and data](docs/01-problem-and-data.md) | The task, the dataset, and what I found when I looked closely at it |
| [2. Data pipeline](docs/02-data-pipeline.md) | Cleaning, deduplication, patient grouping, preprocessing and verification |
| [3. Models](docs/03-models.md) | The six models, the 27 variations, and how each was tuned |
| [4. Results](docs/04-results.md) | Every result, per model and side by side |
| [5. Findings and limitations](docs/05-findings-and-limitations.md) | What the results mean and where they stop |

## Repository layout

```
xray/                 the data pipeline and evaluation package
notebooks/            one notebook per model, plus the six-model comparison
results/outputs/
  models/<model>/     saved result records, test scores and figures for each model
  comparison/         the side-by-side tables and charts
docs/                 the documentation above, and its images
```

The X-ray images aren't stored here. They come from the public Kaggle dataset linked above.
Trained model files are attached to the repository's releases.

## Built with

Python, TensorFlow/Keras, scikit-learn, OpenCV, scikit-image, NumPy, pandas, SciPy and
matplotlib. The deep learning models were trained on Kaggle notebooks with an NVIDIA T4 GPU.

## Credits

With help from Terran Lansakara.

Data: Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and
Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.e9.
https://doi.org/10.1016/j.cell.2018.02.010. Kaggle redistribution by Paul Mooney, licensed
CC BY 4.0.

## License

Code is released under the [MIT License](LICENSE). The X-ray images belong to their original
authors and are covered by CC BY 4.0.
