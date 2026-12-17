# Pneumonia in Children's Chest X-Rays: Six AI Models Compared

![Eight held-out test X-rays with DenseNet121's score on each](docs/images/hero.png)

I trained six machine learning models to look at a child's chest X-ray and say if it shows
pneumonia. I used 5,856 X-rays of children aged one to five.

The models go from simple (logistic regression) to advanced (DenseNet121 and EfficientNetB0, two
well-known deep learning networks). All six used exactly the same cleaned data and were tested
the same way, so the comparison is fair.

The most useful result was not which model won. It was this: every model looked much better
during training checks than it really was on new X-rays. I found out how big that gap was and
why it happened.

![Cross-validation against held-out test](docs/images/cv_vs_test.png)

*Every model scores lower on the test set (new X-rays) than in cross-validation (the checks
during training), shown on the left. Almost all of the loss is in specificity: how often the
model correctly says a healthy child is healthy (right). Threshold 0.50.*

> This is a research project, not a medical device. None of these models has been tested in a
> clinic. Do not use them to make decisions about real patients.

## At a glance

| | |
|---|---|
| **Task** | Look at an X-ray and give one label: NORMAL or PNEUMONIA |
| **Data** | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), Kermany et al. (2018). 5,748 images kept after cleaning |
| **Split** | 5,131 images for training and checking (5-fold cross-validation, grouped by patient). 617 kept aside for the final test |
| **Models** | DenseNet121, EfficientNetB0, a custom CNN, SVM (RBF kernel), logistic regression, random forest |
| **Versions trained** | 27 in total, with different image preparation and settings for each model |
| **Best test result** | DenseNet121 and EfficientNetB0, joint best: F1 0.898, recall 0.99, ROC-AUC 0.966 |
| **Main finding** | Cross-validation made every model look better than it was. On the test set, specificity fell by 0.40 on average, but recall stayed high |

**Quick meaning of the scores:**
- **Recall:** out of all children with pneumonia, how many the model caught.
- **Specificity:** out of all healthy children, how many the model correctly cleared.
- **F1:** one score that balances catching pneumonia against false alarms.
- **ROC-AUC:** how well the model ranks sick children above healthy ones (1.0 is perfect, 0.5 is
  guessing).

## What I did

**Built a data pipeline that checks its own work.** The raw dataset has problems: repeated
images, a validation folder with only 16 images, and many patients with more than one X-ray. I
wrote a Python package (`xray/`) to fix this:
- It finds exact copies and near copies of images. It confirms near copies by comparing the
  pixels.
- It keeps all X-rays of one patient together in the same group (fold).
- It saves a fixed, versioned copy of the cleaned data, so every model uses the same data.
- It runs 11 checks and stops if any check fails. All 11 passed on the final data.

**Trained six different kinds of model on the same data.**
- Three models look at the image directly: two networks that were already trained on everyday
  photos and then adjusted for X-rays, and one network (CNN) I built and trained from zero.
- Three are classical models. They do not look at the image itself. They look at numbers taken
  from it: pixel brightness, edge directions (HOG) or texture measures.
- I tried each model in four or five versions. Each version changed how the image was prepared
  (whole X-ray or lung area, with or without extra contrast) or how the model was trained.

**Tested the models fairly.**
- I set the rule for picking each model's best version before I looked at any test results.
- Each model's decision threshold (the score where it switches from "normal" to "pneumonia")
  came only from the training checks, not from the test set.
- I scored the test set at the default threshold and at each model's own threshold.
- Before saying one model is better than another, I used a statistical test (McNemar's test).

**Looked inside the models.** I used occlusion maps for the deep learning models, a weight map
for logistic regression, and feature importance for the random forest. These show which parts of
the input a model depends on.

![Occlusion maps for DenseNet121](docs/images/densenet121_occlusion.png)

*Occlusion maps on test X-rays. I covered one small patch of the X-ray at a time and measured
how much DenseNet121's pneumonia score went down.*

*Red shows the patches where it went down the most, blue the least. Each map has its own scale,
so compare colours inside one X-ray, not between X-rays.*

## Results

Test set (617 images). Each model uses the threshold it picked from its own training checks:

| Model | Input | F1 | Recall | Specificity | Accuracy | ROC-AUC |
|---|---|--:|--:|--:|--:|--:|
| EfficientNetB0 | full film, CLAHE | **0.898** | 0.995 | 0.632 | 0.859 | 0.966 |
| DenseNet121 | full film, CLAHE | **0.898** | 0.992 | 0.636 | 0.859 | 0.966 |
| SVM (RBF) | HOG features | 0.870 | 0.990 | 0.524 | 0.815 | 0.935 |
| Logistic regression | pixels, CLAHE | 0.869 | 0.979 | 0.541 | 0.815 | 0.933 |
| Random forest | texture features | 0.860 | 0.886 | **0.710** | 0.820 | 0.893 |
| Custom CNN | full film, CLAHE | 0.859 | 0.997 | 0.459 | 0.796 | 0.940 |
| *Always says pneumonia* | | *0.770* | *1.000* | *0.000* | *0.626* | *0.500* |

"Full film" means the whole X-ray. CLAHE is a method that makes the contrast stronger, so faint
details are easier to see.

The last row is a fake model that always says "pneumonia". It shows the lowest score a real
model should beat.

**The top two are a tie.** EfficientNetB0 and DenseNet121 are only 0.0002 apart in F1. Out of
617 X-rays, they disagree on 22. Each one is right on exactly 11 of those 22.

McNemar's test gives p = 1.00, which means there is no evidence that either one is better.

![Recall and specificity per model](docs/images/recall_vs_specificity.png)

Every model catches almost every pneumonia case. The real difference is in clearing healthy
children: the models differ a lot here, and they all find it hard. A model that wrongly flags a
third of healthy X-rays would send many children for extra checks they did not need.

## What I learned

1. **Cross-validation cannot see a difference it never samples.** The training data is 73.9%
   pneumonia, but the test set is 62.6%. The original authors put the two sets together
   separately. Cross-validation only mixes the training data in different ways, so it could not
   warn me about this.

   Across the six models, F1 fell by 0.088 on average and specificity by 0.398, but recall went
   up.

2. **The threshold matters as much as the model.** Test ROC-AUC stayed between 0.893 and 0.966.
   This means the models still ranked sick children above healthy ones.

   What went wrong was where to draw the line between them. Setting a new threshold for each
   hospital that uses a model looks like a better fix than training it again.

3. **Which model looks best depends on the threshold.** At a fixed threshold of 0.50, the
   rankings from cross-validation and from the test set barely match (Spearman correlation
   0.14). At each model's own threshold, they match closely (0.94).

   So I do not say that cross-validation put the models in the wrong order. It got the size of
   the scores wrong.

4. **Different models make different mistakes.** The random forest is the only model that uses
   texture features. Its mistakes are the most different from the others, and it has the best
   specificity. Combining it with a pixel-based model would probably help more than adding
   another pixel-based model.

The full explanation, with charts, is in [Findings and
limitations](docs/05-findings-and-limitations.md).

## Limitations

- **One hospital, one age group.** All the images come from one hospital in Guangzhou, China,
  and show children aged one to five. These results say nothing about adults, other X-ray
  machines or other hospitals.
- **The "lung crop" is mostly a centre crop.** The lung finder could not find the lungs in 70.2%
  of images. For those, it just cut out the centre of the image. So I do not claim it isolates
  the lungs.
- **Patients across the training and test sets cannot be fully checked.** Inside the training
  data, each patient is kept in one group. But the dataset gives no way to match patients
  between the training data and the test set, so I cannot prove that no child is in both. See
  [the data pipeline notes](docs/02-data-pipeline.md#patient-grouping).
- **The test set was used more than once.** An earlier round of runs scored the test set before
  the final training method was fixed. So the test scores may be a little too good.

## Documentation

| Page | What it covers |
|---|---|
| [1. Problem and data](docs/01-problem-and-data.md) | The task, the dataset, and what I found when I looked closely at it |
| [2. Data pipeline](docs/02-data-pipeline.md) | Cleaning, removing copies, grouping patients, preparing images and checking the result |
| [3. Models](docs/03-models.md) | The six models, the 27 versions, and how each was tuned |
| [4. Results](docs/04-results.md) | Every result, for each model and side by side |
| [5. Findings and limitations](docs/05-findings-and-limitations.md) | What the results mean and where they stop |

## Repository layout

```
xray/                 the data pipeline and evaluation package
notebooks/            one notebook per model, plus the six-model comparison
results/outputs/
  models/<model>/     saved results, test scores and charts for each model
  comparison/         the side-by-side tables and charts
docs/                 the documentation above, and its images
```

The X-ray images are not stored here. They come from the public Kaggle dataset linked above. The
trained model files are attached to the repository's releases.

## Built with

Python, TensorFlow/Keras, scikit-learn, OpenCV, scikit-image, NumPy, pandas, SciPy and
matplotlib. The deep learning models were trained in Kaggle notebooks on an NVIDIA T4 GPU.

## Credits

With help from Terran Lansakara.

Data: Kermany, D. S., Goldbaum, M., Cai, W., et al. (2018). Identifying Medical Diagnoses and
Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.e9.
https://doi.org/10.1016/j.cell.2018.02.010. Kaggle copy by Paul Mooney, licensed CC BY 4.0.

## License

The code is released under the [MIT License](LICENSE). The X-ray images belong to their original
authors and are covered by CC BY 4.0.
