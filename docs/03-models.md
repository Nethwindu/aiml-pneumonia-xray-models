# 3. Models

[Back to README](../README.md) · Previous: [2. Data pipeline](02-data-pipeline.md) ·
Next: [4. Results](04-results.md)

I trained six models that solve the same problem in quite different ways. That was deliberate.
If six different approaches all show the same pattern on the test set, the pattern belongs to
the data, not to one model's quirks.

| Model | Family | Reads | Variations tried | Chosen variation |
|---|---|---|--:|---|
| DenseNet121 | Pretrained deep network, fine-tuned | the image | 5 | `full_clahe_deep` |
| EfficientNetB0 | Pretrained deep network, fine-tuned | the image | 5 | `full_clahe_deep` |
| Custom CNN | Deep network trained from scratch | the image | 5 | `wider` |
| SVM, RBF kernel | Classical | edge-direction (HOG) features | 4 | `hog_full_clahe` |
| Logistic regression | Classical | pixel values | 4 | `pixels_full_clahe` |
| Random forest | Classical | texture features | 4 | `texture_full_raw` |

That makes **27 trained variations**. The score of every variation is saved, not just the
winners, in the `*_tuning.json` files under [`results/outputs/models/`](../results/outputs/models).

## The process every model follows

Every notebook runs the same steps in the same order. That is what makes the six-way comparison
fair.

1. **Load the frozen data build.** Same images, same five patient-grouped folds, same held-out
   test set, same random seed (42).
2. **Try four or five variations** and keep the one with the highest F1. A variation changes
   the input (full film or lung crop, CLAHE on or off, image size, feature family) or the
   training settings. The deep models compare variations on fold 0 only, because GPU time is
   limited. The classical models are cheap enough to compare on all five folds with a grid
   search.
3. **Cross-validate the chosen variation on all five folds.** This gives a mean and spread for
   every metric, plus an out-of-fold score for every image in the training pool.
4. **Choose the decision threshold from those out-of-fold scores**, using Youden's J: the cut-off
   where recall minus the false positive rate is largest. The test set plays no part in this
   choice.
5. **Score the held-out test set** at the default 0.50 and at the chosen threshold, and save
   everything: result records, raw scores, the confusion matrix, the ROC curve, the threshold
   sweep and the model file.
6. **Look inside the model** with occlusion maps, a weight map or feature importance.

![Threshold sweep on out-of-fold scores](images/densenet121_threshold.png)

*Choosing DenseNet121's threshold from its out-of-fold scores. The chosen cut-off was 0.534.*

## Deep learning models

All three deep models were built in Keras and trained on Kaggle with an NVIDIA T4 GPU. They
share the same training setup:

- **Class weights.** These were computed in every fold so that a mistake on the rarer NORMAL
  class costs more. Otherwise the model drifts towards always saying "pneumonia".
- **Light augmentation** while training: rotation up to 10 degrees, small shifts, up to 10% zoom
  and small contrast changes. Nothing that would turn a normal X-ray into an abnormal one.
- **Early stopping on validation AUC**, keeping the best weights. I first tried stopping on
  validation loss, and that picked a model that called almost everything pneumonia. AUC
  measures how well the model ranks sick above healthy, which is what actually matters here.

### DenseNet121 and EfficientNetB0 (transfer learning)

Both start from networks pretrained on ImageNet, a large collection of everyday photos. The
X-ray's single grey channel is copied into three so it fits the pretrained input.

- **Stage 1, 5 epochs.** The pretrained network is frozen and only a new output head is trained
  (global average pooling, dropout 0.3, one sigmoid output).
- **Stage 2, up to 12 epochs.** The last 60 layers are unfrozen and fine-tuned at a tenth of the
  learning rate. Batch normalisation layers stay frozen, so their statistics from ImageNet
  aren't disturbed by small batches.
- When the five folds finish, the fold model with the best validation AUC is the one that
  scores the test set.

The five variations, identical for both networks:

| Variation | Input | Change from the base | DenseNet121 fold-0 F1 | EfficientNetB0 fold-0 F1 |
|---|---|---|--:|--:|
| `full_raw_deep` | full film | base: last 60 layers, learning rate 0.001 | 0.9780 | 0.9814 |
| `full_clahe_deep` | full film, CLAHE | CLAHE on | **0.9820** | **0.9830** |
| `lung_clahe_deep` | lung crop, CLAHE | lung crop | 0.9746 | 0.9748 |
| `full_raw_shallow` | full film | only the last 20 layers unfrozen | 0.9782 | 0.9786 |
| `full_raw_low_lr` | full film | learning rate 0.0003 | 0.9745 | 0.9800 |

Both networks independently picked the same variation, the full film with CLAHE.

### Custom CNN (trained from scratch)

A small convolutional network with no pretraining. Each block has two 3 × 3 convolutions with
batch normalisation and then max pooling. The blocks are followed by global average pooling, a
128-unit dense layer, dropout 0.4 and a sigmoid output. It reads the single grey channel,
standardised with the training pool's own brightness statistics. It trains for up to 30 epochs,
with early stopping on validation AUC (patience 6).

| Variation | Change | Fold-0 F1 |
|---|---|--:|
| `full_clahe` | base: 3 blocks (32, 64, 128 filters), full film with CLAHE, 224 px | 0.9739 |
| `lung_clahe` | lung crop | 0.9616 |
| `full_raw` | no CLAHE | 0.9637 |
| `small_128` | 128 px input | 0.9631 |
| `wider` | a fourth block (256 filters) | **0.9822** |

## Classical models

The three classical models use scikit-learn pipelines. Each pipeline scales the features, and
the SVM and logistic regression pipelines also reduce them with PCA. Every variation is tuned
with a grid search over the five patient-grouped folds, scored on F1, with balanced class
weights. When tuning is finished, the chosen pipeline is refitted on the whole training pool
before it scores the test set.

### SVM (RBF kernel) on HOG features

The grid searched PCA variance kept (80%, 90%, 95%), C (1, 10) and gamma ("scale", 0.01). The
winner kept 90% of the variance, with C = 10 and gamma "scale". The final model rests on 1,100
support vectors out of 5,131 training images.

| Variation | Features | Cross-validated F1 |
|---|---|--:|
| `hog_lung_raw` | HOG, lung crop | 0.9708 |
| `hog_lung_clahe` | HOG, lung crop, CLAHE | 0.9680 |
| `hog_full_clahe` | HOG, full film, CLAHE | **0.9794** |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9436 |

### Logistic regression on pixel values

The grid searched PCA variance kept (80%, 90%, 95%) and C (0.01, 0.1, 1, 10). The winner kept
95% of the variance with strong regularisation (C = 0.01).

| Variation | Features | Cross-validated F1 |
|---|---|--:|
| `pixels_lung_clahe` | pixels, lung crop, CLAHE | 0.9512 |
| `pixels_lung_raw` | pixels, lung crop | 0.9514 |
| `pixels_full_clahe` | pixels, full film, CLAHE | **0.9676** |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9133 |

Logistic regression is linear, so its weights can be projected back onto the image to show
which pixels push the decision towards pneumonia and which push it away.

![Logistic regression weight map](images/logistic_regression_weight_map.png)

### Random forest on texture features

The grid searched the number of trees (300, 600), maximum depth (none, 12), minimum samples per
leaf (1, 4) and features per split (square root, half). The winner used 300 trees, no depth
limit, one sample per leaf and square-root features.

| Variation | Features | Cross-validated F1 |
|---|---|--:|
| `texture_lung_raw` | texture, lung crop | 0.9461 |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9441 |
| `texture_full_raw` | texture, full film | **0.9527** |
| `texture_full_clahe` | texture, full film, CLAHE | 0.9512 |

The features it leaned on most were all texture measures: grey-level co-occurrence homogeneity
and dissimilarity at several distances, followed by local binary pattern bins. In other words,
it judges how smooth or busy the lung texture is, which is a very different signal from the
pixel-based models. That difference shows up later in the results.

## Looking inside the deep models

An occlusion map slides a grey patch across the image and records how much the model's
confidence drops at each position. A big drop means the model was relying on that region.

![DenseNet121 occlusion maps](images/densenet121_occlusion.png)

*DenseNet121 on its three most confident pneumonia and three most confident normal test images.*

I treat these as a rough visual check, not as medical reasoning. The maps are coarse and hard to
read cleanly. Some of the weight falls on the chest, and some falls near the image edges and the
side markers. That fits the shortcut risk discussed in
[the findings](05-findings-and-limitations.md).
