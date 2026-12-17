# 3. Models

[Back to README](../README.md) · Previous: [2. Data pipeline](02-data-pipeline.md) ·
Next: [4. Results](04-results.md)

I trained six models that solve the same problem in very different ways. I did this on purpose.
If six different methods all show the same pattern on the test set, the pattern comes from the
data, not from one model's habits.

| Model | Type | Reads | Versions tried | Chosen version |
|---|---|---|--:|---|
| DenseNet121 | Pretrained deep network, fine-tuned | the image | 5 | `full_clahe_deep` |
| EfficientNetB0 | Pretrained deep network, fine-tuned | the image | 5 | `full_clahe_deep` |
| Custom CNN | Deep network trained from zero | the image | 5 | `wider` |
| SVM, RBF kernel | Classical | edge-direction (HOG) features | 4 | `hog_full_clahe` |
| Logistic regression | Classical | pixel values | 4 | `pixels_full_clahe` |
| Random forest | Classical | texture features | 4 | `texture_full_raw` |

That makes **27 trained versions**. The score of every version is saved, not only the best ones.
They are in the `*_tuning.json` files under
[`results/outputs/models/`](../results/outputs/models).

## The steps every model follows

Every notebook runs the same steps in the same order. This is what makes the comparison of all
six models fair.

1. **Load the fixed copy of the data.** Same images, same five patient-grouped folds, same test
   set, same random seed (42).

2. **Try four or five versions** and keep the one with the highest F1. A version changes the
   input (full film or lung crop, CLAHE on or off, image size, type of features) or the training
   settings.

   The deep learning models compare versions on fold 0 only, because GPU time is limited. The
   classical models are fast, so they compare versions on all five folds with a grid search
   (trying every combination of settings from a list).

3. **Cross-validate the chosen version on all five folds.** This gives an average and a spread
   for every score. It also gives an out-of-fold score for every training image: a score from a
   model that did not see that image during training.

4. **Choose the decision threshold from those out-of-fold scores.** I used Youden's J. It picks
   the cut-off where recall minus the false alarm rate is highest. The test set is not used for
   this choice at all.

5. **Score the test set** at the default 0.50 and at the chosen threshold. Then save everything:
   result files, raw scores, the confusion matrix, the ROC curve, the threshold chart and the
   model file.

6. **Look inside the model** with occlusion maps, a weight map or feature importance.

![Threshold sweep on out-of-fold scores](images/densenet121_threshold.png)

*Choosing DenseNet121's threshold from its out-of-fold scores. The chosen cut-off was 0.534.*

## Deep learning models

All three deep learning models were built in Keras and trained on Kaggle with an NVIDIA T4 GPU.
They share the same training setup:

- **Class weights.** These were calculated in every fold, so that a mistake on the smaller
  NORMAL class counts more. Without them, the model slowly moves towards always saying
  "pneumonia".
- **Small random changes (augmentation)** during training: turning the image up to 10 degrees,
  small shifts, zooming in up to 10%, and small contrast changes. None of these could make a
  normal X-ray look sick.
- **Early stopping on validation AUC.** Training stops when the score on the checking fold stops
  improving, and the best version is kept. At first I stopped on validation loss instead, but
  that chose a model that called almost everything pneumonia. AUC measures how well the model
  ranks sick children above healthy ones, and that is what really matters here.

### DenseNet121 and EfficientNetB0 (transfer learning)

Transfer learning means starting from a model that has already learned from other images. Both
models start from networks trained on ImageNet, a big collection of everyday photos. An X-ray
has only one grey channel, so I copied it three times to match the colour input these networks
expect.

- **Stage 1, 5 epochs.** (An epoch is one pass through all the training images.) The pretrained
  network is frozen, which means it does not change. Only a new final part is trained: global
  average pooling, dropout 0.3 and one sigmoid output.
- **Stage 2, up to 12 epochs.** The last 60 layers are unfrozen and trained further, with a
  learning rate ten times smaller. The batch normalisation layers stay frozen, so the values
  they learned from ImageNet are not upset by small batches.
- After all five folds finish, the fold model with the best validation AUC is the one that
  scores the test set.

The five versions were the same for both networks:

| Version | Input | Change from the base version | DenseNet121 fold-0 F1 | EfficientNetB0 fold-0 F1 |
|---|---|---|--:|--:|
| `full_raw_deep` | full film | base: last 60 layers, learning rate 0.001 | 0.9780 | 0.9814 |
| `full_clahe_deep` | full film, CLAHE | CLAHE on | **0.9820** | **0.9830** |
| `lung_clahe_deep` | lung crop, CLAHE | lung crop | 0.9746 | 0.9748 |
| `full_raw_shallow` | full film | only the last 20 layers unfrozen | 0.9782 | 0.9786 |
| `full_raw_low_lr` | full film | learning rate 0.0003 | 0.9745 | 0.9800 |

Each network chose the same version on its own: the full film with CLAHE.

### Custom CNN (trained from zero)

A CNN (convolutional neural network) is a network that learns patterns in small parts of an
image. This one is small and starts with no previous training. Each block has two 3 × 3
convolution layers with batch normalisation, and then max pooling, which makes the image
smaller.

After the blocks come global average pooling, a 128-unit dense layer, dropout 0.4 and a sigmoid
output.

It reads the single grey channel, adjusted using the brightness statistics of the training data.
It trains for up to 30 epochs and stops early if validation AUC does not improve for 6 epochs.

| Version | Change | Fold-0 F1 |
|---|---|--:|
| `full_clahe` | base: 3 blocks (32, 64, 128 filters), full film with CLAHE, 224 px | 0.9739 |
| `lung_clahe` | lung crop | 0.9616 |
| `full_raw` | no CLAHE | 0.9637 |
| `small_128` | 128 px input | 0.9631 |
| `wider` | a fourth block (256 filters) | **0.9822** |

## Classical models

The three classical models use scikit-learn pipelines. Each pipeline first scales the features
to a similar range. The SVM and logistic regression pipelines also use PCA, which reduces many
features to fewer, more useful ones.

Every version is tuned with a grid search over the five patient-grouped folds, scored on F1,
with balanced class weights. After tuning, the chosen pipeline is trained again on all the
training data before it scores the test set.

### SVM (RBF kernel) on HOG features

An SVM (support vector machine) finds the best boundary between the two classes. The RBF kernel
lets that boundary be curved.

The grid search tried: PCA variance kept (80%, 90%, 95%), C (1, 10) and gamma ("scale", 0.01).
The best one kept 90% of the variance, with C = 10 and gamma "scale". The final model uses 1,100
support vectors (the training images closest to the boundary) out of 5,131 training images.

| Version | Features | Cross-validated F1 |
|---|---|--:|
| `hog_lung_raw` | HOG, lung crop | 0.9708 |
| `hog_lung_clahe` | HOG, lung crop, CLAHE | 0.9680 |
| `hog_full_clahe` | HOG, full film, CLAHE | **0.9794** |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9436 |

### Logistic regression on pixel values

Logistic regression gives each input a weight, adds them up, and turns the total into a
probability.

The grid search tried: PCA variance kept (80%, 90%, 95%) and C (0.01, 0.1, 1, 10). The best one
kept 95% of the variance with strong regularisation (C = 0.01). Strong regularisation keeps the
weights small, which helps stop the model from memorising the training data.

| Version | Features | Cross-validated F1 |
|---|---|--:|
| `pixels_lung_clahe` | pixels, lung crop, CLAHE | 0.9512 |
| `pixels_lung_raw` | pixels, lung crop | 0.9514 |
| `pixels_full_clahe` | pixels, full film, CLAHE | **0.9676** |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9133 |

Logistic regression is a straight-line (linear) model. So its weights can be mapped back onto
the image. The map shows which pixels push the decision towards pneumonia and which push it
away.

![Logistic regression weight map](images/logistic_regression_weight_map.png)

### Random forest on texture features

A random forest is a large group of decision trees that vote on the answer. The grid search
tried: number of trees (300, 600), maximum depth (none, 12), minimum samples per leaf (1, 4) and
features per split (square root, half). The best one used 300 trees, no depth limit, one sample
per leaf and square-root features.

| Version | Features | Cross-validated F1 |
|---|---|--:|
| `texture_lung_raw` | texture, lung crop | 0.9461 |
| `texture_lung_clahe` | texture, lung crop, CLAHE | 0.9441 |
| `texture_full_raw` | texture, full film | **0.9527** |
| `texture_full_clahe` | texture, full film, CLAHE | 0.9512 |

The features it used most were all texture measures. First came grey-level co-occurrence
homogeneity and dissimilarity at several distances, then local binary pattern values.

In simple words, it judges how smooth or busy the lung texture is. This is a very different
signal from the models that use pixels, and the difference shows up later in the results.

## Looking inside the deep learning models

An occlusion map moves a grey patch across the image, one position at a time. At each position,
it records how much the model's confidence goes down. A big drop means the model was depending
on that area.

![DenseNet121 occlusion maps](images/densenet121_occlusion.png)

*DenseNet121 on its three most confident pneumonia test images and its three most confident
normal test images.*

I use these maps only as a rough visual check, not as medical reasoning. The maps are coarse and
hard to read clearly.

Some of the weight is on the chest, and some is near the edges of the image and the side
markers. This fits the shortcut risk explained in [the
findings](05-findings-and-limitations.md).
