# 5. Findings and limitations

[Back to README](../README.md) · Previous: [4. Results](04-results.md)

## Finding 1: cross-validation overstated every model, and the gap is in specificity

In cross-validation, the six models reached F1 scores of 0.91 to 0.98 and cleared 85% to 98% of
healthy children. On the held-out test set, at the same 0.50 threshold:

- **F1 fell by 0.088 on average.** Noticeable, but not dramatic.
- **Specificity fell by 0.398 on average.** That's the real damage. The best model at clearing
  healthy children on test cleared 63% of them; the worst cleared 46%.
- **Recall went up by 0.038 on average.** The models didn't get worse at finding pneumonia.
  They got much worse at saying "this one is fine".

So the problem isn't that the models stopped working. It's that they lean towards "pneumonia"
much harder on the test set than cross-validation suggested they would.

### Why I think it happened

**The test set is built differently.** The training pool is 73.9% pneumonia and the test set is
62.6%. The original authors assembled the test set separately, with a third expert checking its
labels. Cross-validation only ever reshuffles the training pool, so it couldn't have caught this
however carefully it was done. This is the main cause.

**The models learned the pool's base rate.** When three quarters of the training images are
pneumonia, leaning towards "pneumonia" is the cheapest way to be right. Class weights push back,
but they're set from the training pool's balance, not the test set's. On a test set with
proportionally more healthy children, that lean shows up as false alarms.

**There may be shortcuts in the images.** Chest X-ray datasets are known for cues that have
nothing to do with the lungs: side markers, borders, positioning, scanner differences. If any of
these correlate with the label in the training pool, a model will use them, and they won't carry
over. I can't prove this happened here, but the occlusion maps and the lung-crop observation
below are both consistent with it.

## Finding 2: the threshold matters as much as the model

ROC-AUC on the test set stayed between 0.893 and 0.966. The models still rank a sick child above
a healthy one most of the time. What moved is where the line between "sick" and "healthy"
should sit.

That changes what the fix looks like. Retraining wouldn't necessarily help. Recalibrating the
threshold for each place the model is used, against a small sample of local cases, could.

It also changes how the models should be compared. At a fixed 0.50 threshold, the
cross-validation ranking and the test ranking barely agree (Spearman correlation 0.14). At each
model's calibrated threshold they agree closely (0.94). So I don't claim cross-validation put
the models in the wrong order. What it got wrong was how good they all were.

## Finding 3: two different models, one answer

DenseNet121 and EfficientNetB0 are different architectures, fine-tuned separately, and they
landed on the same test F1 to three decimal places (0.8980 and 0.8982). Their scores correlate
at 0.92, and on the 22 films where they disagree, each wins exactly 11. Both independently chose
the same preprocessing, full film with CLAHE, as their best variation.

When two strong models agree this closely, it suggests the data, more than the architecture,
is setting the limit on performance.

## Finding 4: a different kind of model makes different mistakes

The random forest works on texture statistics rather than pixels. It has one of the lowest F1
scores and the lowest ROC-AUC, but the best specificity (0.710), and its scores correlate with the other models at only 0.63 to
0.72. Thirty-four test films are wrong for all six models, so some cases are hard for any of
these approaches. But the random forest's errors fall in different places from the rest. Pairing
it with a pixel-based model is the most promising combination I'd try next. A third pixel-based
model would mostly repeat what the first two already get wrong.

## Finding 5: the lung crop needs a careful reading

Cropping to the lungs should, in principle, remove shortcut cues like markers and borders. The
evidence here is mixed, and I want to be precise about it.

- The lung detector fell back to a plain centre crop for **70.2% of images**. For most images
  the "lung crop" is really a border trim.
- Under the final training recipe, the lung-crop variation **lost** on validation. DenseNet121
  scored 0.9746 F1 with the lung crop against 0.9820 for the full film with CLAHE, so it wasn't
  chosen and never scored the test set.
- An **earlier run** with the same model settings but an older training recipe (10 fine-tuning
  epochs instead of 12, and early stopping on validation loss instead of validation AUC) did use
  the lung crop. On the test set it reached 91.6% accuracy and 0.866 specificity, against 0.628
  for the final full-film model at the same 0.50 threshold.

That earlier result looks much better on specificity, but it isn't a like-for-like comparison,
because the recipe changed between the two runs. I kept the variation that my selection rule
picked, rather than switching after seeing test results. Switching then would have meant using
the test set to choose a model, and its score would no longer be an honest estimate.

The question it raises is a good one, though. If even a crude border trim can hold specificity
that much better, the shortcut explanation in Finding 1 deserves a proper test with a real lung
segmentation model.

## Limitations

**One hospital, one age group.** Every image comes from one hospital in Guangzhou and shows a
child aged one to five. There is no evidence here about adults, other hospitals, other scanners
or other populations, and I make no claims about them.

**Patient overlap between training and test can't be ruled out.** Within the training pool,
every patient is confined to one fold. Between the pool and the test set, 169 patient numbers
appear on both sides. The filenames suggest the original authors numbered each folder
separately, so these are probably different children ([details](02-data-pipeline.md#patient-grouping)).
But the dataset provides no way to confirm it. If some were the same child, test scores would be
inflated, so it's worth noting that the test scores came out lower than cross-validation, not
higher.

**The test set was seen more than once during development.** The final selection rule was fixed
before the final runs. But an earlier round of runs had already scored the same 617 test images,
and some model variations changed after that. I can't rule out that those earlier scores
influenced the later choices. Treat the test numbers as slightly optimistic.

**The deep models were judged on one fold's model.** For the deep models, the test score comes
from the single fold model with the best validation AUC, not from an ensemble of all five. An
ensemble would likely be a little more stable.

**The interpretability tools are rough.** Occlusion maps are coarse, and the logistic regression
weight map only describes a linear model. Neither explains how a clinician would read the film,
and I don't present them that way.

**None of this is clinically validated.** No model here has been tested prospectively, on new
patients, or against clinicians. They are research results, not a medical tool.

## Ethics

A screening model that misses pneumonia sends a sick child home. A model that over-flags uses up
clinicians' time and frightens families. I ranked models on recall first for that reason, and
reported specificity alongside it, so the cost of a high recall stays visible.

The dataset is a single population. A model trained on it could perform worse for children who
look different on an X-ray, for reasons of age, body size or equipment, without anyone
noticing. Any real use would need validation on the population it serves, a calibrated
threshold for that site, and a clinician making every decision.

## What I'd do next

1. **Test on X-rays from a different hospital.** That is the only real check of whether these
   results travel.
2. **Calibrate the threshold per site** using a small labelled local sample, and measure how
   much of the specificity loss that recovers.
3. **Replace the lung detector** with a proper segmentation model, then re-run the lung-crop
   comparison fairly under one training recipe.
4. **Combine the random forest with a deep model** and see whether their different errors cancel
   out.
5. **Evaluate the deep models as five-fold ensembles** instead of single fold models.
