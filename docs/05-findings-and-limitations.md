# 5. Findings and limitations

[Back to README](../README.md) · Previous: [4. Results](04-results.md)

## Finding 1: cross-validation made every model look better, and the gap is in specificity

In cross-validation, the six models had F1 scores of 0.91 to 0.98. They cleared 85% to 98% of
healthy children. On the test set, at the same 0.50 threshold:

- **F1 fell by 0.088 on average.** You can notice it, but it is not huge.
- **Specificity fell by 0.398 on average.** This is the real damage. On the test set, the best
  model cleared 63% of healthy children, and the worst cleared 46%.
- **Recall went up by 0.038 on average.** The models did not get worse at finding pneumonia.
  They got much worse at saying "this child is healthy".

So the models did not stop working. The problem is that on the test set, they lean towards
"pneumonia" much more than cross-validation said they would.

### Why I think it happened

**The test set was made differently.** The training data is 73.9% pneumonia, and the test set is
62.6%. The original authors put the test set together separately, and a third expert checked its
labels.

Cross-validation only mixes the training data in different ways. So it could not catch this,
however carefully it was done. This is the main cause.

**The models learned the training data's balance.** When three quarters of the training images
show pneumonia, leaning towards "pneumonia" is the easiest way to be right. Class weights push
against this, but they are set from the training data's balance, not the test set's. The test
set has more healthy children, so that lean turns into false alarms.

**The images may have shortcuts.** Chest X-ray datasets are known to have clues that have
nothing to do with the lungs: side markers, borders, how the child is positioned, or differences
between machines.

If any of these match the label in the training data, a model will use them, and they will not
work on new data.

I cannot prove this happened here. But the occlusion maps and the lung-crop result below both
fit with it.

## Finding 2: the threshold matters as much as the model

On the test set, ROC-AUC stayed between 0.893 and 0.966. So the models still rank a sick child
above a healthy one most of the time. What changed is where the line between "sick" and
"healthy" should be.

This changes what the fix looks like. Training the model again might not help. Setting a new
threshold for each hospital that uses the model, using a small set of local X-rays, could help.

It also changes how the models should be compared. At a fixed threshold of 0.50, the
cross-validation ranking and the test ranking barely match (Spearman correlation 0.14). At each
model's calibrated threshold, they match closely (0.94).

So I do not say that cross-validation put the models in the wrong order. What it got wrong was
how good they all were.

## Finding 3: two different models, one answer

DenseNet121 and EfficientNetB0 are built differently and were trained separately. But they got
the same test F1 to three decimal places (0.8980 and 0.8982).

Their scores have a correlation of 0.92. On the 22 X-rays where they disagree, each one wins
exactly 11. Each one also chose the same preparation on its own as its best version: the full
film with CLAHE.

When two strong models agree this closely, it suggests that the data, more than the model
design, is setting the limit on how well they can do.

## Finding 4: a different kind of model makes different mistakes

The random forest works on texture measures, not pixels. It has one of the lowest F1 scores and
the lowest ROC-AUC, but the best specificity (0.710). Its scores have a correlation of only 0.63
to 0.72 with the other models.

Thirty-four test X-rays are wrong for all six models, so some cases are hard for every method
here. But the random forest makes its mistakes in different places from the others.

Combining it with a pixel-based model is the most promising thing I would try next. A third
pixel-based model would mostly repeat the mistakes the first two already make.

## Finding 5: the lung crop needs careful reading

In theory, cropping to the lungs should remove shortcut clues like markers and borders. The
evidence here is mixed, so I want to be exact about it.

- The lung finder fell back to a simple centre crop for **70.2% of images**. For most images,
  the "lung crop" just cuts off the edges.
- With the final training method, the lung-crop version **lost** on validation. DenseNet121
  scored 0.9746 F1 with the lung crop and 0.9820 with the full film and CLAHE. So the lung crop
  was not chosen and was never scored on the test set.
- An **earlier run** used the lung crop with the same model settings but an older training
  method (10 fine-tuning epochs instead of 12, and early stopping on validation loss instead of
  validation AUC). On the test set, it reached 91.6% accuracy and 0.866 specificity. The final
  full-film model had 0.628 specificity at the same 0.50 threshold.

That earlier result looks much better on specificity. But it is not a fair comparison, because
the training method changed between the two runs.

I kept the version my selection rule chose, instead of switching after seeing test results.
Switching would have meant using the test set to choose a model, and then its score would no
longer be an honest estimate.

Still, it raises a good question. If even a rough edge crop can keep specificity that much
higher, the shortcut idea in Finding 1 should be tested properly, with a real lung segmentation
model (a model that marks exactly where the lungs are).

## Limitations

**One hospital, one age group.** Every image comes from one hospital in Guangzhou, China, and
shows a child aged one to five. There is no evidence here about adults, other hospitals, other
machines or other groups of people, and I make no claims about them.

**Patient overlap between training and test cannot be ruled out.** Inside the training data,
each patient is kept in one fold. But 169 patient numbers appear in both the training data and
the test set.

The file names suggest the original authors numbered each folder separately, so these are
probably different children ([details](02-data-pipeline.md#patient-grouping)). But the dataset
gives no way to confirm it.

If some were the same child, the test scores would be too high. It is worth noting that the test
scores came out lower than cross-validation, not higher.

**The test set was seen more than once during development.** I fixed the final selection rule
before the final runs. But an earlier round of runs had already scored the same 617 test images,
and some model versions changed after that.

I cannot rule out that those earlier scores affected my later choices. So the test scores may be
a little too good.

**The deep learning models were tested with one fold's model.** For the deep learning models,
the test score comes from the one fold model with the best validation AUC. It does not come from
an ensemble (all five fold models voting together). An ensemble would probably be a little more
stable.

**The tools for looking inside the models are rough.** Occlusion maps are coarse, and the
logistic regression weight map only works for a linear model. Neither one explains how a doctor
would read the X-ray, and I do not present them that way.

**None of this has been tested in a clinic.** No model here has been tested on new patients over
time, or compared against doctors. These are research results, not a medical tool.

## Ethics

A screening model that misses pneumonia sends a sick child home. A model that flags too many
children wastes doctors' time and frightens families. That is why I ranked models on recall
first, and always reported specificity next to it, so the cost of high recall stays visible.

The dataset comes from one group of people. A model trained on it could work worse for children
whose X-rays look different, because of age, body size or equipment, and nobody might notice.
Any real use would need three things: testing on the people it will serve, a threshold set for
that hospital, and a doctor making every decision.

## What I would do next

1. **Test on X-rays from a different hospital.** This is the only real way to check if these
   results hold up elsewhere.
2. **Set the threshold for each hospital** using a small set of labelled local X-rays, and
   measure how much of the lost specificity this brings back.
3. **Replace the lung finder** with a proper segmentation model. Then compare the lung crop
   again, fairly, with one training method.
4. **Combine the random forest with a deep learning model** and see if their different mistakes
   cancel each other out.
5. **Test the deep learning models as five-fold ensembles** instead of single fold models.
