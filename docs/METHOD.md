# Method and conditions

This document describes what the code does, stage by stage, so the paper's
description can be checked against it.

## Data and preprocessing

* Four NF-v3 datasets, 47 NetFlow features (identity and time columns are
  never read), 22 classes (see [DATA.md](DATA.md)).
* One fixed stratified 70/15/15 split per class within each dataset.
* Non-finite values are replaced by the pooled training median, then every
  feature is standardized with one scaler fitted on the pooled training rows
  of all four datasets. Validation and test rows never influence it.
* The dataset of origin of each row is kept as bookkeeping (losses, per-dataset
  reports). It is never an input of any model; every model's `forward` takes
  only the feature vector, which is asserted when a model is loaded.

## Shared training settings

Batch size 512; Adam with learning rate 1e-3 and no weight decay in every
stage; epochs: Stage A 30, Stage B 10, Stage C up to 30. Batches are drawn by
block-shuffling the training rows (no class-balanced sampler). Cross-entropy
uses square-root inverse-frequency class weights (normalized to mean 1),
computed on the rows the stage trains on.

## The dataset-expert MoE (M), 22,420 parameters

**Stage A, shared encoder.** An MLP encoder 47-128-64 (ReLU, dropout 0.2) is
trained on all pooled training rows with a temporary linear probe:
weighted cross-entropy plus 0.20 times a balanced supervised contrastive loss
on the encoder output (temperature 0.1). In the balanced loss every class
present in the batch contributes the mean similarity of its members to the
denominator, so frequent classes do not dominate the contrast. The probe is
discarded. Stage A runs for its full 30 epochs (no early stopping).

**Stage B, dataset experts.** The encoder is frozen. Four linear experts
64-22 (one per dataset) are trained one after another, each only on its own
dataset's training rows with that dataset's class weights, for 10 epochs.

**Stage C, gate.** Encoder and experts are frozen. A gate 64-32-4 (softmax
over experts) and a 4 x 22 class reliability matrix R (initialized to zero)
are trained on all pooled rows. For each row and class, the expert weights are
`softmax_over_experts(log gate + R[:, class])`; the class score is the weighted
sum of the experts' class probabilities, renormalized over classes. With R = 0
this is exactly the ordinary soft mixture. Loss: weighted negative log
likelihood + 0.1 x load-balance penalty (squared coefficient of variation of
mean gate use) + 1e-4 x mean(R squared). No dataset identity enters the loss.
The epoch with the best validation macro-F1 is kept (patience 5).

Note: during Stage C the frozen encoder is in training mode, so its dropout is
active while the gate trains (as in the development experiments); it is off
at evaluation and prediction.

**Prediction.** The gate sees only the encoder output; the class with the
highest mixed probability is predicted.

## Baselines

B1, B2 and B3 start from M's Stage-A encoder of the same seed.

* **B1 generic MoE (22,420).** Same architecture, gate and reliability matrix
  as M, and the same Stage C (gate and R trained on the task loss, encoder and
  experts frozen), but Stage B trains each expert on a random stream of pooled
  rows whose length equals the i-th largest dataset (the same exposure M's
  experts get), with pooled class weights. No expert is ever assigned a
  dataset; the experts are named `expert_0` to `expert_3`. B1 isolates the
  effect of dataset-specific experts at equal size, exposure and training.
* **B2 capacity-matched pooled MLP (22,419).** One classifier: M's frozen
  encoder plus a head 64-61-48-22. The two widths are chosen by a deterministic
  search for the total parameter count closest to M's. Stage B trains the
  head on four pooled exposure-matched streams; Stage C trains it on all rows
  with best-validation-epoch selection.
* **B3 hard-routing two-stage baseline (22,332).** Uses M's Stage-B experts.
  A router (64-32-4, no reliability matrix) is trained only to predict the
  dataset of origin (dataset-ID cross-entropy, no task-loss gradient, no load
  balancing). At prediction every row goes to exactly one expert, the router's
  argmax.

### How each condition targets macro-F1

No condition optimizes macro-F1 directly (it is not differentiable). Every
condition minimizes a class-weighted cross-entropy with the same square-root
inverse-frequency weights, and macro-F1 enters only through those weights and
through selection on validation macro-F1 (the Stage-C epoch, for every
condition that trains a Stage C). No condition uses
per-class thresholds or post-hoc calibration in the main results.

Supplementary analysis, applied identically to every condition and seed
(`scripts/bias_tuning.py`): one additive offset per class on the log class
probabilities (Benign fixed at 0) is fitted on validation by coordinate ascent
over a fixed grid (-8 to 8 in steps of 0.25, up to 3 passes) to maximize
macro-F1, and applied unchanged to test. The fit uses every validation row of
classes with at most 200,000 validation rows and 200,000 rows of larger
classes, each weighted by n_c / k_c so the weighted confusion matrix estimates
the full validation one. It is reported separately from the main results
(`summary/Bias_Tuning_*.csv`); test data is never used for fitting.

## Ablations

A1 and A2 isolate what M's mixing contributes. Both reuse M's Stage-A encoder
and M's four Stage-B experts of the same seed unchanged, so they differ from M
only in how the frozen experts are combined. For a row x, expert d gives
class probabilities p_d(c|x), the gate gives weights g_d(x), and M scores
class c as

    w_dc(x)  = softmax_over_experts( log g_d(x) + R[d, c] )
    score_c  = sum_d w_dc(x) p_d(c|x), renormalized over classes.

* **A1 no gating, uniform expert average (20,120).** Fixed equal weights:
  `combined = (1/4) * sum_d softmax(expert_logits_d)`. No gate, no
  reliability matrix R, no Stage-C training and no validation-based
  selection; this is M's mixture with g = 1/4 and R = 0. Not capacity matched:
  M's gate (2,212) and R (88) are absent and nothing is added elsewhere.
* **A2 static class mixture, no per-row gate (20,208).** M's mixture with the
  gate g(x) removed. Each class keeps its own fixed blend of the experts,
  `w_dc = softmax_over_experts(R[d, c])`, the same for every row: a class can
  still be entrusted mainly to one expert (for example Theft to the BoT-IoT
  expert), but nothing about the specific row can change the blend. In the
  code the gate is the parameter-free uniform gate, so `log g_d = log(1/4)` is
  the same for every expert and cancels in the softmax. Only R (4 x 22 = 88,
  initialized to zero) is trained, in a Stage C that is M's in every other
  respect: encoder and experts frozen (run in training mode, as in M), all
  pooled training rows, the same class-weighted negative log likelihood, the
  R penalty 1e-4 x mean(R squared), Adam with learning rate 1e-3, up to 30
  epochs, and the epoch with the best validation macro-F1 kept (patience 5).
  The load-balance term is dropped (`lambda_balance: 0`), since there is no
  gate whose use could be balanced (with a uniform gate it is identically
  zero anyway). As in M, the untrained starting point (epoch 0, R = 0) is not
  a selection candidate. Not capacity matched: M's gate (2,212) is absent.
  At R = 0, A2 is exactly A1 (the renormalization is then the identity).

This gives a two-step decomposition of M over the uniform average:

* **A1 -> A2:** what learning which expert to trust for each class buys.
* **A2 -> M:** what the learned per-row gate adds on top of that. This step
  removes the per-row routing together with the gate's 2,212 parameters (per-row
  routing needs a gate, so the two cannot be separated), and M's R is trained
  jointly with its gate, so it is not A2's R plus a gate. The step therefore
  measures what the learned gate buys, not routing alone.

The per-class view of both steps is in `summary/Ablation_Per_Class*.csv` and
`paper/Table_Ablation_Per_Class` and `Table_Ablation_Foreign_FP`: per-class F1
and precision with the paired per-class differences of each step, and the
per-class foreign false positives (test rows of datasets that do not contain
the class, predicted as that class). `paper/Figure_Static_Weights_A2` shows
A2's learned blend softmax(R) per class.

* **A3 private encoders (80,020).** Each expert owns a full 47-128-64 encoder
  and the gate uses a separate encoder of the same shape. All five encoders
  start from M's Stage-A weights; in Stage B each private encoder trains
  together with its linear head on its own dataset; Stage C is as in M (all
  encoders and heads frozen). A3 is **not** capacity matched (about 3.6 times
  M); its parameter count is reported next to its results.

Expected readings, written before the final runs (A2 expectation recorded on
2026-11-29, before any A2 run):

* A1: the uniform average loses clearly to M. Its failure is not only about
  classes shared across datasets such as Benign: experts from other datasets
  confidently predict their own dataset's classes. On a ToN-IoT row the
  UNSW-NB15 expert may say "Exploits, 0.9", and with equal weights that vote
  goes through.
* A2: recovers only part of the gap between A1 and M and stays clearly below
  M (confidence: high). Exploits exists only in UNSW-NB15, so the static
  mixture must give the UNSW-NB15 expert a high weight for Exploits, or it
  could not detect real UNSW-NB15 Exploits; that same weight lets the
  confident wrong vote through on ToN-IoT rows. A fixed blend cannot resolve
  this conflict; only something that looks at the row, like the gate, can
  silence the UNSW-NB15 expert on ToN-IoT data. A2's losses against M should
  concentrate on attack classes that exist in only one dataset (as foreign
  false positives, so as lower precision) and on shared classes such as
  Benign.
* A3: TODO

## Choices made on validation data in development

The representation weight 0.20 and the reliability penalty 1e-4 were chosen
in development experiments by validation macro-F1, never by test results.
TODO (author): one sentence on the grid that was compared.

## Evaluation

* Headline and selection metric: macro-F1 over classes with support.
  Weighted-F1 is reported for reference only.
* Every run is evaluated on validation and test; test results are reported
  over all rows and per dataset of origin.
* ROC-AUC and PR-AUC (one-vs-rest) are computed from 4096-bin score
  histograms to bound memory on tens of millions of rows; the method is named
  in every output.
* Across seeds: mean, SD and a t-based 95% interval; paired differences from
  M on common seeds; per seed, a paired bootstrap of the macro-F1 difference
  (1,000 resamples of test rows) and McNemar's test on per-row correctness.
