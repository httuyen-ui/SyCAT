# Pre-registered prediction: the source of the MAE discrepancy

**Written on 2026-11-11, before the `--leaky-sub` experiment was run.**

This file records a prediction *before* the experiment that tests it. The outcome is
reported in the manuscript whether it confirms the prediction or refutes it.

## State of the evidence at the time of writing

Re-implementation of HSTrans under a leakage-free protocol (5-fold, seed 1,
`--eval-dropout off --select last --val-frac 0 --patience 0`), compared with the
values reported in the source paper:

| Quantity | Published | Clean, epoch 100 | Clean, early stopping |
| --- | --- | --- | --- |
| RMSE | 1.390 | 1.5025 ± 0.0553 | 1.3657 ± 0.052 |
| MAE | 0.725 | 0.9537 ± 0.0397 | 0.9732 ± 0.035 |
| RMSE / MAE | **1.917** | 1.575 | 1.403 |

The leakage-free protocol was verified empirically: the five per-fold substructure
index files differ from one another, and each is bit-exactly reproducible from that
fold's training split alone.

RMSE is reproduced at early stopping (0.47 fold-sd) and the rank-correlation and
retrieval metrics are reproduced at epoch 100 (0.88 and 1.07 fold-sd). MAE is not
reproduced at either operating point, differing by 5.8 and 7.1 fold-sd respectively.
The choice of stopping point therefore does not account for the MAE discrepancy.

## Hypothesis

The published RMSE/MAE ratio of 1.917 implies an error distribution with a
substantially heavier tail than ours: many pairs predicted almost exactly, a minority
missed badly. Selecting each side effect's representative substructures from the
complete frequency matrix — as the released implementation does, before the
cross-validation folds are formed — would produce exactly that shape, because the
features of most test pairs are then partly derived from their own labels.

## Prediction

Running the identical pipeline with substructure selection performed once over all
data (`--leaky-sub`), and every other setting unchanged:

1. **Primary.** Mean MAE will fall at least two fold-standard-deviations below the
   clean epoch-100 value, i.e. **MAE ≤ 0.875** (0.9537 − 2 × 0.0397).
2. **Secondary.** The RMSE/MAE ratio will exceed **1.70**, i.e. move more than
   halfway from 1.575 towards the published 1.917.

## What would refute this

If mean MAE does not fall by at least one fold-standard-deviation (0.0397) below
0.9537, the hypothesis that leakage accounts for the MAE discrepancy is rejected. In
that case the manuscript will report the refutation and state that the source of the
discrepancy remains unidentified.

If the primary prediction holds but the secondary does not, the manuscript will
report leakage as a partial explanation only.

No alternative threshold will be substituted after the result is known.

---

## Correction, 2026-12-09

This file was written on the date given above, but it was never placed under version
control at that time: no repository for this project existed until today. Two sentences
claiming a verifiable commit timestamp have therefore been removed, and the manuscript
no longer cites one. The hypothesis, the thresholds and the refutation conditions are
unchanged from what was written on 2026-11-11.
