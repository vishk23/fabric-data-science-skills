# Evaluation mode: honest validation for models built on Fabric data

Read this file end to end before you split data, tune, compare models or quote a result.

Most data in a lakehouse is a history: one row per entity per period (customer by month, device by day, account by week). The label is usually "did the event happen in the next H periods". That shape leaks in ways a random split hides. This mode exists because a model that looks strong on a random split and fails in production costs more than no model.

## The procedure

Do these in order. Do not tune before step 3 is fixed.

1. **State the prediction contract.** Write down, before any code: the unit scored (entity, period), the date the score would be produced, the label and its horizon `H`, what counts as an event, who is eligible to be scored, and the action the score drives (rank and take the top N, or a probability used as a number). Everything after this is checked against it.
2. **Build features as of the scoring date.** Every feature for (entity, period `t`) uses only records dated on or before the end of period `t`. Tables that are overwritten in place (current balance, current status, current address) are not as-of sources. Use dated snapshots or event tables, or leave the feature out.
3. **Split forward, with an embargo equal to the horizon.** A training row with period `s` may be used to predict period `v` only if `s + H <= v`. Rows whose label window had not closed by `v` are excluded even if they are older than `v`. Use [`scripts/time_splits.py`](../scripts/time_splits.py) (`ForwardPeriodSplit`, `forward_folds`, `describe_folds`).
4. **Seal a final test set.** Hold back the most recent periods. Decide the model, features, thresholds and list size on the design periods only. Run the frozen model on the sealed periods once. Record that it has been run. A second look after a change is a new design period, not a test. The embargo applies here too: the last design period is `first sealed period - H`, so no design label window reaches into the sealed periods.
5. **Run the leakage checks** in [`scripts/leakage_checks.py`](../scripts/leakage_checks.py) and record the results with the run.
6. **Compare against a baseline a person would accept.** A simple rule, the previous model, or a points card. Report the difference with an interval, not two separate numbers.
7. **Quantify uncertainty by entity.** Resample entities, not rows: one entity contributes many correlated rows. Use `cluster_bootstrap` and `paired_cluster_bootstrap` in [`scripts/eval_metrics.py`](../scripts/eval_metrics.py).
8. **Check concentration.** When the outcome is in money or volume, recompute every headline with the largest 1 and the largest 10 entities removed (`concentration_check`). Report both.
9. **Check calibration separately from ranking.** A model can rank well and state the wrong probabilities. Use `calibration_table`. Only multiply a probability by a value if the observed-to-expected ratio holds on periods the calibration did not see.
10. **Record what was decided, not only what was fitted.** Split definition, horizon, eligible population counts, events, the check results and the sealed-test record belong with the result. This mode changes nothing in the workspace, so show them in your answer; when the work moves to authoring they are logged to the MLflow run as params, metrics and a JSON artifact (see [authoring.md](authoring.md)).

## Why random splits fail on entity-period data

| Leak | What happens | How to see it |
|---|---|---|
| Same entity on both sides | Month 7 of an entity trains, month 8 tests. The model memorises the entity. | `check_entity_overlap` reports the share. Overlap is normal in forward validation; it is fatal only with random row splits. |
| Label window still open | A training row from last month has a label that depends on the next H months, which include the test period. | `check_forward_only`, `check_label_windows_closed` |
| Feature built after the fact | A status, close date or "last activity" column written after the event. | `single_feature_scan`: any single feature with AUC above 0.95 is a suspect until explained. |
| Tool-chosen split | AutoML and `cross_val_score` default to shuffled or stratified folds. | Pass the splitter explicitly and assert it was used (`splitter.calls > 0`). See [automl.md](automl.md). |
| Preprocessing fitted on all rows | Scalers, encoders, target encodings, imputers or feature selection fitted before the split. | Fit every transform inside the training fold only (a scikit-learn `Pipeline` does this). |
| Row order changed by the tool | The tool sorts or samples rows, so a positional period array no longer lines up. | `ForwardPeriodSplit(fingerprint=...)` asserts the rows it receives are the rows you sent. |

## Forward validation in code

```python
import numpy as np
from time_splits import ForwardPeriodSplit, forward_folds, period_index, describe_folds

H = 3                                             # label horizon in periods
p = period_index(df["period"])                    # integer month index, aligned to rows
valid = forward_folds(p, n_valid=3, horizon=H)    # last three periods that have allowed training data
splitter = ForwardPeriodSplit(p, valid_periods=valid, horizon=H,
                              fingerprint={"feature_a": df["feature_a"].to_numpy(float)})
print(describe_folds(splitter, y=df["y"]))        # rows and events per fold: read this before fitting
```

`describe_folds` is not optional reading. A fold with a handful of events cannot separate two models, and no amount of tuning changes that.

## How many events are enough

State the event count next to every metric. As a working rule:

| Events in the evaluation set | What the result can support |
|---|---|
| Under 50 | Direction only. Do not choose between two reasonable models. |
| 50 to 200 | Large differences. Intervals will be wide; show them. |
| Over 200 | Model comparison, if the interval on the difference excludes zero. |

With few events, prefer simple models (a points card, logistic regression, shallow trees with strong minimum-leaf limits). In practice a time-aware AutoML search on a few hundred events often ties a hand-built model; treat AutoML as a check that nothing obvious was missed, not as the source of the model.

## Reporting a result

Every quoted figure carries: the evaluation periods, rows, events, distinct entities with an event, the metric, a 95% interval from an entity-level bootstrap, and the same figure with the largest entities removed when the outcome is a value.

Report people as well as rows. If the same entity is flagged in five consecutive periods and the event happens once, row-level capture counts it five times. `first_alert_dedup` keeps each entity's first flagged period.

When many comparisons are shown, say how many. A few intervals will exclude zero by chance.

When an explanation for a result is found after the sealed periods were opened, label it as found afterwards. It is a hypothesis for the next sealed period, not a result.

## Ranking metrics that match the action

If the score drives a fixed-size list (call the top 200, review the top 1%), evaluate that list: events caught in the top k, capture rate, lift. AUC and log loss are for choosing between models during design; they are not the business result.

```python
from eval_metrics import top_k_capture, cluster_bootstrap, paired_cluster_bootstrap

m = lambda d: top_k_capture(d["y"], d["score_new"], 0.05)["capture_rate"]
b = lambda d: top_k_capture(d["y"], d["score_baseline"], 0.05)["capture_rate"]
print(cluster_bootstrap(m, test, entity_col="entity_id"))
print(paired_cluster_bootstrap(m, b, test, entity_col="entity_id"))   # interval for new minus baseline
```

## Freezing a model

A model is frozen when its fitted state is written to a file with a content hash, and the hash is recorded (in the registered model's tags and in source control). Scoring code refuses a file whose hash does not match. A frozen version is evaluated on sealed periods once. Changes produce a new version with a new hash, not an edit.

In Fabric, register the frozen model and score through the registry so the version used for each scored table is on record. After registering, prove parity: the registry route must return the same scores as the in-memory model on the same rows. See [scoring.md](scoring.md#parity-check).

## Rules

### MUST

- Fix the split and the sealed test periods before tuning anything.
- Exclude training rows whose label window had not closed by the validation period.
- Pass an explicit forward splitter to every tool that splits data, and assert it was used.
- Resample entities, not rows, for every interval.
- Report events and distinct entities next to every metric.
- Say plainly when a check failed or was not run.

### PREFER

- The metric that matches the action over a general-purpose one.
- A simple baseline in every comparison.
- One sealed test, run once, over repeated looks.

### AVOID

- `train_test_split`, `StratifiedKFold` or any shuffled split on entity-period data.
- Quoting a held-out result after changing the model in response to it.
- Multiplying a stated probability by a value when calibration has not been checked on unseen periods.
- Separate models per segment when one model with the segment as a cut would do; small segments have too few events.
