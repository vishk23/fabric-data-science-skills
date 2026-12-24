# AutoML and tuning with FLAML in Fabric

Read [authoring.md](authoring.md) and [evaluation.md](evaluation.md) first. This file covers only what is specific to AutoML.

FLAML is preinstalled in the Fabric Spark runtimes (Runtime 1.3 or later). AutoML tries several model types and settings inside a time limit and returns the best by a validation metric. The validation scheme decides whether that "best" means anything.

## The one rule

**Give AutoML your forward splitter.** The default `split_type` for classification is stratified, and for regression uniform. Both shuffle rows across periods. On entity-by-period data that validates on the past with knowledge of the future, and the search will pick the model that exploits it best.

`split_type` accepts `"auto"`, `"stratified"`, `"uniform"`, `"time"`, `"group"`, or a scikit-learn style splitter object (with `eval_method="cv"`). `"time"` assumes the rows are sorted by time and knows nothing about a label horizon or about entities, so it does not apply an embargo. Pass the splitter object.

## A time-aware AutoML run

```python
import mlflow
mlflow.autolog(disable=True)

from flaml import AutoML
from time_splits import ForwardPeriodSplit, forward_folds, period_index

H = 3
# `design` is the design frame from authoring.md: label windows closed, and ending H periods before the sealed test
design = design.sort_values(["period", "entity_id"]).reset_index(drop=True)
X, y = design[FEATURES], design["y"]
p = period_index(design["period"])
valid = forward_folds(p, n_valid=3, horizon=H)
splitter = ForwardPeriodSplit(p, valid_periods=valid, horizon=H,
                              fingerprint={FEATURES[0]: X[FEATURES[0]].to_numpy(float)})

automl = AutoML()
automl.fit(
    X_train=X, y_train=y,
    task="classification",
    metric="log_loss",              # judge the stated probabilities, not only the ranking
    time_budget=240,                # seconds
    eval_method="cv",
    split_type=splitter,
    n_splits=len(valid),
    n_concurrent_trials=1,
    use_spark=False,
    mlflow_logging=False,           # log one run by hand afterwards
    log_file_name="/tmp/automl_trials.log",
    log_type="all",                 # the default, "better", records only trials that improved on the best so far
    seed=0,
    verbose=0,
)
assert splitter.calls > 0, "AutoML did not use the forward splitter"
print(automl.best_estimator, automl.best_config, automl.best_loss)
```

What each choice is for:

| Setting | Why |
|---|---|
| `X_train` / `y_train` as pandas | The splitter is positional. A pandas-on-Spark frame has no stable row positions. |
| `fingerprint=` on the splitter | Fails loudly if the tool hands the splitter rows in a different order or number than you sent. |
| `eval_method="cv"` with `n_splits=len(valid)` | Required for a custom splitter; one fold per validation period. |
| `metric="log_loss"` | A ranking metric alone can prefer a badly calibrated model. |
| `mlflow_logging=False` | Otherwise every trial becomes a run. Log the result yourself. |
| `log_file_name`, `log_type="all"` | The trial log is how you report what was tried: learners, trial counts, when the best was found. With the default `log_type="better"` the log holds only improving trials, so counts per learner would be wrong. |
| `n_concurrent_trials=1`, `use_spark=False` | Sequential trials on the driver. Simple, reproducible, and enough for modelling tables that fit in pandas. |

### After the search

1. **Refit on all design rows.** The search scores configurations on folds. Train the chosen learner and configuration once more on every design row before you evaluate or register it, and confirm that the refit happened: compare predictions before and after, or retrain explicitly from the trial log with `automl.retrain_from_log(...)`.
2. **Report the search, not only the winner.** From the trial log: learners tried, trials per learner, best validation loss per learner, and the second at which the best configuration was found. If the best was found near the end of the budget, a longer search might find more; say so.
3. **Treat the result as a candidate.** Score the sealed test periods with it exactly as with a hand-built model, with entity-level intervals on the difference ([evaluation.md](evaluation.md)).

```python
import json
trials = [json.loads(line) for line in open("/tmp/automl_trials.log") if line.strip().startswith("{")]
trials = [t for t in trials if "learner" in t]
by_learner = {}
for t in trials:
    by_learner.setdefault(t["learner"], []).append(float(t["validation_loss"]))
report = {k: {"trials": len(v), "best_validation_loss": min(v)} for k, v in by_learner.items()}
```

### What the default split costs

The example [`synthetic_automl_forward_split.py`](../examples/synthetic_automl_forward_split.py) runs the same 90-second search twice on a synthetic panel whose labels have overlapping windows. On Fabric Runtime 1.3 the default split reported a validation log loss of 0.379 for its winner, which then scored 0.483 on a later period with an AUC of 0.52. The forward splitter reported 0.396 and its winner scored 0.420 with an AUC of 0.60. The default search was more confident and nearly useless; the forward search was honest. Run it on your own capacity before trusting any AutoML leaderboard on entity-by-period data.

### Reading the result honestly

- Learners in the default list are often nearly tied on a few hundred events. A different seed or budget can change the winner without changing anything that matters.
- AutoML tends to choose larger trees than a cautious hand-built model would. With scarce events that is a variance risk; compare on the sealed periods before preferring it.
- With a few hundred events, a short time-aware search often does not beat constrained boosted trees or a simple points card on the held-out periods. That is a useful result: it says the hand-built model is not leaving obvious signal unused.

## Scaling the search

| Situation | Setting |
|---|---|
| Modelling table fits in pandas, want parallel trials | `use_spark=True, n_concurrent_trials=N` on a pandas input: trials are distributed across executors (preview; no GPU with `use_spark`) |
| Table does not fit in pandas | `from flaml.automl.spark.utils import to_pandas_on_spark`, then `automl.fit(dataframe=psdf, label="y", ...)` with Spark learners. A positional custom splitter does not apply here: filter the training and validation periods yourself and pass `X_val`/`y_val`, or sample entities down to pandas for the search and refit the winner distributed. |
| Restrict the search | `estimator_list=["lgbm", "xgboost", "rf", "lrl1"]` |

More trials do not fix a small number of events. Check the fold table from `describe_folds` before spending capacity on a larger search.

## Tuning one model with `flaml.tune`

```python
import numpy as np
from flaml import tune
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

def make_model(max_leaf_nodes, learning_rate):
    return HistGradientBoostingClassifier(max_leaf_nodes=max_leaf_nodes, learning_rate=learning_rate,
                                          min_samples_leaf=200, max_iter=300)

def evaluate(config):
    losses = []
    for tr, va in splitter.split(X):
        m = make_model(**config).fit(X.iloc[tr], y.iloc[tr])
        losses.append(log_loss(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return {"loss": float(np.mean(losses))}

analysis = tune.run(evaluate,
                    config={"max_leaf_nodes": tune.randint(4, 32), "learning_rate": tune.loguniform(0.01, 0.3)},
                    metric="loss", mode="min", num_samples=-1, time_budget_s=120)
print(analysis.best_config)
```

The objective is yours, so the forward split is under your control. Keep autologging off inside the objective.

## The low-code AutoML wizard

The wizard builds an AutoML notebook from a form (table or file, task, mode). Its documentation describes no data-split options. Treat the generated notebook as a starting point: before running it on entity-by-period data, replace its split with the forward splitter above. Models it trains in Spark mode do not log an input and output schema, so they cannot be scored with PREDICT.

## Forecasting is a different task

AutoML's forecasting task predicts a total over time (monthly volume, weekly closures). It does not rank entities. Use it when the question is "how many next month", not "which ones".

## Rules

### MUST

- Pass a forward splitter object as `split_type` and assert `splitter.calls > 0`.
- Sort the frame and reset the index before building the splitter.
- Refit the chosen configuration on all design rows and confirm the refit.
- Evaluate the AutoML model on sealed periods like any other candidate.

### AVOID

- `split_type="auto"`, `"stratified"` or `"uniform"` on entity-by-period data.
- Reporting AutoML's own validation loss as the model's performance.
- Leaving `mlflow_logging` on during a search.
