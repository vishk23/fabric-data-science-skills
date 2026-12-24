# Authoring mode: train, log and register models in Fabric

Read this file end to end before writing a training cell. If the data is entity-by-period (customer by month, device by day), read [evaluation.md](evaluation.md) first: the split is decided before any model is fitted.

## What you are building

A Fabric notebook that:

1. reads a modelling table from a lakehouse,
2. fits a baseline and one or more candidates under a fixed forward split,
3. logs each as one MLflow run in a named experiment,
4. registers the chosen model with a column-based signature,
5. ends with a JSON summary through `notebookutils.notebook.exit`.

Experiments and registered models are workspace items. `mlflow.set_experiment("name")` creates an ML experiment item with that name if none exists; `mlflow.register_model(..., "name")` creates an ML model item, or adds a version to it. Item names share the workspace namespace per item type, so choose names that say what they are and which project they belong to.

## Notebook skeleton

Cell 1, session configuration. `%%configure` must be the first line of the first cell, with nothing above it:

```
%%configure
{"conf": {"spark.native.enabled": "true"}}
```

```python
# Cell 2: parameters (plain variables; a job run can override them)
experiment_name = "churn_v1"
model_name      = "churn_v1_card"
feature_table   = "feat_customer_month"
last_period     = "2026-11"
```

```python
# Cell 3: MLflow setup. Autologging is on by default in Fabric notebooks.
# Turn it off before any fit: it records every fit, including each fold and each tuning trial.
import mlflow
mlflow.autolog(disable=True)
mlflow.set_experiment(experiment_name)
```

The native execution engine setting is per session and only affects Spark SQL and DataFrame work; it does nothing for scikit-learn code on the driver. See [gotchas.md](gotchas.md#native-execution-engine) for when to leave it off.

## From Spark to a modelling table

Do the heavy work in Spark and convert only the modelling table.

```python
from pyspark.sql import functions as F

cols = ["entity_id", "period", "y", "window_closed"] + FEATURES
sdf = (spark.read.table(feature_table)
       .where(F.col("period") <= last_period)
       .select(*cols))
n = sdf.count()                     # state the size before collecting
pdf = sdf.toPandas()                # one row per entity per period: fine up to a few million rows on a default driver
pdf = pdf.sort_values(["period", "entity_id"]).reset_index(drop=True)   # fixed row order, so seeds reproduce
```

Sort before fitting. Spark does not guarantee row order, and several learners (and k-means) give different results for the same seed when rows arrive in a different order.

If the table will not fit on the driver, sample entities (not rows) for design work, or train with a distributed learner (see [SynapseML LightGBM](#distributed-training)).

## Fit under the forward split

```python
from time_splits import ForwardPeriodSplit, forward_folds, period_index, describe_folds   # scripts/time_splits.py, or paste the file into a cell
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
import numpy as np

from leakage_checks import check_forward_only

H = 3
pdf["p"] = period_index(pdf["period"])               # integer month index
FIRST_SEALED = pdf["p"].max() - 2                    # example: the last three periods are the sealed test
DESIGN_END = FIRST_SEALED - H                        # embargo: the last design label window closes before the first sealed period
design = pdf[(pdf["p"] <= DESIGN_END) & (pdf["window_closed"] == 1)].reset_index(drop=True)
sealed = pdf[pdf["p"] >= FIRST_SEALED]               # not touched until the model is frozen
assert check_forward_only(design["p"], sealed["p"], H)["passed"]
p = design["p"].to_numpy()
valid = forward_folds(p, n_valid=3, horizon=H)
splitter = ForwardPeriodSplit(p, valid_periods=valid, horizon=H)
folds = describe_folds(splitter, y=design["y"])

candidates = {
    "baseline_logit": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)),
    "trees": HistGradientBoostingClassifier(max_leaf_nodes=8, min_samples_leaf=200, learning_rate=0.05, max_iter=300),
}
X, y = design[FEATURES], design["y"].to_numpy()
oof = {k: np.full(len(design), np.nan) for k in candidates}
for tr, va in splitter.split(X):
    for k, est in candidates.items():
        oof[k][va] = est.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
```

Every transform (imputer, scaler, encoder, feature selection) sits inside the pipeline so it is fitted on the training fold only.

## Log one run per model, by hand

```python
import json, tempfile, os
from eval_metrics import top_k_capture, cluster_bootstrap

for k, est in candidates.items():
    mask = ~np.isnan(oof[k])
    d = design.loc[mask].assign(score=oof[k][mask])
    cap = lambda z: top_k_capture(z["y"], z["score"], 0.05)["capture_rate"]
    ci = cluster_bootstrap(cap, d, entity_col="entity_id", n_boot=500, seed=0)
    with mlflow.start_run(run_name=k) as run:
        mlflow.log_params({"horizon": H, "valid_periods": ",".join(map(str, valid)), "features": len(FEATURES),
                           "train_rows": int(len(design)), "events": int(design["y"].sum()),
                           "entities_with_event": int(design.loc[design["y"] == 1, "entity_id"].nunique())})
        mlflow.log_metrics({"auc_oof": roc_auc_score(d["y"], d["score"]),
                            "top5_capture": ci["estimate"], "top5_capture_low": ci["low"], "top5_capture_high": ci["high"]})
        with tempfile.TemporaryDirectory() as t:
            path = os.path.join(t, "folds.json"); folds.to_json(path, orient="records")
            mlflow.log_artifact(path)
```

Log what a reviewer needs to judge the number: the split, the row and event counts, the interval, the leakage check results. Do not log every fold of every trial.

## Register the chosen model

A registered model needs a **column-based signature**: named input columns with types. PREDICT uses it to bind table columns to model inputs. Infer it from a pandas DataFrame, not a numpy array (an array gives a tensor signature with no column names).

```python
from mlflow.models import infer_signature

final = candidates[CHOSEN].fit(design[FEATURES], design["y"])
sig = infer_signature(design[FEATURES].head(200), final.predict(design[FEATURES].head(200)))   # the output this flavor returns

with mlflow.start_run(run_name=f"final_{CHOSEN}") as run:
    mlflow.log_params({"chosen": CHOSEN, "design_end": str(DESIGN_END), "horizon": H})
    mlflow.sklearn.log_model(final, artifact_path="model", signature=sig)
model_uri = f"runs:/{run.info.run_id}/model"
```

`final` is fitted on design rows only. The rows between `DESIGN_END` and the first sealed period are left out on purpose: their label windows reach into the sealed periods. Register the logged model with the idempotent snippet [below](#make-registration-idempotent).

Columns with missing values must be floats in the signature. An integer column that later contains a null fails schema enforcement at scoring time; cast such columns to `double` before inferring the signature and before scoring.

### What does the registered model return?

The generic `pyfunc` interface calls the model's `predict`. For a scikit-learn classifier that is the **class label**, not the probability. If the score you want is a probability, register a model whose `predict` returns it:

```python
class ProbabilityModel(mlflow.pyfunc.PythonModel):
    """Returns the positive-class probability as one double per row."""
    def __init__(self, estimator, columns):
        self.estimator, self.columns = estimator, list(columns)
    def predict(self, context, model_input, params=None):
        return self.estimator.predict_proba(model_input[self.columns])[:, 1]

from mlflow.types.schema import Schema, ColSpec
from mlflow.models.signature import ModelSignature
sig = ModelSignature(inputs=Schema([ColSpec("double", c) for c in FEATURES]), outputs=Schema([ColSpec("double")]))
with mlflow.start_run(run_name=f"final_{CHOSEN}_probability") as run:
    mlflow.pyfunc.log_model(artifact_path="model", python_model=ProbabilityModel(final, FEATURES), signature=sig)
model_uri = f"runs:/{run.info.run_id}/model"
```

Custom `pyfunc` models are not on the documented list of model types for PREDICT. This wrapper scored correctly through all three PREDICT routes on Runtime 1.3 (see `docs/TESTED.md` in the repository). After registering one, run the [parity check](scoring.md#parity-check), and repeat it after a runtime upgrade.

### Make registration idempotent

A notebook that is rerun should not add a duplicate version, and a model refitted on changed data must not be mistaken for the old one. Tag each version with a hash of what the fitted model **does**: its predictions on a fixed sample of rows, together with the feature list.

```python
import hashlib
client = mlflow.MlflowClient()
probe = design[FEATURES].head(500)                                   # fixed rows: design is sorted
content_hash = hashlib.sha256(
    (",".join(FEATURES)).encode() + np.round(final.predict_proba(probe)[:, 1], 10).tobytes()
).hexdigest()[:16]
try:
    have = [v for v in client.search_model_versions(f"name='{model_name}'") if v.tags.get("content_hash") == content_hash]
except Exception:
    have = []                      # the model item does not exist yet
if have:
    version = int(have[0].version)
else:
    mv = mlflow.register_model(model_uri, model_name, tags={"content_hash": content_hash})
    version = int(mv.version)
print(model_name, version)
```

This is the only place the notebook calls `register_model`.

## End the notebook with a summary

```python
import json
summary = {"experiment": experiment_name, "model": model_name, "version": version,
           "rows": int(len(design)), "events": int(design["y"].sum()), "checks_failed": FAILED_CHECKS}
notebookutils.notebook.exit(json.dumps(summary))
```

A job run reports "Completed" when the notebook finished, whatever the model did. The exit value is how the caller learns what happened. See [operations.md](operations.md).

## AutoML and tuning

Use AutoML once, early, on a new target, as a check that a hand-built model is not missing something obvious. Give it the same forward splitter and a time limit. Details, including the custom splitter and the refit step, are in [automl.md](automl.md).

## Distributed training

When the modelling table does not fit on the driver, train on Spark with SynapseML's LightGBM, which ships with the Fabric runtime:

```python
from pyspark.ml.feature import VectorAssembler
from synapse.ml.lightgbm import LightGBMClassifier

train_sdf = VectorAssembler(inputCols=FEATURES, outputCol="features", handleInvalid="keep").transform(sdf.where(TRAIN_FILTER))
model = LightGBMClassifier(objective="binary", featuresCol="features", labelCol="y",
                           numLeaves=8, minDataInLeaf=200, learningRate=0.05, numIterations=300).fit(train_sdf)
```

The forward-split rules are the same: build `TRAIN_FILTER` from the period column and the label horizon, never from `randomSplit`.

## Terminal write

This mode is complete when:

- each candidate has a finished MLflow run (you have the run IDs), and
- if a model was asked for, `mlflow.register_model` returned a version and you read it back (`client.get_model_version(model_name, version)`).

Showing the code is not running it. If the notebook was not executed, say so.

## Rules

### MUST

- Turn autologging off before the first fit, then log by hand.
- Fit every transform inside the training fold.
- Sort the modelling table before fitting.
- Register with a column-based signature inferred from a pandas DataFrame, or written out with `ColSpec`.
- Know what the registered model's `predict` returns (label or probability) and say so.

### PREFER

- Constrained models when events are scarce: few leaves, a large minimum leaf size.
- One experiment per target; one run per candidate; one extra run for the final fit.
- Tags on the model version that tie it to source control (content hash, commit).

### AVOID

- `randomSplit`, `train_test_split` or stratified folds on entity-by-period data.
- Logging inside tuning loops.
- Registering a model from a numpy-array signature.
- Re-registering on every rerun.
