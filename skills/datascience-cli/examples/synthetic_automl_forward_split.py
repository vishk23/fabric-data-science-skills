# %% [markdown]
# # AutoML with a forward splitter, on synthetic data
#
# Deploy with `--include scripts/time_splits.py` so that `ForwardPeriodSplit` is defined in the
# session. The notebook checks that FLAML used the splitter and did not reorder rows, then runs the
# same search under FLAML's default (shuffled, stratified) split and compares what each search
# believed about its model with what that model does on a later test period.

# %% [parameters]
time_budget = "60"

# %%
import mlflow
mlflow.autolog(disable=True)   # on by default in Fabric notebooks; every trial would become a run

import json, sys
import numpy as np, pandas as pd, sklearn, flaml
from flaml import AutoML
from sklearn.metrics import roc_auc_score, log_loss

BUDGET = int(time_budget)
H = 3
versions = {"python": sys.version.split()[0], "flaml": flaml.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "mlflow": mlflow.__version__}
print(versions)

# %% [markdown]
# ## A synthetic entity-by-period panel with overlapping label windows
#
# The label for (entity, period t) is "an event in any of the next 3 periods", so the labels of one
# entity in neighbouring periods share most of their window. Three columns (`id1`..`id3`) are
# constant per entity and carry no risk information: they stand for the stable attributes every
# real table has (open date, original balance, a postcode centroid). A shuffled split puts period t
# of an entity in validation and periods t-1 and t+1 in training, so a flexible model can look the
# entity up by those columns and copy its neighbour's label. That works in validation and is
# worthless on a future period.

# %%
rng = np.random.default_rng(7)
n_entities, n_periods = 1500, 21
first_period = 24300
signal = np.zeros((n_entities, n_periods))
signal[:, 0] = rng.normal(0, 1, n_entities)
for t in range(1, n_periods):
    signal[:, t] = 0.5 * signal[:, t - 1] + rng.normal(0, 0.87, n_entities)       # short-lived, observable at t
event = rng.random((n_entities, n_periods)) < 1 / (1 + np.exp(-(-3.3 + 1.0 * np.roll(signal, 1, axis=1))))
event[:, 0] = False
ids = rng.normal(0, 1, (n_entities, 3))

rows = []
for t in range(n_periods - H):
    rows.append(pd.DataFrame({
        "entity_id": np.arange(n_entities), "period": first_period + t,
        "y": event[:, t + 1:t + 1 + H].any(axis=1).astype(int),
        "f1": signal[:, t] + rng.normal(0, 0.5, n_entities), "f2": rng.normal(0, 1, n_entities),
        "id1": ids[:, 0], "id2": ids[:, 1], "id3": ids[:, 2]}))
df = pd.concat(rows).sort_values(["period", "entity_id"]).reset_index(drop=True)

FEATURES = ["f1", "f2", "id1", "id2", "id3"]
test_period = int(df["period"].max())
design = df[df["period"] + H <= test_period].reset_index(drop=True)     # label windows closed before the test period
test = df[df["period"] == test_period].reset_index(drop=True)
print(len(design), int(design["y"].sum()), len(test), int(test["y"].sum()))

# %% [markdown]
# ## Search 1: forward splitter with an embargo

# %%
p = period_index(design["period"]) if design["period"].dtype == object else design["period"].to_numpy()
valid = forward_folds(p, n_valid=3, horizon=H)
splitter = ForwardPeriodSplit(p, valid_periods=valid, horizon=H,
                              fingerprint={"f1": design["f1"].to_numpy(float)})
folds = describe_folds(splitter, y=design["y"])
print(folds)

def search(split_type, n_splits, log_file):
    a = AutoML()
    a.fit(X_train=design[FEATURES], y_train=design["y"], task="classification", metric="log_loss",
          time_budget=BUDGET, eval_method="cv", split_type=split_type, n_splits=n_splits,
          estimator_list=["lgbm", "rf"], n_concurrent_trials=1, use_spark=False,
          mlflow_logging=False, log_file_name=log_file, log_type="all", seed=0, verbose=0)
    trials = [json.loads(line) for line in open(log_file) if line.strip().startswith("{")]
    trials = [t for t in trials if "learner" in t]
    prob = a.predict_proba(test[FEATURES])[:, 1]
    result = {"best_estimator": a.best_estimator, "trials": len(trials),
              "validation_log_loss": float(a.best_loss), "test_log_loss": float(log_loss(test["y"], prob)),
              "test_auc": float(roc_auc_score(test["y"], prob))}
    result["optimism"] = result["test_log_loss"] - result["validation_log_loss"]    # how far the search fooled itself
    return result

calls_before = splitter.calls
forward = search(splitter, len(valid), "/tmp/automl_forward.log")
forward["splitter_calls"] = splitter.calls - calls_before
print(forward)

# %% [markdown]
# ## Search 2: FLAML's default split, for contrast

# %%
default = search("auto", 3, "/tmp/automl_default.log")
print(default)

# %% [markdown]
# ## Summary
#
# `optimism` is the test log loss minus the validation log loss the search reported for its own
# winner. Near zero means the search's view of its model was honest. A large positive value means
# the validation scheme let the model use information it will not have when it is used for real.

# %%
summary = {"versions": versions, "design_rows": int(len(design)), "design_events": int(design["y"].sum()),
           "test_rows": int(len(test)), "test_events": int(test["y"].sum()),
           "valid_periods": [int(v) for v in valid], "forward": forward, "default_split": default,
           "splitter_was_used": bool(forward["splitter_calls"] > 0)}
print(json.dumps(summary, indent=1))

# %%
notebookutils.notebook.exit(json.dumps(summary))
