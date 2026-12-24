# %% [markdown]
# # Synthetic churn, end to end
# Generates a synthetic panel, validates forward in time, logs and registers a model, scores it three ways and
# writes the scores to a Delta table. No existing tables are needed; attach a default lakehouse for the output.

# %% [markdown]
# ## Parameters

# %% [parameters]
run_tag = "demo"
output_table = "ds_skill_demo_scores"

# %% [markdown]
# ## Setup
# Autologging is turned off first.

# %%
# Autologging is on by default in Fabric notebooks; logging every fit can slow tuning loops.
import mlflow

mlflow.autolog(disable=True)

import json
import re

import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

if not re.fullmatch(r"[A-Za-z0-9_]+", run_tag):
    raise ValueError("run_tag may contain only letters, digits and underscores")
if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", output_table):
    raise ValueError("output_table must be a plain table name")

# %% [markdown]
# ## Synthetic panel
# 2,000 entities over 18 monthly periods. Features `f1` and `f2` drive the event; the other four are noise.
# The label is an event in any of the next 3 periods.

# %%
N_ENTITIES, N_PERIODS, HORIZON = 2000, 18, 3
FEATURES = [f"f{i}" for i in range(1, 7)]

rng = np.random.default_rng(7)
values = np.empty((N_PERIODS, N_ENTITIES, len(FEATURES)))
values[0] = rng.normal(size=(N_ENTITIES, len(FEATURES)))
for t in range(1, N_PERIODS):
    values[t] = 0.8 * values[t - 1] + 0.6 * rng.normal(size=(N_ENTITIES, len(FEATURES)))

# The event in period t + 1 depends on the features observed in period t.
chance = 1.0 / (1.0 + np.exp(-(-4.0 + 1.2 * values[:, :, 0] - 1.0 * values[:, :, 1])))
events = np.zeros((N_PERIODS, N_ENTITIES), dtype=bool)
events[1:] = rng.random((N_PERIODS - 1, N_ENTITIES)) < chance[:-1]

# Only periods with a complete label window are kept.
frames = []
for t in range(N_PERIODS - HORIZON):
    frame = pd.DataFrame(values[t], columns=FEATURES)
    frame.insert(0, "period", t)
    frame.insert(0, "entity_id", np.arange(N_ENTITIES))
    frame["label"] = events[t + 1 : t + 1 + HORIZON].any(axis=0).astype(int)
    frames.append(frame)
panel = pd.concat(frames, ignore_index=True)
print(panel.shape, round(float(panel["label"].mean()), 4))

# %% [markdown]
# ## Forward validation
# A model for period `v` trains only on periods whose 3-period label window closed before `v`.
# Three earlier periods are used for validation and the last labelled period for the test.

# %%
def forward_split(data, valid_period, horizon=HORIZON):
    """Return (train, valid) with every training label window closed before valid_period."""
    return data[data["period"] + horizon < valid_period], data[data["period"] == valid_period]


def capture_at(labels, scores, share=0.05):
    """Share of all events found in the top `share` of rows by score."""
    top = np.argsort(-scores, kind="stable")[: int(np.ceil(share * len(scores)))]
    return float(labels[top].sum() / max(labels.sum(), 1))


MODEL_PARAMS = {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 50,
                "class_weight": "balanced", "early_stopping": False, "random_state": 7}


def fit(train):
    return HistGradientBoostingClassifier(**MODEL_PARAMS).fit(train[FEATURES], train["label"])


test_period = int(panel["period"].max())
valid_aucs = []
for period in range(test_period - 5, test_period - 2):
    train, valid = forward_split(panel, period)
    valid_aucs.append(roc_auc_score(valid["label"], fit(train).predict_proba(valid[FEATURES])[:, 1]))

train, test = forward_split(panel, test_period)
model = fit(train)
test_chance = model.predict_proba(test[FEATURES])[:, 1]
auc = float(roc_auc_score(test["label"], test_chance))
capture = capture_at(test["label"].to_numpy(), test_chance)
print({"valid_auc": [round(float(a), 4) for a in valid_aucs], "test_auc": round(auc, 4), "capture_top5pct": round(capture, 4)})

# %% [markdown]
# ## Log and register
# One run logged by hand. Two models are registered from it, because they answer different questions:
#
# - the scikit-learn flavor, whose generic `predict` returns the **class label**;
# - a small `pyfunc` wrapper whose `predict` returns the **probability**, which is what a ranked list needs.
#
# Both carry a column-based signature so they can be scored by column name.

# %%
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, Schema


class ProbabilityModel(mlflow.pyfunc.PythonModel):
    """Returns the positive-class probability as one double per row."""

    def __init__(self, estimator, columns):
        self.estimator, self.columns = estimator, list(columns)

    def predict(self, context, model_input, params=None):
        return self.estimator.predict_proba(model_input[self.columns])[:, 1]


mlflow.set_experiment(f"ds_skill_demo_{run_tag}")
label_model_name = f"ds_skill_demo_model_{run_tag}"
prob_model_name = f"ds_skill_demo_prob_model_{run_tag}"

with mlflow.start_run() as run:
    mlflow.log_params({**MODEL_PARAMS, "test_period": test_period, "horizon": HORIZON, "train_rows": len(train)})
    mlflow.log_metrics({"valid_auc_mean": float(np.mean(valid_aucs)), "test_auc": auc, "capture_top5pct": capture})
    mlflow.sklearn.log_model(model, artifact_path="model",
                             signature=infer_signature(test[FEATURES], model.predict(test[FEATURES])))
    mlflow.pyfunc.log_model(artifact_path="prob_model", python_model=ProbabilityModel(model, FEATURES),
                            signature=ModelSignature(inputs=Schema([ColSpec("double", c) for c in FEATURES]),
                                                     outputs=Schema([ColSpec("double")])))

# A rerun with the same run_tag adds a new version of each model. references/authoring.md shows how to
# tag a version with a content hash and reuse it instead.
label_version = int(mlflow.register_model(f"runs:/{run.info.run_id}/model", label_model_name).version)
prob_version = int(mlflow.register_model(f"runs:/{run.info.run_id}/prob_model", prob_model_name).version)
print(label_model_name, label_version, prob_model_name, prob_version)

# %% [markdown]
# ## Score three ways, and prove parity
# `MLFlowTransformer`, Spark SQL `PREDICT` and `mlflow.pyfunc.spark_udf`, for each registered model. Every
# route is compared with the in-memory model on the same rows. An error is recorded and does not stop the notebook.

# %%
from pyspark.sql import functions as F

KEYS = ["entity_id", "period"]
features_df = spark.createDataFrame(test[KEYS + FEATURES])
spark.conf.set("spark.synapse.ml.predict.enabled", "true")
features_df.createOrReplaceTempView("ds_skill_demo_features")


def score_transformer(name, version):
    from synapse.ml.predict import MLFlowTransformer

    scorer = MLFlowTransformer(inputCols=FEATURES, outputCol="score", modelName=name, modelVersion=version)
    return scorer.transform(features_df).select(*KEYS, "score").toPandas()


def score_sql(name, version):
    columns = ", ".join(FEATURES)
    query = f"SELECT entity_id, period, PREDICT('{name}/{version}', {columns}) AS score FROM ds_skill_demo_features"
    return spark.sql(query).toPandas()


def score_udf(name, version):
    udf = mlflow.pyfunc.spark_udf(spark, f"models:/{name}/{version}", result_type="double", env_manager="local")
    return features_df.withColumn("score", udf(*[F.col(c) for c in FEATURES])).select(*KEYS, "score").toPandas()


ROUTES = (("transformer", score_transformer), ("sql_predict", score_sql), ("spark_udf", score_udf))
MODELS = {
    "label_model": (label_model_name, label_version, model.predict(test[FEATURES]).astype(float)),
    "probability_model": (prob_model_name, prob_version, model.predict_proba(test[FEATURES])[:, 1]),
}

TOLERANCE = 1e-9
parity = {}
prob_scores = None
for kind, (name, version, in_memory) in MODELS.items():
    expected = test[KEYS].assign(expected=in_memory)
    parity[kind] = {}
    for route, scorer in ROUTES:
        try:
            result = scorer(name, version)
            result["score"] = result["score"].map(lambda x: np.nan if x is None else np.ravel(x)[0]).astype(float)
            both = expected.merge(result, on=KEYS, how="left")
            if len(result) != len(expected) or both["score"].isna().any():
                raise ValueError(f"expected {len(expected)} scores, got {len(result)} rows with gaps or duplicates")
            diff = float((both["score"] - both["expected"]).abs().max())
            parity[kind][route] = {"max_abs_diff": diff, "distinct_values": int(both["score"].nunique()),
                                   "passed": bool(diff < TOLERANCE)}
            if kind == "probability_model" and prob_scores is None:
                prob_scores = (route, result)
        except Exception as exc:
            parity[kind][route] = {"passed": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
        print(kind, route, parity[kind][route])

# %% [markdown]
# ## Write the scores
# The probability from the first route that worked is saved with the model name and version that produced it,
# and the row count is read back. This demo table is overwritten on each run. A real predictions table is
# appended one period at a time, replacing only that period (references/scoring.md).

# %%
rows_written = 0
if prob_scores is not None:
    route, result = prob_scores
    output = result.rename(columns={"score": "probability"})
    output["model_name"], output["model_version"], output["route"] = prob_model_name, prob_version, route
    spark.createDataFrame(output).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(output_table)
    rows_written = spark.read.table(output_table).count()
print(rows_written)

# %% [markdown]
# ## Summary
# A completed run can still hold route errors, so the caller reads `checks_failed` in this summary and
# not the job status. An empty list means every route returned every row with the in-memory model's values.

# %%
import sys

import sklearn

summary = {
    "versions": {"python": sys.version.split()[0], "mlflow": mlflow.__version__, "scikit-learn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__, "spark": spark.version},
    "auc": round(auc, 4),
    "capture_top5pct": round(capture, 4),
    "label_model": {"name": label_model_name, "version": label_version},
    "probability_model": {"name": prob_model_name, "version": prob_version},
    "parity": parity,
    "rows_written": rows_written,
}
summary["checks_failed"] = [f"{kind}/{route}" for kind, routes in parity.items() for route, r in routes.items() if not r["passed"]]
if rows_written != len(test):
    summary["checks_failed"].append("rows_written")
print(json.dumps(summary, indent=1))

# %%
notebookutils.notebook.exit(json.dumps(summary))
