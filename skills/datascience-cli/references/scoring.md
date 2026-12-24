# Scoring mode: batch scoring with registered models

Read this file end to end before scoring a table.

Batch scoring in Fabric means: read a feature table from a lakehouse, apply one version of a registered model, write a predictions table to Delta. Do it through the model registry so that the version behind every scored row is on record.

## Before you score

1. **Name the model and the version.** Never score with "latest" in a job that feeds a decision. Read the version you intend to use:
   ```python
   import mlflow
   client = mlflow.MlflowClient()
   mv = client.get_model_version(model_name, str(version))
   input_names = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}").metadata.get_input_schema().input_names()
   ```
2. **Build the inputs with the same code that built the training features.** A feature table assembled by hand for scoring is the most common source of silent drift between training and scoring.
3. **Check the input table against the signature.** Every input column present, numeric columns cast to the signature's types (`double` for anything that can be null), one row per entity for the period being scored, no duplicate keys.
   ```python
   from pyspark.sql import functions as F
   month = spark.read.table(feature_table).where(F.col("period") == period)
   missing = [c for c in input_names if c not in month.columns]
   assert not missing, missing
   month = month.select("entity_id", "period", *[F.col(c).cast("double").alias(c) for c in input_names])
   assert month.count() == month.select("entity_id").distinct().count(), "duplicate entities in the period"
   ```

## Three routes to the same scores

All three apply a registered model version to a Spark DataFrame. Use the first; keep the others for the parity check and for SQL users.

### 1. `MLFlowTransformer` (preferred)

```python
from synapse.ml.predict import MLFlowTransformer

scored = MLFlowTransformer(
    inputCols=input_names,          # column order must match the signature
    outputCol="score",
    modelName=model_name,
    modelVersion=version,
).transform(month)
```

### 2. Spark SQL `PREDICT`

The documented form wraps the statement in a `SQLTransformer`:

```python
from pyspark.ml.feature import SQLTransformer

scored_sql = SQLTransformer().setStatement(
    f"SELECT entity_id, period, PREDICT('{model_name}/{version}', {', '.join(input_names)}) AS score FROM __THIS__"
).transform(month)
```

Plain `spark.sql` over a temporary view also works. The run recorded in `docs/TESTED.md` (Runtime 1.3) set `spark.synapse.ml.predict.enabled` first; the PREDICT documentation does not mention the setting, and whether it is required was not tested:

```python
spark.conf.set("spark.synapse.ml.predict.enabled", "true")
month.createOrReplaceTempView("to_score")
scored_sql = spark.sql(f"SELECT entity_id, period, PREDICT('{model_name}/{version}', {', '.join(input_names)}) AS score FROM to_score")
```

### 3. A Spark UDF

From the transformer (the documented form), or from MLflow directly:

```python
from pyspark.sql.functions import col

predict_udf = MLFlowTransformer(inputCols=input_names, outputCol="score", modelName=model_name, modelVersion=version).to_udf()
scored_udf = month.withColumn("score", predict_udf(*[col(c) for c in input_names]))

# MLflow's own UDF: independent of the PREDICT implementation, so it is the best second opinion in a parity check
udf = mlflow.pyfunc.spark_udf(spark, f"models:/{model_name}/{version}", result_type="double", env_manager="local")
scored_mlflow = month.withColumn("score", udf(*[col(c) for c in input_names]))
```

`env_manager="local"` uses the session's own Python environment. That is what you want when the model was trained on the same runtime; it also means a model logged with different library versions is scored with the session's versions.

### What PREDICT supports

- Model flavors: CatBoost, Keras, LightGBM, ONNX, Prophet, PyTorch, Sklearn, Spark, Statsmodels, TensorFlow, XGBoost.
- The model must be saved in MLflow format with its signature populated.
- Models with multi-tensor inputs or outputs are not supported.
- Models produced by low-code AutoML in Spark mode do not log a schema and cannot be used with PREDICT.
- A custom `mlflow.pyfunc.PythonModel` is not on the documented list. A probability wrapper scored identically through all three routes on Runtime 1.3 (`docs/TESTED.md`); prove yours with the parity check below.

### What the score is

The registry calls the model's `predict`. For a scikit-learn classifier logged with `mlflow.sklearn.log_model` that is the class label. If you need a probability, register a model whose `predict` returns it (see [authoring.md](authoring.md#what-does-the-registered-model-return)). Check the output type before writing: a model can return a one-element array per row, which arrives as an array column.

```python
first = scored.select("score").limit(1).toPandas()["score"].iloc[0]   # scalar, or a list/array to flatten
```

## Parity check

Run this once after registering a model, and again after any runtime upgrade. It proves that scoring through the registry gives the same numbers as the fitted model you evaluated.

```python
import numpy as np

sample = month.limit(20000).toPandas().sort_values("entity_id").reset_index(drop=True)
direct = fitted_model_predict(sample[input_names])            # the in-memory model, the same function the registered model wraps

def route_scores(sdf):
    p = sdf.select("entity_id", "score").toPandas().sort_values("entity_id").reset_index(drop=True)
    return p["score"].map(lambda x: x if np.isscalar(x) or x is None else np.ravel(x)[0]).astype(float).to_numpy()

sample_sdf = spark.createDataFrame(sample)
parity = {}
for name, fn in {
    "transformer": lambda: MLFlowTransformer(inputCols=input_names, outputCol="score", modelName=model_name, modelVersion=version).transform(sample_sdf),
    "spark_udf":   lambda: sample_sdf.withColumn("score", udf(*[F.col(c) for c in input_names])),
}.items():
    try:
        got = route_scores(fn())
        ok_shape = len(got) == len(direct) and not np.isnan(got).any()
        parity[name] = {"rows": int(len(got)), "missing": int(np.isnan(got).sum()),
                        "max_abs_diff": float(np.max(np.abs(got - direct))) if ok_shape else None}
        parity[name]["passed"] = bool(ok_shape and parity[name]["max_abs_diff"] < 1e-9)
    except Exception as e:
        parity[name] = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
failed = [name for name, r in parity.items() if not r["passed"]]
assert not failed, parity
```

A route passes only if it returned every row, no missing scores, and the same values. Check that the scores are not all one value (`np.unique(direct).size > 1`), or a constant model would pass trivially.

A difference of exactly zero is the expected result for tree models and points cards on the same runtime. A small non-zero difference usually means a column was cast differently (float32 against float64) or column order differs from the signature. A route that raises is recorded, not hidden.

## Write the predictions

One predictions table per model, partitioned by period, appended each period. Carry the model name and version on every row.

```python
out = (scored
       .select("entity_id", "period", F.col("score").cast("double").alias("score"))
       .withColumn("model_name", F.lit(model_name))
       .withColumn("model_version", F.lit(int(version)))
       .withColumn("scored_at", F.current_timestamp()))

# Rerun-safe: replace only this period and this model version
(out.write.format("delta").mode("overwrite")
    .option("replaceWhere", f"period = '{period}' AND model_version = {int(version)}")
    .partitionBy("period")
    .saveAsTable(predictions_table))
```

On the first write the table does not exist; `replaceWhere` then behaves as a plain write. If the table already exists with other partition columns, write with `mode("append")` after deleting the period, or create the table once with the partitioning above.

Then prove the write:

```python
back = spark.read.table(predictions_table).where((F.col("period") == period) & (F.col("model_version") == int(version)))
written = back.count()
assert written == month.count(), (written, month.count())
assert back.where(F.col("score").isNull()).count() == 0
```

## Using the scores

- **Rank, then cut.** A list of the top N by score is robust to miscalibration. A list by `score * value` is not: check calibration on unseen periods first ([evaluation.md](evaluation.md)).
- **Keep a set-aside group.** If the list drives an intervention, hold back a fixed random share of the listed entities (a hash of the entity ID with a recorded seed, so the same entities are held back every period). Without it, nobody can later measure what the intervention did.
- **Keep history.** Earlier periods' rows are never rewritten by a later run. A check that the earlier periods' row counts and score sums are unchanged belongs in the scoring notebook.

## Real-time endpoints

A registered model version can be served from a model endpoint for on-demand scoring (preview). A periodic list does not need one. An active endpoint version is billed for every second it is active, including while idle, and endpoints reject models with a tensor-based signature or no signature. See [operations.md](operations.md#model-endpoints) before turning one on.

## Terminal write

This mode is complete when the predictions table has been written and read back: the row count equals the input row count for the period, no score is null, and the model name and version are on the rows. Report those three facts, and the parity result if it was run.

## Rules

### MUST

- Score a named version, never "latest".
- Cast inputs to the signature's types and pass columns in the signature's order.
- Run the parity check after registering and after a runtime upgrade.
- Write model name and version on every scored row, and read the row count back.

### PREFER

- `MLFlowTransformer` for jobs; SQL `PREDICT` for analysts.
- Append-by-period tables with `replaceWhere`, so reruns are safe.
- A fixed, hash-based set-aside group on any list that drives an intervention.

### AVOID

- Scoring from a pickle or a notebook variable in a scheduled job.
- Collecting the scored table to pandas to write it.
- Rebuilding earlier periods' scores when a new period is added.
