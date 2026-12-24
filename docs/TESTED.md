# What has been tested, and where

Statements in this repository come from two places: runs on a real Microsoft Fabric capacity, listed here, and Microsoft documentation, listed in [research/fact-check.md](research/fact-check.md). Anything not listed here was not exercised.

## Environment

| | |
|---|---|
| Date | 2026-12-24 |
| Capacity | F64 |
| Spark runtime | 1.3 (Spark 3.5, Python 3.11) |
| Pool | workspace default (starter) pool |
| Native execution engine | on, set by `%%configure` in the first cell |
| Driver | terminal on macOS, Azure CLI user sign-in |

Runtime 2.0 has **not** been tested. The references note where behaviour is expected to differ.

## Local tests

`pytest -q tests`: 64 passed on Python 3.11 with numpy, pandas, scikit-learn, flaml 2.8 and lightgbm 4.7. The FLAML test confirms that `AutoML.fit(..., eval_method="cv", split_type=<ForwardPeriodSplit>)` calls the splitter, passes the full frame in its original order, and honours `shuffle = False`.

## Runs on Fabric

Library versions reported by the notebooks: Python 3.11.8, mlflow 2.12.2, scikit-learn 1.2.2, pandas 2.1.4, numpy 1.26.4, flaml 2.7.0.post1.

### 1. `examples/synthetic_churn_e2e.py`

Deployed and run with `scripts/fabric_notebook_job.py`. The run took about 2.5 minutes.

| Step | Result |
|---|---|
| Create the notebook from a `.py` source (`POST /notebooks`), and later replace it (`updateDefinition`) | created, updated |
| Default lakehouse set through notebook metadata | attached |
| `%%configure` with `spark.native.enabled` as the first cell | session started |
| Run as a job with two string parameters (`POST /items/{id}/jobs/instances?jobType=RunNotebook`, parameters under `executionData`) | `Completed`; both values were applied (they appear in the registered model names) |
| `mlflow.autolog(disable=True)`, `mlflow.set_experiment`, one hand-logged run | experiment item created, run logged |
| scikit-learn flavor logged with a signature inferred from a pandas DataFrame, then `mlflow.register_model` | model item created, version 1 |
| Custom `mlflow.pyfunc.PythonModel` returning probabilities, `ColSpec` signature, registered | model item created, version 1 |
| `MLFlowTransformer`, both models | max absolute difference from the in-memory model 0.0 on 2,000 rows |
| Spark SQL `PREDICT('name/version', cols)` over a temporary view, with `spark.synapse.ml.predict.enabled` set first, both models | 0.0 |
| `mlflow.pyfunc.spark_udf(..., env_manager="local")`, both models | 0.0 |
| Probabilities compared, not only labels | 1,997 distinct probability values across the 2,000 rows, all equal to the in-memory model's |
| Scores written to a Delta table with model name and version, and read back | 2,000 rows |
| `notebookutils.notebook.exit(json)` | read by the script from `GET /notebooks/{id}/jobs/execute/instances/{job}?beta=true` at `properties.exitValue`; `checks_failed` was empty |

Whether PREDICT in Spark SQL needs `spark.synapse.ml.predict.enabled` was not tested: every run set it.

### 2. `examples/synthetic_automl_forward_split.py`

Deployed with `--include scripts/time_splits.py`, run with `time_budget=90` (seconds per search). Run twice with identical results.

Synthetic panel: 1,500 entities, 22,500 design rows with 3,337 events, and a later test period of 1,500 rows with 228 events. The label is "an event in the next 3 periods", so one entity's neighbouring rows have overlapping label windows.

| | Forward splitter with embargo | FLAML default split |
|---|---|---|
| Trials | 266 | 80 |
| Validation log loss the search reported for its winner | 0.396 | 0.379 |
| Log loss of that winner on the later test period | 0.420 | 0.483 |
| AUC on the later test period | 0.605 | 0.516 |
| Test loss minus validation loss | 0.024 | 0.105 |

- FLAML 2.7.0.post1 on Runtime 1.3 called the custom splitter (266 calls, one per trial) and the row-order fingerprint check passed on every call.
- Under the default split the search believed its model was better than the forward search's and it was close to chance on the later period. Under the forward split the validation estimate was close to the test result.
- The size of this gap is a property of the synthetic data, which was built to have overlapping label windows and stable per-entity columns. Real tables have both; how much they cost is measured, not assumed.

### 3. REST calls made directly

- `GET /spark/settings`: returned the runtime version and the starter pool limits.
- `GET /mlExperiments`, `GET /mlModels`, `GET /notebooks` with a user sign-in: listed the items the examples created.

## Taken from documentation only (not run)

- ML experiment and ML model item get, update and delete.
- Model endpoints: activation, scoring, billing and limits.
- The notebook-specific job API (`/notebooks/{id}/jobs/execute/instances?beta=false`) for **submitting** runs. Its read form was exercised, as above.
- `SQLTransformer` with `__THIS__` and `MLFlowTransformer(...).to_udf()` as PREDICT routes.
- Job status after a cancel.
- FLAML with `use_spark=True`, pandas-on-Spark input, and `flaml.tune`.
- SynapseML LightGBM.
- Cross-workspace MLflow tracking.
- Graph in Microsoft Fabric, GraphFrames and NetworkX availability. The graph snippets in `references/graph-features.md` were not run on Fabric.
- Everything specific to Runtime 2.0.
