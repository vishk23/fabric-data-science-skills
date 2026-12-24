# Gotchas: things that behave differently in Fabric than you expect

Open this file when something is slow, fails, or gives a different answer on a rerun.

## Autologging is on by default

Fabric calls `mlflow.autolog()` for you when a notebook imports MLflow, with `log_models=True` and `exclusive=True`. Every `fit` becomes a run with a logged model, including every fold of a cross-validation and every trial of a search. Symptoms: tuning loops that crawl, hundreds of runs in an experiment, jobs that stall while logging.

- Per session: `mlflow.autolog(disable=True)` straight after `import mlflow`, before any fit.
- To keep autologging but also log by hand: `mlflow.autolog(exclusive=False)`.
- For a whole workspace (admin): Workspace settings, Data Engineering/Science, Spark settings, Automatic log, turn off automatic tracking.
- FLAML has its own switch: `mlflow_logging=False` in `AutoML.fit` (or the constructor).
- With autologging on, tuning does not log metrics for XGBoost, LightGBM, Spark or SynapseML models.

## Runtime versions differ, and so do your results

| | Runtime 1.3 | Runtime 2.0 |
|---|---|---|
| Spark | 3.5 | 4.1 |
| Python | 3.11 | 3.13 |
| Delta | 3.2 | 4.2 |
| mlflow | 2.12 | 2.22 |
| scikit-learn | 1.2 | 1.6 |
| lightgbm | 4.3 | 4.6 |
| flaml | 2.7 | 2.7 |

Versions are from the published runtime release files in December 2026 and change with runtime updates. New workspaces default to Runtime 2.0; older workspaces may still be on 1.3. Read the workspace's runtime (`GET /v1/workspaces/{id}/spark/settings`) and print library versions in the notebook's first code cell.

Consequences:

- A model logged on one runtime and scored on another runs under different library versions. Rerun the [parity check](scoring.md#parity-check) after any runtime change.
- Record `numpy`, `pandas`, `scikit-learn` and learner versions in the run's params.
- `mlflow.pyfunc.log_model` renamed `code_path` to `code_paths` between MLflow versions; check the signature if you support both runtimes.
- A Spark version change can alter query plans and expose optimizer bugs that the previous version did not have. Reconcile a migrated notebook's output against the old output before switching.

## Native execution engine

`%%configure` with `{"conf": {"spark.native.enabled": "true"}}` in the first cell turns it on for the session. It speeds scans, joins and aggregations on Parquet and Delta.

- It must be the first cell, before the session starts.
- Unsupported operations fall back to the standard engine automatically; `df.explain()` shows which nodes ran natively.
- Not supported: Structured Streaming, XML, ANSI mode, storage reached through managed private endpoints.
- On Runtime 1.3 there are known differences in decimal-to-float casts, `round()`, timezone handling and `collect_list` / `collect_set`; they are fixed in Runtime 2.0. If a tie-out is off by rounding, rerun that step with `spark.conf.set("spark.native.enabled", "false")`.
- If a job fails inside a native writer class on data you did not clean yourself, rerun with the engine off to tell an engine problem from a data problem. (Field report, not reproduced here.)
- It does nothing for scikit-learn or pandas code on the driver.

## Spark row order is not stable

`toPandas()` returns rows in whatever order the plan produced them. The same notebook can hand a learner the same rows in a different order on a rerun, and seeded algorithms (k-means, subsampling, some boosting implementations) then give different results. Sort by a unique key before fitting, and before any positional operation.

## Signatures

- `infer_signature` on a pandas DataFrame gives a column-based signature; on a NumPy array it gives a tensor-based one. PREDICT needs a populated signature; model endpoints reject tensor-based signatures. Infer from a DataFrame.
- Some Microsoft examples infer from NumPy arrays. A model logged that way can fail later at an endpoint.
- An integer column that contains a null at scoring time fails schema enforcement. Declare nullable numerics as `double`.
- Column order matters when calling PREDICT: pass columns in the signature's order.

## What `predict` returns

The generic interface calls the flavor's `predict`: class labels for a scikit-learn classifier. For probabilities, wrap the model in a `PythonModel` whose `predict` returns them. A custom wrapper is outside the documented PREDICT flavor list; one was scored identically through all three routes on Runtime 1.3 (`docs/TESTED.md`), and the parity check is the proof for yours.

## Notebook exit and job status

- `notebookutils.notebook.exit(value)` takes a string, must not sit inside `try`/`except`, and belongs in its own final cell.
- A job's `Completed` status says the notebook ended, not that the model or the data is right.
- The exit value is read from the job instance (`properties.exitValue` in the notebook-specific API). Also write the summary to the lakehouse so it survives API changes.

## `%%configure` and `%pip`

- `%%configure` must be the first cell. In pipeline runs a later `%%configure` fails the run. It is ignored for notebooks called through `notebookutils.notebook.run`.
- Inline `%pip install` is off by default in pipeline runs. For scheduled work attach an Environment item with the libraries published in it; expect a few minutes to publish and a slower session start.

## Sign-in for scripts

- `az account get-access-token` tokens last about an hour. A long local driving script will hit a 401 mid-chain; an in-Fabric driver notebook does not depend on the local token.
- ML experiment and ML model item APIs do not accept service principals. Notebook job APIs and endpoint APIs do.
- Use the right audience: `https://api.fabric.microsoft.com` for the REST API, `https://storage.azure.com` for OneLake files.

## SQL analytics endpoint lag

Tables written by Spark appear in the lakehouse's SQL analytics endpoint after a metadata sync, which can lag. Verify a table you just wrote with Spark (`spark.read.table(...).count()`), not through the SQL endpoint. OneLake shortcuts to other lakehouses are visible to Spark but may not be exposed through the SQL endpoint.

## Experiments and models are items

Names are unique per item type in a workspace, a model's display name cannot be changed, and every stray `set_experiment` in a scratch cell leaves an item behind. Decide names up front and clean up design leftovers ([operations.md](operations.md#inventory-and-cleanup)).
