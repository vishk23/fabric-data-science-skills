---
name: datascience-cli
description: "Builds, validates, registers and scores machine learning models in Microsoft Fabric: MLflow experiments and registered models, AutoML (FLAML) with time-aware splits, PREDICT batch scoring to Delta, leakage checks, entity-level intervals, notebook jobs and graph features. Use for train a model in Fabric, churn or propensity model, AutoML, MLflow experiment, register model, PREDICT, batch scoring, model evaluation, data leakage, backtest, calibration. Use spark-cli for general notebook and Spark work and sqldw-cli for T-SQL."
---

> **CRITICAL NOTES**
> 1. To find a workspace ID from its name, list workspaces and filter with JMESPath. To find an item ID, list items of that type in the workspace and filter. Never guess a GUID.
> 2. **Skill disambiguation**: use `datascience-cli` for anything that trains, evaluates, registers or scores a model, or that reads or changes ML experiment and ML model items. Use a Spark skill for general notebook authoring, Lakehouse management and Spark diagnostics, and a SQL skill for Warehouse or SQL endpoint queries.
> 3. Every model built on entity-by-period data (customer by month, device by day) is validated with forward splits. Read [references/evaluation.md](references/evaluation.md) before the first split, whatever mode you are in.

# Fabric Data Science: CLI skill

This one skill owns the Data Science workload in Microsoft Fabric: experiments, model training and tuning, validation, the model registry, batch scoring, and running that work as notebook jobs.

It is a **mode dispatcher** and contains no procedures. Pick the mode that matches the request from the table below, then **read the matching `references/<mode>.md` file end to end before issuing a single command or writing a notebook cell**. That file holds the APIs, code templates and gotchas.

## Mode selection

| Mode | Use when the request ... | Example triggers | Read this first |
|---|---|---|---|
| `evaluation` | designs a validation scheme, checks for leakage, compares models, quotes a result, or asks whether a result can be trusted | backtest, holdout, cross-validation, data leakage, is this model good, compare models, calibration, confidence interval, lift | [references/evaluation.md](references/evaluation.md) |
| `authoring` | trains or tunes a model in a notebook, logs runs to an experiment, registers a model version, or runs AutoML | train a model, churn model, propensity model, MLflow experiment, log run, register model, AutoML, FLAML, hyperparameter tuning | [references/authoring.md](references/authoring.md) |
| `scoring` | scores a table with a registered model, writes predictions to Delta, or checks that scores are reproducible | PREDICT, batch scoring, score this table, monthly scoring, model version, predictions table | [references/scoring.md](references/scoring.md) |
| `operations` | runs data science notebooks as jobs, schedules a recurring scoring run, lists or cleans up experiment and model items, or protects a shared capacity | run notebook as job, schedule scoring, rerun for a new month, list experiments, delete model, capacity, job failed | [references/operations.md](references/operations.md) |

### Mode boundary rule

`evaluation` and read-only parts of `scoring` change nothing in the workspace. Anything that creates or changes an item (an experiment, a registered model, a table, a notebook, a schedule) belongs to `authoring`, `scoring` (the predictions table) or `operations`: say which, read that reference, then proceed.

A request to "build a model" spans modes. Handle them in this order: `evaluation` (contract and split), `authoring` (train, log, register), `scoring` (predict and prove parity), `operations` (make it a repeatable job). Read each reference before you start that part.

If the mode is ambiguous after reading this table, ask one short clarifying question instead of guessing.

## Reference index

Read the mode reference first; open a topic file only when the task needs it.

| Reference | Read it when |
|---|---|
| [references/evaluation.md](references/evaluation.md) | any split, comparison or quoted result: start here |
| [references/authoring.md](references/authoring.md) | any training, logging or registration: start here |
| [references/automl.md](references/automl.md) | AutoML or hyperparameter tuning with FLAML, including the custom forward splitter |
| [references/scoring.md](references/scoring.md) | any PREDICT or batch scoring: start here |
| [references/operations.md](references/operations.md) | any job run, schedule, inventory or cleanup: start here |
| [references/rest-api.md](references/rest-api.md) | you need the REST endpoints for ML experiment and ML model items or notebook jobs |
| [references/graph-features.md](references/graph-features.md) | the data has relationships (households, shared payees, device networks) that could become model inputs |
| [references/gotchas.md](references/gotchas.md) | something behaves unexpectedly: autologging, runtime versions, native engine, signatures |

## Scripts

Run these; do not re-implement them. Each file is self-contained and can also be pasted into a notebook cell.

| Script | What it gives you |
|---|---|
| [scripts/time_splits.py](scripts/time_splits.py) | `ForwardPeriodSplit` (scikit-learn compatible, embargo equal to the label horizon, detects reordered rows), `forward_folds`, `describe_folds` |
| [scripts/leakage_checks.py](scripts/leakage_checks.py) | forward-only check, entity overlap, single-feature scan, closed label windows, and a shuffled-label baseline that catches rows shared between training and validation |
| [scripts/eval_metrics.py](scripts/eval_metrics.py) | top-k capture, entity-level bootstrap intervals, paired difference intervals, calibration table, concentration check, first-alert de-duplication |
| [scripts/fabric_notebook_job.py](scripts/fabric_notebook_job.py) | deploy a `.py` or `.ipynb` as a Fabric notebook (optionally with helper scripts included as cells), run it as a job with parameters, and print its exit value; standard library only, authenticates through `az` |

## Examples that run on synthetic data

Both create their own data and need no existing tables. Deploy and run them with `scripts/fabric_notebook_job.py` in a development workspace.

| Example | What it proves |
|---|---|
| [examples/synthetic_churn_e2e.py](examples/synthetic_churn_e2e.py) | train, log, register, score through three PREDICT routes with a parity check, write to Delta, exit with a JSON summary |
| [examples/synthetic_automl_forward_split.py](examples/synthetic_automl_forward_split.py) | FLAML uses the forward splitter and keeps row order; the same search under FLAML's default split is compared on a later period, with labels whose windows overlap. Deploy with `--include scripts/time_splits.py` |

## Terminal write: the step you must not skip

Reading the reference and showing code is not completing the task. Each mutating mode ends with one state-changing step. If you did not run it and confirm it, nothing was persisted: say so instead of reporting success.

| Mode | Terminal write | Proof |
|---|---|---|
| `evaluation` | none: this mode is read-only | the check results and fold table, shown with event counts |
| `authoring` | an MLflow run that finished, and, when a model is wanted, `mlflow.register_model(...)` returning a version | the run ID and the registered model name and version, read back from the registry |
| `scoring` | the predictions table written to Delta | row count read back from the table, zero missing scores, and the parity check result |
| `operations` | the job instance reaching a terminal status, or the item created, updated or deleted | the job status read from the API and the notebook's own exit value; a `202 Accepted` alone is not success |

## Rules

### MUST

- Select a mode from the table before doing anything else, and say which in your first response.
- Read `references/<mode>.md` once, end to end, before the first command of that mode.
- Fix the validation split and the sealed test periods before tuning. Never use a shuffled split on entity-by-period data.
- Log every model that will be used with a column-based signature, and register it, so scoring goes through the registry.
- After registering, prove that scoring through the registry returns the same values as the in-memory model on the same rows.
- Run heavy training and scoring as notebook jobs, not through ad hoc interactive sessions, and respect the capacity rules in [references/operations.md](references/operations.md).
- Report real results: event counts, intervals, failed checks, and anything not run.

### PREFER

- A simple, explainable model as the baseline in every comparison.
- Logging runs by hand (params, metrics, one artifact) over automatic logging inside tuning loops.
- Writing features, outcomes and scores to Delta tables with a period column, so each month's run adds rows instead of rebuilding.
- One notebook per stage (features, train, score), each ending with `notebookutils.notebook.exit(<json summary>)`.

### AVOID

- Acting from this dispatcher alone: it intentionally omits the operational detail.
- Collecting large tables to the driver. Aggregate in Spark, then convert the modelling table to pandas.
- Creating experiments, models or tables in a workspace other people use for live reporting. Use a development workspace.
- Treating AutoML output as a validated model. It is a candidate that goes through `evaluation` like any other.

## Examples

| User request | Mode | Reference to read |
|---|---|---|
| "Build a churn model from the customer monthly snapshot table." | `evaluation`, then `authoring` | [references/evaluation.md](references/evaluation.md), [references/authoring.md](references/authoring.md) |
| "Is 0.93 AUC on this model real?" | `evaluation` | [references/evaluation.md](references/evaluation.md) |
| "Run AutoML on this table and tell me if it beats our rules." | `authoring` | [references/authoring.md](references/authoring.md), [references/automl.md](references/automl.md) |
| "Score this month's customers with version 3 of the registered model." | `scoring` | [references/scoring.md](references/scoring.md) |
| "Make the scoring notebook run for a new month with one command." | `operations` | [references/operations.md](references/operations.md) |
| "Which experiments and models exist in the dev workspace?" | `operations` | [references/operations.md](references/operations.md), [references/rest-api.md](references/rest-api.md) |
| "Can household links improve the model?" | `authoring` | [references/graph-features.md](references/graph-features.md) |
