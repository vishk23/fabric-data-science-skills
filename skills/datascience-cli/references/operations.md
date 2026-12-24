# Operations mode: jobs, repeat runs, inventory and capacity

Read this file end to end before running a notebook as a job, scheduling a scoring run, or listing or deleting experiment and model items. REST shapes are in [rest-api.md](rest-api.md).

## Run data science work as notebook jobs

An interactive session opened from a chat or a terminal holds executors while it sits idle and leaves nothing behind when it ends. A notebook job has a definition in the workspace, a run history, an exit value and a cost that ends when it ends. Use interactive sessions for small lookups; run training and scoring as jobs.

[`scripts/fabric_notebook_job.py`](../scripts/fabric_notebook_job.py) does the whole loop from a terminal with only the standard library and an `az` sign-in:

```bash
# Create or update the notebook from a .py file split into cells by "# %%" lines
python scripts/fabric_notebook_job.py deploy --workspace <workspace-id> --name NB_score_monthly \
    --source notebooks/score_monthly.py --lakehouse-id <lakehouse-id> --lakehouse-name <lakehouse-name>

# Run it with parameters and wait for the result
python scripts/fabric_notebook_job.py run --workspace <workspace-id> --name NB_score_monthly \
    --param period=2026-12 --param model_version=3 --wait --timeout-min 60
```

With `--wait` the script prints the job ID, each status change and, when the notebook ended with `notebookutils.notebook.exit(...)`, a line `exit_value=<string>`. Its exit code is 0 only for `Completed`.

Helper modules do not need packaging. `deploy --include scripts/time_splits.py --include scripts/eval_metrics.py` runs each file as a cell before the notebook's own cells, so their functions are defined in the session.

The script never signs in. If it reports HTTP 401, the user runs `az login` themselves.

### Notebook source format

Keep notebooks as `.py` files in source control and deploy them:

```python
# %% [markdown]
# # Monthly scoring

# %% [parameters]
period = "2026-11"
model_version = "3"

# %%
import mlflow
mlflow.autolog(disable=True)
```

- `# %%` starts a code cell, `# %% [markdown]` a markdown cell, `# %% [parameters]` the parameter cell.
- Parameters arrive as strings. Cast them in the notebook.
- A `%%configure` cell must be the first cell. In pipeline runs a `%%configure` that is not first fails the run. `deploy --native on` (the default) adds the native execution engine setting for you.
- Libraries: use what the runtime ships, or attach an Environment item. Inline `%pip install` is turned off by default in pipeline runs and is not recommended for scheduled work.

### A run's status is not its result

| What the API says | What it means |
|---|---|
| `Completed` | The notebook ran to its end. A notebook that catches its own exceptions also completes. |
| `Failed` | A cell raised, or the session could not start. |
| `Cancelled` | Someone cancelled it. The status of a cancelled run has not been verified here across API forms, which is one more reason not to rely on status alone. |
| `Deduped` | An identical run was already in progress. |

Every notebook therefore ends, in its own cell and outside any `try`, with:

```python
notebookutils.notebook.exit(json.dumps(summary))     # strings only
```

and writes the same summary to a file or table in the lakehouse. The caller decides success from the summary (rows written, checks failed), not from `Completed`.

### One period, one command

A scoring pipeline that will run every month should take the period as its only required input.

1. **One setting.** Every stage reads the same `period` parameter. Nothing else in the code names a month.
2. **Source coverage check first.** Stage zero confirms that every source table holds data through the end of the period (max date, row count against the previous period). Scoring an unfinished month is the most common silent failure. If the check fails, the run stops before anything is written.
3. **Stages are separate notebooks** (sources, features, score, report), each idempotent for a period: it replaces that period's rows and leaves earlier periods untouched.
4. **A run record.** Write one JSON document per run (period, stage, job ID, status, summary) to the lakehouse, so a failed chain can resume at the failed stage instead of starting over.
5. **History is checked, not trusted.** After writing a new period, assert that earlier periods' row counts and score totals in the output table are unchanged.

A chain can be driven from a terminal with the script above, or from inside Fabric by a driver notebook that calls each stage with `notebookutils.notebook.run(name, timeout_seconds, {"period": period})` and stops at the first stage whose exit summary reports a failed check. The in-Fabric driver does not depend on a local sign-in that expires.

### Prove a refactor with a side-by-side run

Before trusting a rebuilt pipeline, rerun a period that already has saved results into **side tables** (a suffix parameter such as `_rt` appended to every output table name) and compare each table with the original: row counts, key sets, and column-by-column equality on the join. Explain every difference before dropping the side tables. Two differences that are expected and harmless:

- Algorithms that depend on row order (k-means, some samplers) can differ between runs even with a fixed seed, because Spark does not guarantee row order. Sort before fitting if the result must be reproducible.
- Tie-breaks between otherwise identical rows can swap labels between them.

## Late-arriving data

Source systems add records for past periods after the period has closed. A score computed on the first of the month and the same score recomputed three weeks later can differ. Decide which one is the record: freeze each period's feature rows when they are scored, and measure, once, how much a rebuild a few weeks later would change them.

## Inventory and cleanup

Every `mlflow.set_experiment` and `mlflow.register_model` creates a workspace item. Design work leaves many behind.

```bash
az rest --method get --resource https://api.fabric.microsoft.com \
  --url "https://api.fabric.microsoft.com/v1/workspaces/<workspace-id>/mlExperiments" \
  --query "value[].{name:displayName, id:id}" --output table

az rest --method get --resource https://api.fabric.microsoft.com \
  --url "https://api.fabric.microsoft.com/v1/workspaces/<workspace-id>/mlModels" \
  --query "value[].{name:displayName, id:id}" --output table
```

- Both lists page with a continuation token.
- Item create, read, update and delete for experiments and models do not support service principals or managed identities; use a user sign-in.
- A registered model's display name cannot be changed after creation; an experiment's can.
- Deleting is permanent with `hardDelete=true`. List first, show the user what would be deleted, and delete only what they confirm.
- Keep a catalog table in the lakehouse (table name, what it is, built by which notebook, row count, last period) and register every table the project writes. An unregistered table is a table nobody will dare delete.

## Capacity

Spark jobs in every workspace on a capacity share its cores. A job that takes the burst limit slows everyone, including people reading reports.

- Run on the workspace's default (starter) pool. Ask before creating a custom pool or changing workspace Spark settings.
- One heavy job at a time. Queue stages; do not fan out wide.
- Read the pool limits before assuming them: `GET /v1/workspaces/{workspaceId}/spark/settings`.
- The native execution engine speeds Spark SQL and DataFrame work on Parquet and Delta. It is set per session in the first cell; do not turn it on at workspace level for a workspace others use, and rerun with it off if a job fails inside a native writer. Unsupported operations fall back to the standard engine on their own.
- Model training on the driver uses the driver's cores only. More executors do not speed up scikit-learn.

## Model endpoints

Model endpoints serve a registered model version for on-demand scoring. They are in preview.

- Activate a version from the model item or through the REST API ([rest-api.md](rest-api.md#model-endpoints)).
- Supported: models with a column-based signature (Keras, LightGBM, Sklearn, XGBoost and AutoML-trained models are named). Not supported: tensor-based signatures, or no signature.
- Up to 5 active versions per model. Set a default version that is active, or calls to the default endpoint fail.
- Auto sleep is on by default: a version idles after 5 minutes without requests and the next call waits for it to wake.
- Billing is per active version per second per node (5 CU seconds), including while active and idle. It appears in the Capacity Metrics app as "Model Endpoint".
- A periodic list does not need an endpoint. Deactivate versions that are not in use.

## Terminal write

This mode is complete when the job reached a terminal status **and** you read the notebook's exit summary, or when the item operation returned success and you read the item back. For a delete, list again and show it is gone.

## Rules

### MUST

- End every job notebook with an exit summary and decide success from it.
- Check source coverage before scoring a period.
- Keep earlier periods' rows unchanged, and check that they are.
- List before deleting, and delete only what the user confirmed.

### PREFER

- `.py` sources in source control, deployed by script.
- An in-Fabric driver notebook for chains that run unattended.
- Side tables and a table-by-table comparison when a pipeline changes.

### AVOID

- Long-lived interactive sessions for heavy work.
- Custom pools or workspace-level Spark settings without asking.
- Treating `Completed` as success.
- Leaving an endpoint active for a model that is scored monthly.
