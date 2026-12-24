# REST reference: ML experiments, ML models, endpoints and notebook jobs

Base URL: `https://api.fabric.microsoft.com/v1/workspaces/{workspaceId}`. Token audience: `https://api.fabric.microsoft.com`. With the Azure CLI, always pass `--resource https://api.fabric.microsoft.com` to `az rest`.

Checked against Microsoft's REST documentation in December 2026. Where the documentation disagrees with itself, both forms are shown and the one exercised by this repository's script is marked.

## ML experiment and ML model items

| Operation | ML model | ML experiment |
|---|---|---|
| List | `GET /mlModels` | `GET /mlExperiments` |
| Create | `POST /mlModels` | `POST /mlExperiments` |
| Get | `GET /mlModels/{id}` | `GET /mlExperiments/{id}` |
| Update | `PATCH /mlModels/{id}` | `PATCH /mlExperiments/{id}` |
| Delete | `DELETE /mlModels/{id}` (`?hardDelete=true` to skip the recycle step) | `DELETE /mlExperiments/{id}` |

- Create body: `{"displayName": "...", "description": "..."}` (description up to 256 characters; optional `folderId`). The response is `201`, or `202` with `Location` and `Retry-After` headers: treat create as a long-running operation and poll.
- Neither type supports item definitions. Runs, metrics, artifacts and model versions are reached through MLflow in a notebook, not through these endpoints.
- Update: a model accepts only `description`; its display name cannot be changed. An experiment accepts `displayName` and `description`.
- An experiment's response includes `properties.mlFlowExperimentId`.
- Lists page with `continuationToken`.
- Identities: **users only**. Service principals and managed identities are not supported for these item operations.
- Scopes: `MLModel.ReadWrite.All` / `MLExperiment.ReadWrite.All` or `Item.ReadWrite.All`; read operations also accept the `.Read.All` forms; lists need `Workspace.Read.All`.

In practice you rarely create these items through REST: `mlflow.set_experiment(name)` and `mlflow.register_model(uri, name)` create them from a notebook. Use REST for inventory, descriptions and deletion.

## Model endpoints

Paths are under `/mlmodels/{modelId}` (lower case in the documentation). Preview.

| Operation | Call |
|---|---|
| Activate a version | `POST /mlmodels/{modelId}/endpoint/versions/{versionName}/activate` (long-running) |
| Deactivate a version | `POST /mlmodels/{modelId}/endpoint/versions/{versionName}/deactivate` (long-running) |
| Deactivate all | `POST /mlmodels/{modelId}/endpoint/versions/deactivateAll` (long-running) |
| Score the default version | `POST /mlmodels/{modelId}/endpoint/score` |
| Score a named version | `POST /mlmodels/{modelId}/endpoint/versions/{versionName}/score` |
| Set the default version | `PATCH /mlmodels/{modelId}/endpoint` with `{"defaultVersionAssignmentBehavior": "StaticallyConfigured", "defaultVersionName": "1"}` |
| Scale rule | `PATCH /mlmodels/{modelId}/endpoint/versions/{versionName}` with `{"scaleRule": "AllowScaleToZero"}` or `"AlwaysOn"` |

Score request:

```json
{"formatType": "dataframe", "orientation": "values", "inputs": [[1.0, 2.0, 3.0]]}
```

`orientation` is one of `split`, `values`, `record`, `index`, `table`. The response carries `formatType`, `orientation` and `predictions`.

- Users, service principals and managed identities are supported for endpoint operations.
- A model with a tensor-based signature is rejected ("Tensor-based models are not supported yet"). Log models with a signature inferred from a pandas DataFrame.
- Version status names differ between documentation pages (`Deactivated` or `Inactive`; `Active` or `Running`). Compare case-insensitively and treat anything other than an active state as not ready.

## Running a notebook as a job

There are two forms. The first is the one this repository's script sends and the one that was run (`docs/TESTED.md`); its URL is in the job scheduler documentation, and its body, with parameters under `executionData`, is the older shape that current reference pages no longer show. The second is the form the current notebook reference documents; it was not run here.

### Generic job scheduler form (used by `scripts/fabric_notebook_job.py`, tested)

```http
POST /items/{notebookId}/jobs/instances?jobType=RunNotebook
```

```json
{"executionData": {"parameters": {"period": {"value": "2026-12", "type": "string"}}}}
```

- `202 Accepted` with a `Location` header whose last segment is the job instance ID.
- Poll: `GET /items/{notebookId}/jobs/instances/{jobInstanceId}`; `status` is one of `NotStarted`, `InProgress`, `Completed`, `Failed`, `Cancelled`, `Deduped`.
- Cancel: `POST /items/{notebookId}/jobs/instances/{jobInstanceId}/cancel`.

### Notebook-specific form (documented, not run here)

```http
POST /notebooks/{notebookId}/jobs/execute/instances?beta=false
```

```json
{"parameters": [{"name": "period", "value": "2026-12", "type": "Text"}],
 "executionData": {"compute": "Spark"}}
```

- Parameter types: `Text`, `Integer`, `Number`, `Boolean`, `DateTime`, `Guid`, `VariableReference`, `Automatic`. Names must match the parameter cell's casing.
- `executionData.computeConfiguration` can carry Spark properties, a default lakehouse, an attached environment and high-concurrency options.
- Reading the exit value: `GET /notebooks/{notebookId}/jobs/execute/instances/{jobInstanceId}?beta=true` returns it at `properties.exitValue`. That read is marked beta and not recommended for production, which is one more reason to also write the notebook's summary to the lakehouse.
- Scopes: `Notebook.Execute.All` or `Item.Execute.All`. Service principals are supported.

Honour `Retry-After` on every `202` and `429`.

## Creating and updating a notebook from source

```http
POST /notebooks                              {"displayName": "...", "definition": {...}}
POST /notebooks/{notebookId}/updateDefinition {"definition": {...}}
```

```json
{"format": "ipynb",
 "parts": [{"path": "notebook-content.ipynb", "payload": "<base64 of the .ipynb>", "payloadType": "InlineBase64"}]}
```

Both can answer `202`; poll the `Location` URL until `status` is `Succeeded` or `Failed`. The default lakehouse is set in the notebook's own metadata:

```json
{"dependencies": {"lakehouse": {"default_lakehouse": "<lakehouse-id>", "default_lakehouse_name": "<name>",
  "default_lakehouse_workspace_id": "<workspace-id>", "known_lakehouses": [{"id": "<lakehouse-id>"}]}}}
```

## Workspace Spark settings (read before assuming pool limits)

```http
GET /spark/settings
```

Returns the default pool, its node and executor limits, and the runtime version of the workspace's default environment.

## Graph items

`POST /graphModels` creates a graph model item (definition parts `graphType.json`, `graphDefinition.json`, `dataSources.json`, `stylingConfiguration.json`). Query execution endpoints are marked beta. See [graph-features.md](graph-features.md) before reaching for a graph item to build model inputs.
