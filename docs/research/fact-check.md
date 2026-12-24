# Fact check: Data Science in Microsoft Fabric

Checked 2026-12-24 against Microsoft documentation. "(upd. DATE)" is the page's `updated_at` metadata. No Fabric or Azure commands were run for this file, so nothing here is tested behavior. What was run is in [../TESTED.md](../TESTED.md).

URL shorthands:
- `LEARN` = https://learn.microsoft.com/en-us/fabric
- `REST` = https://learn.microsoft.com/en-us/rest/api/fabric

## 1. REST APIs for MLExperiment and MLModel

Base: `https://api.fabric.microsoft.com/v1/workspaces/{workspaceId}`

| Op | MLModel | MLExperiment | Permission |
|---|---|---|---|
| List | `GET /mlModels` | `GET /mlExperiments` | viewer workspace role |
| Create | `POST /mlModels` | `POST /mlExperiments` | contributor workspace role |
| Get | `GET /mlModels/{mlModelId}` | `GET /mlExperiments/{mlExperimentId}` | read on item |
| Update | `PATCH /mlModels/{mlModelId}` | `PATCH /mlExperiments/{mlExperimentId}` | read and write on item |
| Delete | `DELETE /mlModels/{mlModelId}[?hardDelete=true]` | same pattern | write on item |

- Create body: `displayName` (required), `description` (max 256), `folderId`, `sensitivityLabelSettings`. Returns 201, or 202 (LRO: `Location`, `x-ms-operation-id`, `Retry-After`). So create **can** be long-running. "This API does not support create ... with definition." REST/mlmodel/items/create-ml-model and REST/mlexperiment/items/create-ml-experiment (upd. 2026-12-23)
- Item definitions are not supported for either type. REST/articles/item-management/item-management-overview (upd. 2026-12-01)
- Scopes: create/update/delete `MLModel.ReadWrite.All` or `Item.ReadWrite.All`; get also accepts `.Read.All`; list needs `Workspace.Read.All` or `Workspace.ReadWrite.All`. Experiments use `MLExperiment.*`.
- **Service principals and managed identities: not supported** for item CRUD (verified on create, get/list/update/delete pages fetched).
- MLModel update takes only `description`; "MLModel display name cannot be changed." REST/mlmodel/items/update-ml-model (upd. 2026-12-23)
- MLExperiment update takes `displayName` and `description`. REST/mlexperiment/items/update-ml-experiment (upd. 2026-12-23)
- Experiment get/list returns `properties.mlFlowExperimentId`. REST/mlexperiment/items/get-ml-experiment (upd. 2026-12-23)
- List paginates with `continuationToken`; also `recursive`, `rootFolderId`. REST/mlmodel/items/list-ml-models (upd. 2026-12-23)
- Throttling on create/update/delete pages: 200 calls/min API limit (checked for MLModel create/update/delete, experiment update/delete).

### Endpoint APIs
Paths are under `/mlmodels/{modelId}` (lower-case `mlmodels`). Pages upd. 2026-09-15.

| Op | Call |
|---|---|
| Activate version | `POST /endpoint/versions/{name}/activate` (LRO) |
| Deactivate version | `POST /endpoint/versions/{name}/deactivate` (LRO) |
| Deactivate all | `POST /endpoint/versions/deactivateAll` (LRO) |
| Score default | `POST /endpoint/score` |
| Score version | `POST /endpoint/versions/{name}/score` (200 or 202) |
| Set default version | `PATCH /endpoint` `{"defaultVersionAssignmentBehavior":"StaticallyConfigured","defaultVersionName":"1"}` |
| Update version | `PATCH /endpoint/versions/{name}` `{"scaleRule":"AllowScaleToZero"}` (or `AlwaysOn`) |

- Score body:
```json
{"formatType": "dataframe", "orientation": "values", "inputs": [[1, 2, 3]]}
```
  `orientation`: split, values, record, index, table. Response: `formatType`, `orientation`, `predictions`.
- Permission: write on the MLModel. Scopes `MLModel.ReadWrite.All` or `Item.ReadWrite.All`. **Users, service principals and managed identities are all supported** (unlike item CRUD).
- Version status enum: Deactivated, Activating, Deactivating, Active, Failed.
- Sources: REST/mlmodel/endpoint/ + `activate-ml-model-endpoint-version`, `deactivate-ml-model-endpoint-version`, `deactivate-all-ml-model-endpoint-versions`, `score-ml-model-endpoint`, `score-ml-model-endpoint-version`, `update-ml-model-endpoint`, `update-ml-model-endpoint-version`. Index: REST/mlmodel/endpoint (upd. 2025-07-16)
- Doc inconsistencies: REST enum says `Deactivated`, the how-to says "Inactive", and REST sample responses show `"Running"`, which is in neither. The REST endpoint pages fetched carry no preview note; the how-to page says preview (item 5).

NOT CONFIRMED: exact paths of the Get Endpoint / Get Version / List Versions operations (listed in the index, pages not fetched).

## 2. MLflow in notebooks

- Fabric calls `mlflow.autolog()` when you open a Data Science notebook; configuration happens on `import mlflow`. Autologging is **on by default**. LEARN/data-science/mlflow-autologging (upd. 2026-11-30)
- Defaults listed: `log_models=True`, `log_model_signatures=True`, `log_datasets=True`, `log_traces=True`, `log_input_examples=False`, `exclusive=True`, `disable=False`, `silent=True`.
- Session off: `mlflow.autolog(disable=True)`. To allow custom logging alongside it: `exclusive=False`. Same source.
- Workspace off (admin): Workspace settings > Data Engineering/Science > Spark settings > Automatic log > turn off "Automatically track machine learning experiments and models" > Save. Same source.
- `mlflow.set_experiment(name)` creates the machine learning experiment item if it doesn't exist. LEARN/data-science/machine-learning-experiment (upd. 2026-11-30)
- `mlflow.register_model(model_uri, "name")` creates the ML model if it doesn't exist. LEARN/data-science/machine-learning-model (upd. 2026-11-30)
- Tags: names <= 250 chars, values <= 5000 chars, non-empty; prefixes `synapseml`, `mlflow`, `trident` are restricted. machine-learning-experiment page.
- Tracking URI: same-workspace logging needs no configuration. Cross-workspace (needs `synapseml-mlflow`, write permission on target):
```python
os.environ["MLFLOW_TRACKING_URI"] = f"sds://api.fabric.microsoft.com/v1/workspaces/{target_workspace_id}/mlflow"
```
  LEARN/data-science/machine-learning-cross-workspace-logging (upd. 2026-11-30). Limits there: no cross-workspace lineage, no item snapshots, LLMs not supported.
- MLflow 3: Fabric supports up to 3.1; notebooks ship 2.x by default; upgrading needs the workspace on the new ML tracking experience. LEARN/data-science/mlflow-3-overview (upd. 2026-11-30)

NOT CONFIRMED: any documented limit on experiment/run/model name length or on counts; the literal value of the preconfigured tracking URI.

## 3. PREDICT

Source for all unless noted: LEARN/data-science/model-scoring-predict (upd. 2026-11-30)

```python
from synapse.ml.predict import MLFlowTransformer
model = MLFlowTransformer(inputCols=test.columns, outputCol='predictions',
                          modelName='diabetes-model', modelVersion=1)
model.transform(test)
```
Spark SQL route (the page builds the transformer object first):
```python
from pyspark.ml.feature import SQLTransformer
SQLTransformer().setStatement(
  f"SELECT PREDICT('{model_name}/{model_version}', {','.join(features)}) as predictions FROM __THIS__")
```
UDF route:
```python
my_udf = model.to_udf()
test.withColumn("PREDICT", my_udf(*[col(f) for f in features]))
```
- Flavors: CatBoost, Keras, LightGBM, ONNX, Prophet, PyTorch, Sklearn, Spark, Statsmodels, TensorFlow, XGBoost.
- Limits: model must be saved in MLflow format **with signatures populated**; no **multi-tensor** inputs or outputs. (The docs say "multi-tensor", not "multi-output".)
- The ML model item page offers "Apply this version" (wizard or copy code). Same source and machine-learning-model page.
- Low-code AutoML in Spark mode doesn't log input/output schema for Spark-based models, so PREDICT can't be used with them. LEARN/data-science/low-code-automl (upd. 2026-11-30)

NOT CONFIRMED: MLFlowTransformer parameters beyond the four shown; whether `spark.synapse.ml.predict.enabled` is required (seen only in a search excerpt of a tutorial, not the PREDICT page); a list of unsupported column data types.

## 4. AutoML (FLAML)

- Import `from flaml import AutoML`. Prerequisite: Runtime 1.3 or higher. LEARN/data-science/how-to-use-automated-machine-learning-fabric (upd. 2026-11-30)
- Preinstalled: `flaml 2.7.0.post1` in Runtime 1.3 and 2.0 (see item 7 sources).
```python
from flaml.automl.spark.utils import to_pandas_on_spark
df_automl = to_pandas_on_spark(train_data)
automl.fit(dataframe=df_automl, label='Exited', isUnbalance=True, **settings)
```
- NumPy: `X_train`/`y_train`; pandas: either form; pandas-on-Spark: `dataframe` + `label`. Parallel trials on pandas: `automl.fit(X_train, y_train, n_concurrent_trials=4, use_spark=True)`. LEARN/data-science/python-automated-machine-learning-fabric (upd. 2026-11-30)
- `fit` accepts `task`, `metric`, `time_budget` (seconds, -1 = none), `estimator_list`, `use_spark` (default False, no GPU with it), `n_concurrent_trials` (default 1, marked "[In preview]"; > 1 needs Spark or Ray), `split_type`, `eval_method` (auto, cv, holdout), `split_ratio` (0.1), `n_splits` (5), `X_val`/`y_val`, `groups`, `mlflow_logging`, `mlflow_exp_name`, `force_cancel`. https://microsoft.github.io/FLAML/docs/reference/automl/automl/ (no date)
- `split_type`: classification `auto` (stratified), `stratified`, `uniform`, `time`, `group`; regression `auto` (uniform), `uniform`, `time`, `group`; forecasting `auto`/`time`; ranking `auto`/`group`; or a splitter object (sklearn KFold-style `split`/`get_n_splits`, with `eval_method="cv"`). Same source.
- `time` assumes data is sorted by timestamp. https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/ (no date)
- `groups`: array the length of `y_train` with group labels, or group counts summing to that length.
- `mlflow_logging`: constructor default True (`fit` default None defers to it); False also disables Fabric history collection. FLAML reference.
- `to_pandas_on_spark(df, index_col=None, default_index_type="distributed-sequence")`. https://microsoft.github.io/FLAML/docs/reference/automl/spark/utils/
- Low-code wizard: start from an experiment, model or notebook item; data from a lakehouse table or CSV/XLS/XLSX/JSON file; tasks Regression, Binary, Multi-class, Forecasting; modes Quick Prototype, Interpretable, Best Fit, Custom; "Train Multiple Models Simultaneously" (pandas) or "Sequentially Using Spark"; generates a notebook. low-code-automl page.
- **The low-code wizard page documents no data-split options**.
- Tune:
```python
from flaml import tune
analysis = tune.run(evaluate_config, config=space, metric="score", mode="min",
                    num_samples=-1, time_budget_s=10, use_spark=True)
analysis.best_config
```
  LEARN/data-science/hyperparameter-tuning-fabric (upd. 2026-11-30). The page notes that with autologging, no metrics are logged for XGBoost, LightGBM, Spark and SynapseML models.
- Caveat: microsoft.github.io/FLAML documents upstream FLAML, not the exact build Fabric ships.

NOT CONFIRMED: split options in the wizard.

## 5. ML model endpoints

Source: LEARN/data-science/model-endpoints (upd. 2026-11-30)

- **Preview.** A tenant setting for ML model endpoints is enabled by default; admins can turn it off.
- Activate from the UI or the REST API (item 1).
- Flavors "including Keras, LightGBM, Sklearn, and XGBoost"; AutoML-trained models supported. **Not** supported: tensor-based schemas or no schema.
- Statuses: Inactive, Activating, Active, Deactivating, Failed.
- A default version must be set to an active version, or calls to the default endpoint fail.
- Auto sleep is on by default; idle after 5 minutes without requests; wake-up adds a short delay. Turning it off is suggested for production.
- Max 5 active versions per model; scales up to 3 nodes.
- Billing: 1 endpoint version per second per node = 5 CU seconds; billed even while active and idle. Capacity Metrics operation "Model Endpoint"; bill item "ML Model Endpoint Capacity Usage CU"; background operation; rates subject to change. (The page's example table has figures that look internally inconsistent; quote the 5 CU-s rate, not the table.)

NOT CONFIRMED: request size, rate or timeout limits.

## 6. SynapseML

- "SynapseML (Synapse Machine Learning) is preinstalled on Microsoft Fabric." LEARN/data-science/install-synapseml (upd. 2026-11-30)
- Versions preinstalled: 1.1.3 (Runtime 1.3), 1.1.3+spark4.1 (Runtime 2.0). Runtime release notes, item 7.
- Import `from synapse.ml.lightgbm import LightGBMClassifier` (also `LightGBMRegressor`, `LightGBMRanker`). Example:
```python
LightGBMClassifier(objective="binary", featuresCol="features", labelCol="Bankrupt?",
                   isUnbalance=True, dataTransferMode="bulk")
```
  Prerequisite: Runtime 1.3 or later. LEARN/data-science/how-to-use-lightgbm-with-synapseml (upd. 2026-11-30)
- Features must be assembled into a vector column (`VectorAssembler`). Same source.
- Overriding the version uses `%%configure -f` with `spark.jars.packages`; the page says `%%configure` has "limited official support" and recommends an Environment. install-synapseml page.
- **Stale table:** that page's compatibility table stops at Runtime 1.3 and lists 1.0.4-1.0.8, although 1.3 and 2.0 ship 1.1.3. Don't copy its version pins.

NOT CONFIRMED: further Fabric-specific LightGBM caveats (the overview page LEARN/data-science/lightgbm-overview has none).

## 7. Runtimes

| | Runtime 1.3 | Runtime 2.0 |
|---|---|---|
| Status | EOSA; LTS from 2026-10-01 for six months | GA, default |
| Spark | 3.5 (3.5.5) | 4.1 |
| Python | 3.11 | 3.13 |
| Delta | 3.2 | 4.2 |

- "New workspaces and environment items use Runtime 2.0, the latest GA and default runtime." LEARN/data-engineering/runtime (upd. 2026-10-23)
- Support: 2.0 to 2028-08-31; 1.3 through March 2027. LEARN/data-engineering/lifecycle (upd. 2026-09-18)
- Delta 4.x features are experimental and Spark-only. LEARN/data-engineering/runtime-2-0 (upd. 2026-12-05)
- The What's New page's August 2026 entry says 2.0 "remains opt-in until its planned default rollout"; the runtime page (later) says it is the default.

Library versions, from Microsoft's GitHub release files (**outside the listed doc domains**; a snapshot that changes often): https://github.com/microsoft/synapse-spark-runtime (`Fabric/Runtime 2.0 (Spark 4.1)/`, `Fabric-Python313-CPU.yml`, `Official-Spark4.1-default-2026-10-19.1-rc.1.md`; Runtime 1.3 `Fabric-Python311-CPU.yml`, `Official-Spark3.5-default-2026-10-26.2-rc.1.md`)

| Package | 1.3 | 2.0 |
|---|---|---|
| mlflow-skinny | 2.12.2 | 2.22.0 |
| flaml | 2.7.0.post1 | 2.7.0.post1 |
| scikit-learn | 1.2.2 | 1.6.1 |
| lightgbm | 4.3.0 | 4.6.0 |
| xgboost | 2.0.3 | 2.1.4 |
| synapseml | 1.1.3 | 1.1.3+spark4.1 |
| synapseml-mlflow | 1.0.31 | 2.0.4 |
| semantic-link-sempy | 0.11.3 | 0.14.1 |
| catboost | 1.2.3 | 1.2.10 |
| pytorch / transformers / networkx | 2.2.1 / 4.37.2 / 3.1 | not in the Python list |

NOT CONFIRMED: Runtime 1.2's retirement date (absent from the lifecycle page as read).

## 8. Native execution engine

Source: LEARN/data-engineering/native-execution-engine-overview (upd. 2026-12-07)

- GA; Runtimes 1.3 and 2.0; Parquet, Delta, CSV, JSON.
- First cell, before the session starts (restart if already running):
```
%%configure
{"conf": {"spark.native.enabled": "true"}}
```
- Environment: Spark compute > Acceleration > Enable native execution engine > Save and Publish. Spark job definitions: set the Spark property.
- Per query off: `spark.conf.set('spark.native.enabled','false')` or `SET spark.native.enabled=FALSE`.
- Unsupported work falls back to the JVM automatically (Spark Advisor alerts; `df.explain()` shows `Transformer` / `NativeFileScan` nodes).
- Limits: no Structured Streaming, XML or ANSI mode; no storage access through managed private endpoints; some Python-object libraries and deeply nested types may fall back; date filter type mismatch. Runtime 1.3-only issues (fixed in 2.0) involve decimal-to-float cast, timezone config, `round()`, `map()` duplicate keys, `collect_list`/`collect_set`.
- Operator support list: the page points to Apache Gluten's documentation.

NOT CONFIRMED: a Fabric-hosted full list of unsupported operators.

## 9. Semantic link (sempy)

- Available by default in Fabric Runtime 1.2+ (no install); update with `%pip install -U semantic-link`; Fabric only. LEARN/data-science/semantic-link-overview (upd. 2026-09-02)
```python
import sempy.fabric as fabric
fabric.list_datasets()
fabric.list_measures(model, workspace=ws)
df = fabric.read_table(model, table)
fabric.evaluate_measure(model, measure, ["'Customer'[State]", "Calendar[Date]"], filters={...})
fabric.evaluate_dax(model, """EVALUATE ...""")
```
- Also `list_tables(model, include_columns=True)`; `%load_ext sempy` then `%%dax "Model" -w "Workspace"`.
- `read_table` and `evaluate_dax` use XMLA (read access needed); `evaluate_measure` doesn't by default. Billed as interactive operations. Default workspace: the attached lakehouse's, else the notebook's.
- Source: LEARN/data-science/read-write-power-bi-python (upd. 2026-11-30)

## 10. Run a notebook as a job via REST

**The current reference documents the notebook-specific form:** `parameters` is a top-level array and the URL is `notebooks/{id}/jobs/execute/instances?beta=false`. The older form, `items/{id}/jobs/instances?jobType=RunNotebook` with parameters under `executionData`, still works (see ../TESTED.md) and is what this repository's script sends.

```http
POST https://api.fabric.microsoft.com/v1/workspaces/{workspaceId}/notebooks/{notebookId}/jobs/execute/instances?beta=false
```
```json
{"parameters": [{"name": "param1", "value": "value1", "type": "Text"}],
 "executionData": {"compute": "Spark",
   "computeConfiguration": {"highConcurrencyModeOptions": {"enabled": true, "sessionTag": "userInputSessionTag"}}}}
```
- Returns 202 with `Location` and `Retry-After` (wait at least that long before polling). Scopes `Notebook.Execute.All` or `Item.Execute.All`; service principals supported.
- Types: Text, Integer, Number, Boolean, DateTime, Guid, VariableReference, Automatic. Names must match the parameter cell's casing.
- `compute`: Spark, Jupyter, DataWarehouse; must match the notebook. Spark `computeConfiguration` includes driver/executor sizing, `sparkProperties`, `defaultLakehouse`, `attachedEnvironment`, `instancePool`, high concurrency.
- Source: REST/notebook/background-jobs/run-on-demand-notebook (upd. 2026-09-15). The page calls `beta=false` the release version of a beta due for deprecation on 2028-04-01.
- Generic form: `POST .../items/{itemId}/jobs/{jobType}/instances` (query-parameter form still supported). REST/core/job-scheduler/run-on-demand-item-job (upd. 2026-12-15)
- Poll and read exit value:
```http
GET .../workspaces/{workspaceId}/notebooks/{notebookId}/jobs/execute/instances/{jobInstanceId}?beta=true
```
  `status`: NotStarted, InProgress, Completed, Failed, Cancelled, Deduped. Exit value is at **`properties.exitValue`**. This GET is **beta, "not recommended for production use"**. REST/notebook/background-jobs/get-notebook-job-instance(beta) (upd. 2026-09-15)
- The how-to LEARN/data-engineering/notebook-public-api (upd. 2026-08-04) still shows `?jobType=RunNotebook` and a top-level `exitValue`, so the docs disagree.
- Exit: `notebookutils.notebook.exit("value")`. Strings only; don't call inside try/except (it won't take effect); put it in its own cell. LEARN/data-engineering/notebookutils/notebookutils-notebook-run (upd. 2026-11-23)
- `%%configure`: first cell (else restart needed). In pipeline runs, a `%%configure` that isn't first **fails the run**. Ignored by `notebookutils.notebook.run`. LEARN/data-engineering/author-execute-notebook (upd. 2026-11-23)
- `%pip`: inline installs are "turned off by default in pipeline runs and aren't recommended"; the pipeline activity parameter `_inlineInstallationEnabled=True` enables them. Recommended: an Environment item (Full mode for pipelines/scheduled runs: publish 3-6 min, +1-3 min session start). LEARN/data-engineering/library-management (upd. 2026-12-14)

NOT CONFIRMED: how `%pip install` or `%%configure` behave specifically in REST on-demand runs (docs speak of pipeline runs).

## 11. Graph

### (a) GraphFrames
- Not listed in the Runtime 1.3 or 2.0 package lists (item 7 GitHub files); `spark-graphx` is listed.

NOT CONFIRMED: any Fabric documentation saying GraphFrames is or isn't preinstalled. Word it as "not in the published package lists".

### (b) Graph in Microsoft Fabric
- GA announced 2026-06-03: https://community.fabric.microsoft.com/t5/Fabric-Updates-Blog/Graph-in-Fabric-Generally-Available/ba-p/5190748 (Microsoft blog, not learn). The What's New archive lists June 2026 (seen via search excerpt only): LEARN/fundamentals/whats-new-archive
- Item type `GraphModel` (also `GraphQuerySet`). `POST .../workspaces/{workspaceId}/graphModels`; supports definitions (`graphType.json`, `graphDefinition.json`, `dataSources.json`, `stylingConfiguration.json`, `.platform`); LRO; contributor; `Item.ReadWrite.All`; service principals supported. **That REST page still says "GraphModel item is currently in Preview"**, conflicting with the GA announcement. REST/graphmodel/items/create-graph-model (upd. 2026-12-23)
- Other operations: get, list, update, delete, get/update definition, Execute Query (beta), Get Queryable Graph Type (beta). REST/graphmodel/items (upd. 2026-02-04)
- **Built-in algorithms: no list found.** The overview and LEARN/graph/graph-database (upd. 2026-06-24) say "built-in graph analytics algorithms" without naming any, and the limitations page says named procedure `CALL` statements aren't supported. Don't claim PageRank, community detection, etc. for Fabric Graph.
- Query language GQL; data from OneLake and mirrored databases; no GQL writes (INSERT/UPDATE/DELETE); no result export; no direct Power BI connection; `ALL SHORTEST` unsupported (`ANY SHORTEST` is); results truncated at 64 MB; 20-minute query timeout; about 2 billion nodes+edges; incremental load is append-only. LEARN/graph/limitations (upd. 2026-12-01)
- Billing: capacity CUs; compute pauses after about 20 minutes idle; storage minimum 100 GB billed at OneLake Cache rate; meters "Graph capacity usage CU" and "OneLake Cache". LEARN/graph/overview (upd. 2026-12-01)
- Regions: Australia East, Australia Southeast, Brazil South, Canada Central, Central India, Central US, East Asia, East US, East US 2, France Central, Germany West Central, Israel Central, Italy North, Japan East, Japan West, Korea Central, Mexico Central, North Central US, North Europe, Norway East, Poland Central, South Africa North, South Central US, Southeast Asia, South India, Spain Central, Sweden Central, Switzerland North, Switzerland West, UAE North, UK South, UK West, West Europe, West US, West US 2, West US 3. Same source.

## 12. MLflow model signatures

```python
from mlflow.models import infer_signature
signature = infer_signature(X_test, model.predict(X_test))
```
- DataFrames and dicts give **column-based** schemas; NumPy arrays give **tensor-based** schemas. Pass `signature=` to `log_model`; `set_signature` adds one afterwards. https://mlflow.org/docs/latest/ml/model/signatures/ (no date)
- PREDICT requires a populated signature and rejects multi-tensor inputs/outputs (item 3). It does not say column-based is mandatory.
- Endpoints reject tensor-based schemas and models with no schema (item 5). The REST sample error is "Tensor-based models are not supported yet."
- **Trap:** the cross-workspace logging page's example calls `infer_signature` on NumPy arrays, giving a tensor schema that an endpoint would reject. For Fabric serving, fit and infer on a pandas DataFrame. (This last sentence is an inference from the two docs, not tested.)

NOT CONFIRMED: a Fabric statement that PREDICT needs column-based (rather than single-tensor) signatures.
