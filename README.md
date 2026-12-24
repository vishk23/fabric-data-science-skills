# Fabric Data Science Skills

Agent skills for the **Data Science workload in Microsoft Fabric**: training, validating, registering and scoring machine learning models on lakehouse data, and running that work as repeatable notebook jobs.

They follow the conventions of [microsoft/skills-for-fabric](https://github.com/microsoft/skills-for-fabric) (one skill per workload, a mode dispatcher, references read on demand) and are meant to sit beside it. That collection covers Spark, SQL, Eventhouse, Power BI and more; at the time of writing it has no skill for experiments, models, AutoML or PREDICT. This repository fills that gap and is offered for adoption there.

## What an agent can do with it

- Frame a prediction problem and **split the data forward in time with an embargo**, instead of the shuffled split most tools default to.
- Train models in a Fabric notebook, **log runs by hand to an MLflow experiment**, and **register** the chosen model with a column-based signature.
- Run **AutoML (FLAML) with a time-aware custom splitter**, and check that the tool actually used it.
- **Score a table with PREDICT** three ways and prove the registry returns the same numbers as the fitted model.
- **Run notebooks as jobs** from a terminal with parameters, and decide success from the notebook's own summary rather than the job status.
- Turn relationships (households, shared payees, device networks) into **graph features** with as-of discipline.
- Quote results with **entity-level bootstrap intervals** and a **concentration check**.

## Contents

```
skills/datascience-cli/
  SKILL.md                     mode dispatcher: evaluation, authoring, scoring, operations
  references/
    evaluation.md              forward validation, leakage, sealed tests, intervals, calibration
    authoring.md               MLflow experiments, training, signatures, registration
    automl.md                  FLAML with a forward splitter; tuning; the low-code wizard
    scoring.md                 PREDICT routes, parity check, rerun-safe Delta writes
    operations.md              notebook jobs, one-command period runs, inventory, capacity, endpoints
    rest-api.md                ML experiment, ML model, endpoint and notebook job REST shapes
    graph-features.md          neighbour aggregates, hubs, components, Graph in Fabric limits
    gotchas.md                 autologging, runtimes, native engine, signatures, exit values
  scripts/
    time_splits.py             ForwardPeriodSplit (scikit-learn and FLAML compatible)
    leakage_checks.py          forward-only, entity overlap, single-feature scan, label windows
    eval_metrics.py            top-k capture, cluster bootstrap, calibration, concentration
    fabric_notebook_job.py     deploy and run a notebook as a job (standard library + az)
  examples/
    synthetic_churn_e2e.py             train, register, PREDICT three ways, write to Delta
    synthetic_automl_forward_split.py  FLAML with the forward splitter against its default split
agents/FabricDataScientist.agent.md    cross-stage orchestration
prompt_examples/                       requests to try
tests/                                 pytest suite for the scripts
docs/TESTED.md                         what was run on Fabric, and what is from documentation only
docs/research/fact-check.md            documentation sources behind the references
```

## Install

### Claude Code

```bash
claude plugin marketplace add <owner>/fabric-data-science-skills
```

```bash
claude plugin install fabric-data-science@fabric-data-science-skills
```

### GitHub Copilot CLI

```bash
/plugin marketplace add <owner>/fabric-data-science-skills
```

```bash
/plugin install fabric-data-science@fabric-data-science-skills
```

### Any other agent

Clone the repository and point the agent at `skills/datascience-cli/SKILL.md`. The skill is self-contained: every reference and script it links to is inside its own folder.

## Try it

After installing, in a project folder:

```text
Use the Fabric data science skill to build a churn model from the table customer_month in my dev lakehouse.
The label is "closed within 3 months". Show me the validation folds before you fit anything.
```

Or run the synthetic example in your own development workspace. It needs no existing tables:

```bash
az login
```

```bash
python skills/datascience-cli/scripts/fabric_notebook_job.py deploy --workspace <workspace-id> --name NB_DS_SKILL_DEMO --source skills/datascience-cli/examples/synthetic_churn_e2e.py --lakehouse-id <lakehouse-id> --lakehouse-name <lakehouse-name>
```

```bash
python skills/datascience-cli/scripts/fabric_notebook_job.py run --workspace <workspace-id> --name NB_DS_SKILL_DEMO --param run_tag=demo --wait
```

It creates one notebook, one ML experiment, one registered model and one Delta table in that workspace, all prefixed `ds_skill_demo` (the notebook is `NB_DS_SKILL_DEMO`). Delete them when you are done.

## Design principles

1. **Validation before modelling.** The split, the label horizon and the sealed test periods are fixed before anything is tuned.
2. **Proof, not claims.** Each mode that changes the workspace ends with a write that is read back: a run ID, a model version, a row count, a parity difference. Evaluation changes nothing and ends with its checks and fold table.
3. **Honest numbers.** Event counts and entity-level intervals accompany every metric; results are shown with and without the largest entities.
4. **Shared capacity is someone else's reporting.** Heavy work runs as notebook jobs on the default pool, one at a time, in a development workspace.
5. **Tested where it says so.** [docs/TESTED.md](docs/TESTED.md) lists what was exercised on a real Fabric capacity and what is taken from documentation only.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

```bash
.venv/bin/python -m pytest -q tests
```

The FLAML integration test runs when `flaml[automl]` is installed and is skipped otherwise.

## Contributing

Issues and pull requests are welcome. Please keep to the conventions in [CONTRIBUTING.md](CONTRIBUTING.md): every factual statement about Fabric carries either a documentation source or an entry in `docs/TESTED.md`, and nothing identifying a real organisation, workspace or person goes into the repository.

## License

[MIT](LICENSE). Not affiliated with or endorsed by Microsoft. Microsoft Fabric is a trademark of Microsoft Corporation.
