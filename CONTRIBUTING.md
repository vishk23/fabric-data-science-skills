# Contributing

Thank you for helping make data science work in Microsoft Fabric easier for agents and the people who direct them.

## What belongs here

Guidance, scripts and examples for the Data Science workload in Microsoft Fabric: experiments, model training and tuning, validation, the model registry, batch scoring, model endpoints, and the notebook jobs that run them. General Spark, SQL, Power BI and real-time topics belong in [microsoft/skills-for-fabric](https://github.com/microsoft/skills-for-fabric).

## Rules for content

1. **Every statement about Fabric has a basis.** Either a Microsoft documentation source (add it to `docs/research/fact-check.md` with the date you checked) or a run on a real capacity (add it to `docs/TESTED.md` with the runtime version). If it is neither, say so in the text.
2. **Say when documentation and behaviour differ.** Show both, and mark which one was exercised.
3. **Nothing identifying.** No organisation names, people, workspace or tenant IDs, real table names or figures from real data. Examples use synthetic data and placeholders such as `<workspace-id>`.
4. **Scripts are self-contained.** One file, no imports from sibling files, standard scientific Python only, so a script can be pasted into a notebook cell or included with `--include`.
5. **Scripts never sign in and never print a token.**
6. **Rules are testable.** A MUST in a reference should be something a reviewer can check from the agent's output.

## Layout

The repository follows the conventions of microsoft/skills-for-fabric: one skill per workload under `skills/<name>/`, a `SKILL.md` that dispatches to `references/<mode>.md`, scripts under `scripts/`, and cross-workload orchestration under `agents/`. Keep `SKILL.md` a dispatcher: procedures live in the references.

## Before opening a pull request

```bash
.venv/bin/python -m pytest -q tests
```

```bash
claude plugin validate .
```

If you changed an example, run it in a development workspace and update `docs/TESTED.md`.

## Reporting a problem

Open an issue with the runtime version, the cell or command that failed, and the error text. Remove workspace and tenant IDs first.
