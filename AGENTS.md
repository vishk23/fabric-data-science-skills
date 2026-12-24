# Instructions for agents working in this repository

This repository holds agent skills for the Data Science workload in Microsoft Fabric. It follows the conventions of microsoft/skills-for-fabric.

## Structure

- `skills/datascience-cli/SKILL.md` is a mode dispatcher. It contains no procedures. Procedures live in `skills/datascience-cli/references/<mode>.md`.
- `skills/datascience-cli/scripts/` holds self-contained Python files. Each must run alone: no imports between them.
- `skills/datascience-cli/examples/` holds notebooks as `.py` files with `# %%` cell markers. They use synthetic data only.
- `agents/FabricDataScientist.agent.md` orchestrates across stages and delegates depth to the skill.
- `docs/research/fact-check.md` records the documentation basis for statements about Fabric. `docs/TESTED.md` records what was run on a real capacity.

## When you change something

- A statement about Fabric behaviour needs a source in `docs/research/fact-check.md` or a tested entry in `docs/TESTED.md`. Do not state untested behaviour as fact.
- Keep the references consistent with the scripts: function names, argument names and returned keys in code snippets must match the script files. Run `pytest` after any script change.
- Never add organisation names, people, workspace or tenant IDs, or figures from real data.
- Scripts must not sign in, print tokens, or retry a request that creates something.
- Write plainly. Lead with what the reader must do. Avoid marketing language.

## Checks

```bash
.venv/bin/python -m pytest -q tests
claude plugin validate .
```
