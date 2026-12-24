# Prompts to try

Replace the names in angle brackets. Each prompt names a development workspace on purpose: the skill creates experiments, models and tables.

## Evaluation

- "My churn model shows 0.94 AUC with a random 80/20 split on a customer-by-month table. Check whether that number is real."
- "Design the validation for a model that predicts, each month, which customers will close their account in the next 3 months. Data runs from <first month> to <last month> in `<table>`. Show me the folds and event counts before fitting anything."
- "Compare the new model with our current rules on the sealed months and tell me whether the difference is larger than the noise."

## Authoring

- "Train a model on `<table>` in the `<dev workspace>` workspace to predict `<label>`. Log it to an experiment and register it. Tell me the run ID and model version."
- "Run AutoML for five minutes on the same data with a time-aware split and tell me whether it beats the logistic baseline on the held-out months."
- "Add household-level features from `<edges table>` and tell me whether they improve the model."

## Scoring

- "Score `<month>` with version 2 of `<model>` and write the result to `<scores table>`. Prove the scores match the model."
- "The scoring notebook was written on Runtime 1.3. The workspace is moving to Runtime 2.0. What should I check?"

## Operations

- "Make the monthly scoring run with one command that takes the month."
- "List the experiments and registered models in `<dev workspace>` and tell me which look like leftovers. Do not delete anything."
- "Run `notebooks/train.py` as a notebook job in `<dev workspace>` and show me its exit summary."

## End to end

- "Run the synthetic churn example in `<dev workspace>` with lakehouse `<lakehouse>` and report the parity check."
