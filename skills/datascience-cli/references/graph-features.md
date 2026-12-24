# Graph features: turning relationships into model inputs

Read [evaluation.md](evaluation.md) first. Relationship features leak more easily than any other kind.

Many lakehouses hold relationships a row-per-entity table hides: people who share a household or an address, accounts with a common owner, customers paid by the same employer, customers who pay the same outside party, devices on the same network. What happens to an entity's neighbours is often an early sign of what will happen to the entity.

## Choose the tool by the job

| Job | Tool in Fabric | Notes |
|---|---|---|
| Neighbour aggregates (counts, sums, rates over linked entities) | Spark DataFrame joins | This covers most useful features. No graph library is needed. |
| Connected components (households, ownership groups) | Iterative label propagation in Spark DataFrames, or union-find on the driver for graphs up to a few million edges | Small graphs are faster on the driver than in a distributed job. |
| Centrality, communities, paths on a small graph | NetworkX on the driver | Listed in the Runtime 1.3 package list. It is not in the published Runtime 2.0 Python list: check with `import networkx` and attach an Environment if it is missing. |
| The same on a large graph | GraphFrames | Not in the published runtime package lists. It needs an Environment with the package attached; confirm a build that matches the runtime's Spark version. |
| Exploring a graph interactively, serving graph queries to people and agents | Graph in Microsoft Fabric (graph model item, GQL) | Suited to exploration and question answering. See the limits below before using it to build model inputs. |

### Graph in Microsoft Fabric: what it is and is not for

- It models nodes and edges over OneLake tables and answers GQL pattern-matching queries.
- GQL is read-only there (no insert, update or delete), results cannot be exported, results are truncated at 64 MB, and a query times out after 20 minutes.
- The documentation mentions built-in graph analytics algorithms without naming them, and named procedure `CALL` statements are not supported. Do not plan on PageRank or community detection from it without checking the current documentation.
- It is billed on capacity, with a minimum billed storage size and compute that pauses when idle. It is available in a list of regions; check yours.
- The REST documentation for the item still carries a preview note although general availability was announced in June 2026.

For model inputs, which must be reproducible, as-of a period and written to Delta, build the features in Spark and keep the graph item for exploration.

## The as-of rule for edges

An edge has a time. A household link that was created in March must not be used for a February score.

- Store edges with `valid_from` and `valid_to`, or rebuild the edge list per period from dated source records.
- A neighbour's outcome is a feature only if it was observable by the scoring date: "a household member closed an account in the last 3 periods" uses events dated on or before the end of period `t`.
- Never aggregate neighbours' labels over the label window. "Share of my household that churns in the next 3 periods" is the label of the neighbours and leaks the entity's own label through shared causes.
- Exclude the entity itself from its neighbourhood, or its own history is counted twice.

## Neighbour aggregates in Spark

Three steps, in this order: drop self-links, cap hubs, then aggregate.

```python
from pyspark.sql import functions as F

# edges: one row per (period, src, dst), both directions present, built as of each period
# events: one row per (entity_id, period) with observable flags, e.g. closed_account, new_external_payee
# Periods are integer month indices, so `period - 3` is a look-back of three periods.

edges = edges.where(F.col("src") != F.col("dst"))                    # an entity is not its own neighbour

degree = edges.groupBy("period", "dst").agg(F.countDistinct("src").alias("deg"))
HUB_CAP = 50                                                         # set from the degree distribution, not by guess
capped = edges.join(degree, ["period", "dst"]).where(F.col("deg") <= HUB_CAP).drop("deg")
print("edges removed by the hub cap:", edges.count() - capped.count())

nbr = (capped.alias("e")
       .join(events.alias("v"),
             (F.col("e.dst") == F.col("v.entity_id")) &
             (F.col("v.period") <= F.col("e.period")) &               # never forward
             (F.col("v.period") > F.col("e.period") - 3))             # the three periods ending at the scoring period
       .groupBy(F.col("e.period").alias("period"), F.col("e.src").alias("entity_id"))
       .agg(F.countDistinct("e.dst").alias("nbr_with_history"),
            F.sum("v.closed_account").alias("nbr_closed_3p"),
            F.max("v.new_external_payee").alias("nbr_new_payee_3p")))

nbr_count = capped.groupBy("period", F.col("src").alias("entity_id")).agg(F.countDistinct("dst").alias("nbr_count"))

features = (base.join(nbr_count, ["entity_id", "period"], "left")
                .join(nbr, ["entity_id", "period"], "left")
                .fillna(0, ["nbr_count", "nbr_with_history", "nbr_closed_3p", "nbr_new_payee_3p"]))
```

### Why the hub cap comes first

A few nodes link to almost everything: a shared mailing address, a payroll processor, a default branch. Joining through them multiplies rows and produces features that mean nothing. The cap has to be applied to the edges before the aggregation, and what it removed has to be reported. Look at the degree distribution before choosing the cap.

## Bipartite projections

Customer-to-payee and customer-to-employer data are bipartite: entities link through a shared counterparty. Useful features come from the counterparty side:

- counterparty-level rates as of the period (share of this employer's paid customers whose deposits stopped in the last 3 periods),
- the entity's exposure to counterparties with a rising rate,
- a first-time link to a class of counterparty (a first payment to another financial institution).

Compute counterparty rates leaving the entity itself out of the numerator and denominator, and require a minimum number of other entities per counterparty before the rate is used.

## Connected components on the driver

For graphs up to a few million edges, union-find on the driver is simpler and faster than a distributed algorithm.

```python
import numpy as np, pandas as pd

def connected_components(edge_pdf: pd.DataFrame) -> pd.DataFrame:
    """edge_pdf has columns src, dst. Returns one row per node with a component id (one member node chosen as the representative)."""
    nodes = pd.Index(pd.unique(edge_pdf[["src", "dst"]].to_numpy().ravel()))
    parent = np.arange(len(nodes))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in zip(nodes.get_indexer(edge_pdf["src"]), nodes.get_indexer(edge_pdf["dst"])):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(len(nodes))])
    return pd.DataFrame({"node": nodes, "component": nodes[roots]})
```

Component IDs change when the graph changes. If a component ID is used as a key across periods, persist a mapping and define what happens when components merge or split (for example, the merged group keeps the ID of the larger part).

## Evaluating graph features

- Add them to an existing model and compare on the same forward folds with a paired, entity-level interval. A graph feature that does not move the sealed-period result is not worth its pipeline.
- Resample **components**, not entities, when linked entities share outcomes: members of one household are not independent observations.
- Rerun `single_feature_scan`. A neighbour feature with a very high single-feature AUC almost always means the edge or the neighbour event was dated after the fact.

## Rules

### MUST

- Date every edge and every neighbour event, and use only what was observable by the scoring date.
- Exclude the entity from its own neighbourhood.
- Cap or remove hubs, and report what the cap removed.
- Write graph features to the same period-partitioned Delta feature table as every other feature.

### AVOID

- Neighbours' future outcomes in any form.
- A graph database as a required step in a scoring pipeline when Spark joins produce the same features.
- Embeddings or graph neural networks before neighbour counts and rates have been tried and measured.
