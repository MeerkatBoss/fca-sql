# Concept-Based Guard Rails and Regression Signatures for Hint-Based Query Optimization

Nov 12, 2026 · @Ivan

## Abbreviations

| Abbreviation | Meaning |
| --- | --- |
| FCA | Formal Concept Analysis: derives closed (object set, attribute set) pairs from a binary object × attribute table. |
| PS | Pattern Structure: generalization of FCA to non-binary descriptions (intervals, sequences, graphs) ordered by a meet operation. |
| JSM | JSM method (after J. S. Mill): learning positive/negative hypotheses from examples, with abstention when evidence conflicts. |
| CbO / NextClosure / LCM | Standard algorithms that enumerate all closed sets (formal concepts) of a context. |
| LQO | Learned Query Optimizer: an ML model that replaces or steers parts of a DBMS optimizer. |
| HBO | Hint-Based Optimization: steering the native optimizer by switching operator classes on/off instead of building plans from scratch. |
| CBO | Cost-Based Optimizer: the classical optimizer that picks the plan with the lowest estimated cost. |
| CE | Cardinality Estimation: predicting the number of rows produced by a plan operator. |
| DBMS | Database Management System (here PostgreSQL and openGauss). |
| NL / HJ / MJ | Nested-Loop join / Hash Join / Merge Join. |
| TCNN | Tree-Convolutional Neural Network: a neural network over plan trees, used by Bao. |
| RCE | Row Count Evolution: Kepler's candidate-plan generator that perturbs cardinality estimates. |
| SNGP | Spectral-Normalized Neural Gaussian Process: an uncertainty-aware network used by Kepler. |
| JOB / CEB / SQ | Join Order Benchmark on IMDb / Cardinality Estimation Benchmark / skewed JOB variant from the Bao repository. |
| SPQD | Stack Parametric Query Dataset released with Kepler. |
| TPC-H / TPC-DS | Standard decision-support benchmarks with synthetic data. |
| DT / GBDT | Decision Tree / Gradient-Boosted Decision Trees. |
| SHAP | SHapley Additive exPlanations: per-feature attribution of a model prediction. |
| SD / WRAcc | Subgroup Discovery / Weighted Relative Accuracy, its standard quality measure. |
| GM / P99 | Geometric mean / 99th percentile (of per-query speedup or latency). |
| OOD | Out-of-distribution: queries or templates unseen at training time. |
| INL | Index nested-loop join: a nested loop whose inner input is an index lookup driven by each outer row. |
| dop | Degree of parallelism: number of threads openGauss uses for a query (1, 16 or 64 in hbo\_bench). |
| q-error | Estimation error of a plan node: max(estimated / actual, actual / estimated) rows; 1 means exact. |
| EXPLAIN / EXPLAIN ANALYZE | SQL commands that return the chosen plan with estimates / execute it and add actual rows and times. |

## Scope and abstract

The project uses FCA and pattern structures to stop hint-based LQOs from choosing hints that slow queries down, and to describe the plan changes that cause such slowdowns. All experiments are offline, on published tables that hold the latency of every benchmark query under every hint combination.

**Problem**

- Hint-based LQOs (Bao, FASTgres, HERO) speed up workloads on average but occasionally pick a hint set that is many times slower than the default plan.
- An independent re-evaluation (Lehmann et al., VLDB 2024) found that LQOs do not systematically beat PostgreSQL once train/test splits are made strict.
- Existing selectors either give no explanation (neural models) or explain one query at a time (SHAP over a DT/GBDT).

**Two components**

| Component | Question it answers | FCA element | Output |
| --- | --- | --- | --- |
| Guard rails | Should hint set h be applied to this query? | JSM hypotheses over query/plan attributes, lazy classification with abstention | A yes / no / abstain decision per (query, h); abstain falls back to the default plan |
| Regression signatures | Which plan changes make a hinted plan slower? | Projected tree pattern structure over (default plan, hinted plan) pairs | Closed sets of added/removed small subplans that cover most regressions |

**Research questions**

1. RQ1: How many regressions does a JSM guard rail remove from existing selectors, and how much of their speedup does it keep?
2. RQ2: Do the guard rails still work on query templates unseen at training time?
3. RQ3: Can a small set of closed subplan patterns cover most regressions, and do these patterns match known causes such as cardinality underestimation?

**In scope**

- Applying existing FCA/PS methods (lazy JSM classification, closed-set and implication mining, tree-pattern projections).
- Offline evaluation by latency lookup on public datasets.
- Comparison with published selectors and interpretable baselines.

**Out of scope**

- Designing new FCA/PS algorithms.
- Running queries on a live DBMS and measuring online planning overhead.
- Claims that transfer between DBMSs (openGauss rules are not claimed to hold for PostgreSQL).

## Background

Hint-based optimization keeps the native cost-based optimizer and only restricts which physical operators it may use, so a wrong hint can only pick a worse plan from the optimizer's own search space. That safety property is weaker than it looks: the same hint that speeds one query up by 2× can slow a neighbouring query down by 50×.

### Cost-based optimization and its failure mode

- A CBO enumerates join orders and physical operators, estimates the cost of each plan from cardinality estimates, and executes the cheapest one.
- Leis et al. (VLDB 2015) showed on JOB that cardinality estimation errors, not the cost model, cause most bad plans.
- The typical failure is an underestimated join input that makes a nested-loop join (often an index nested-loop) look cheap when the input is in fact large.

### Families of learned query optimizers

| Family | What is learned | Examples |
| --- | --- | --- |
| Learned CE / cost models | Row counts or plan cost, fed into the native optimizer | MSCN, learned cost models |
| End-to-end optimizers | The whole plan (join order and operators) | Neo, Balsa, LEON |
| Plan-candidate selection | Which of several generated candidate plans to run | Lero, HybridQO, Kepler |
| Hint-based steering | Which hint set to pass to the native optimizer | Bao, QO-Advisor, AutoSteer, FASTgres, HERO |

### Hint sets

- A hint is an optimizer switch that disables one operator class, e.g. PostgreSQL's `enable_nestloop`, `enable_hashjoin`, `enable_indexscan`.
- A hint set is a combination of such switches, usually written as a bitmask.
  - hbo\_bench uses 7 switches (NL, MJ, HJ, Bitmap, Index Only Scan, Index Scan, Seq Scan), giving 128 operator hint sets.
  - HERO adds a degree-of-parallelism setting (dop ∈ {1, 16, 64}), giving 384 hint sets per query.
- No single hint set is best for all queries, so a model must choose per query.
- Bao's paper gives the canonical example: disabling loop joins helps many JOB queries but makes query 24b almost 50× slower.

### Regressions

A regression is a query whose latency under the chosen hint set exceeds its latency under the default plan by more than a tolerance (this project uses ≥ 1.2×, to be confirmed). Known causes:

- **Model generalization:** neural latency predictors fit the training plans but extrapolate badly to unseen templates.
- **Plan collisions (HERO):** JOB queries 6b and 6d share the same default plan, yet the same hint speeds up one and times out the other.
- **Censored labels:** timed-out executions are recorded at the timeout value, which makes slow plans look faster than they are.
- **Distribution shift:** HERO reports that NN errors on out-of-distribution queries come partly from latencies not seen in training.

### Existing regression mitigations

| System | Mechanism | Granularity |
| --- | --- | --- |
| QO-Advisor (Microsoft) | Only single-hint changes, validated by A/B testing | Per query |
| Kepler | SNGP confidence score; fall back to the default plan when confidence is low | Per query instance |
| HERO | Reuse only plans with identical logical structure and similar statistics; abstain above a distance threshold | Per default-plan cluster |
| Eraser | Plugin: drop plans with unseen feature values, then score plan clusters by observed prediction quality | Per candidate plan |

### Evaluation pitfalls

- Lehmann et al. (VLDB 2024) showed that the train/test split dominates reported LQO results.
- Under their "base query" split (all variants of a JOB query in the same set), PostgreSQL beats the evaluated LQOs in almost all experiments.
- Any guard-rail result must therefore be reported per split type, not on a single random split.

### Gap this project addresses

- Existing mitigations output a score or a threshold decision, not a readable rule that can be checked against the training data.
- None of them names the plan change that causes a regression across many queries.
- FCA gives both: closed hypotheses that are exactly verifiable on the data, and a built-in "undetermined" outcome when the data contains conflicting evidence.

## FCA and pattern structures primer

FCA turns a table of objects and their attributes into the set of all maximal "object group – shared attributes" pairs; pattern structures do the same when descriptions are intervals, trees or graphs instead of attribute sets. This project needs four pieces: formal concepts, implications, JSM hypotheses with lazy classification, and projections of tree patterns.

### Formal context and concepts

- A formal context is K = (G, M, I): objects G, attributes M, and the incidence relation I ⊆ G × M ("object g has attribute m").
- The two derivation operators map object sets to their common attributes and attribute sets to the objects that have all of them:

```latex
A' = \{ m \in M \mid \forall g \in A:\ gIm \}, \qquad B' = \{ g \in G \mid \forall m \in B:\ gIm \}
```

- A formal concept is a pair (A, B) with A' = B and B' = A; A is the extent and B the intent.
- Intents are exactly the closed attribute sets (B'' = B), i.e. the closed itemsets of data mining.
- Concepts ordered by extent inclusion form a complete lattice, the concept lattice (basic theorem of FCA).

### Implications and scaling

- An implication B → C holds in K if every object having all of B also has all of C, i.e. B' ⊆ C'.
- The Duquenne–Guigues (canonical) basis is the minimal set of implications from which all valid implications follow.
- Numeric attributes are binarized by conceptual scaling (e.g. ordinal scale "rows ≥ 10⁴", "rows ≥ 10⁵"), which can blow up the attribute count.

### Pattern structures

- A pattern structure is (G, (D, ⊓), δ): each object g has a description δ(g) in a meet-semilattice D, where ⊓ gives the "largest common part" of two descriptions.
- The derivation operators become:

```latex
A^{\square} = \sqcap_{g \in A} \delta(g), \qquad d^{\square} = \{ g \in G \mid d \sqsubseteq \delta(g) \}
```

- Interval pattern structure: descriptions are vectors of intervals, and the meet is the componentwise convex hull (Kaytoue et al. 2011).
- Graph/tree pattern structure: descriptions are sets of graphs, and the meet is the set of maximal common subgraphs, which is expensive in general.
- A projection ψ is a kernel operator on D (monotone, contractive, idempotent) that replaces each description by a coarser one; concepts of the projected structure approximate the original ones.
  - Example used here: replace each plan tree by the set of its subtrees with at most k nodes.
- Any pattern structure can be encoded as an ordinary formal context (its representation context), so binary FCA tools apply after a projection.

### JSM hypotheses and lazy classification

Objects are split into positive examples G₊, negative examples G₋ and undetermined objects G\_τ (for this project: queries whose label is to be predicted).

- A positive hypothesis is an intent h of the positive examples that is not contained in the description of any negative example.
- Negative hypotheses are defined symmetrically.
- An undetermined object is classified positively if its description contains a positive hypothesis and no negative one, negatively in the symmetric case, and left undetermined otherwise.
- Lazy classification (Kuznetsov 2013) never builds the lattice: for test object g it intersects δ(g) with each positive example and checks whether the result is contained in some negative example.
- Relaxed variants require minimum support for a hypothesis or tolerate a small share of counter-examples, which makes the method robust to noisy labels.

### Interestingness and stability

- Support: |A| (or |A|/|G|) for a concept (A, B).
- Stability: the share of subsets of A whose common attributes are still exactly B; it measures how much the concept depends on individual objects.
- Δ-measure (Δ-stability): the smallest drop in extent size between a concept and its direct sub-concepts, a cheap and widely used proxy for stability.

### Algorithms and complexity

| Task | Standard algorithms | Complexity |
| --- | --- | --- |
| Enumerate all concepts | NextClosure (Ganter 1984), Close-by-One (Kuznetsov 1993), FCbO / In-Close, LCM | O(\|G\|·\|M\|²) delay per concept for NextClosure/CbO; the number of concepts can be 2^min(\|G\|,\|M\|) |
| Count concepts | — | #P-complete |
| Duquenne–Guigues basis | NextClosure over pseudo-intents | Basis can be exponential in \|M\|; recognizing a pseudo-intent is coNP-complete |
| Enumerate minimal JSM hypotheses | Via closed sets of G₊ filtered by G₋ | As hard as dualization of monotone Boolean functions; counting is #P-complete |
| Lazy JSM classification (binary) | Pairwise intersections | O(\|G₊\|·\|G₋\|·\|M\|) per test object, symmetric for negatives |
| Exact stability | — | #P-complete; Δ-measure or Monte Carlo estimates used instead |
| Meet of two interval descriptions | Componentwise hull | O(d) for d numeric features |
| Meet of two trees (maximal common subtrees) | — | Exponential output in general; with a k-node projection each plan of n nodes gives O(n) subtrees for fixed k in binary plans |

- For this project the contexts are small: 113–175 queries (hbo\_bench) or up to tens of thousands of instances per template (SPQD), with 10²–10³ attributes.
- Lazy classification keeps the cost polynomial even when the full set of hypotheses would be exponential.

### Key FCA/PS papers

| Paper | One-sentence summary |
| --- | --- |
| Ganter & Wille, *Formal Concept Analysis: Mathematical Foundations* (Springer, 1999) | The reference textbook: contexts, lattices, implications, scaling, NextClosure. |
| Ganter & Kuznetsov, "Formalizing Hypotheses with Concepts" (ICCS 2000) | Restates the JSM method in FCA terms: hypotheses as intents of positive examples not contained in negative ones. |
| [Ganter & Kuznetsov, "Pattern Structures and Their Projections" (ICCS 2001)](https://doi.org/10.1007/3-540-44583-8_10) | Introduces pattern structures, their concepts, implications and hypotheses, and projections as tractable approximations. |
| Kuznetsov & Obiedkov, "Comparing performance of algorithms for generating concept lattices" (JETAI, 2002) | Compares CbO, NextClosure, Lindig and others, with worst-case complexity of each. |
| Kuznetsov, "Complexity of learning in concept lattices from positive and negative examples" (Discrete Applied Mathematics, 2004) | Proves hardness results for generating and counting JSM hypotheses. |
| Kuznetsov, "On stability of a formal concept" (Annals of Mathematics and AI, 2007) | Defines concept stability and shows that computing it is #P-complete. |
| Kaytoue et al., "Mining gene expression data with pattern structures in FCA" (Information Sciences, 2011) | Defines interval pattern structures and compares them with interordinal scaling. |
| [Kuznetsov, "Fitting Pattern Structures to Knowledge Discovery in Big Data" (ICFCA 2013)](https://doi.org/10.1007/978-3-642-38317-5_17) ([open copy](https://eship.hse.ru/data/2014/05/19/1322069822/78800254.pdf)) | Proposes lazy JSM classification with projections, reducing classification to low-degree polynomial time. |
| [Buzmakov, Kuznetsov & Napoli, "Revisiting Pattern Structure Projections" (ICFCA 2015)](https://arxiv.org/abs/1506.05018) | Introduces o-projections and fixes formal issues of earlier projections, which matters for the k-subtree projection here. |

## Key papers

HERO and Eraser are the two works this project must position against: HERO is the closest hint-based selector with built-in abstention, and Eraser is the closest regression-elimination plugin. Bao defines the problem, FASTgres and Kepler are the main supervised and uncertainty-gated alternatives, and Lehmann et al. define how results must be evaluated.

### Bao (Marcus et al., SIGMOD 2021)

Bao steers PostgreSQL's optimizer instead of replacing it. For each query it plans once per hint set, predicts the latency of every resulting plan with a tree-convolutional network, and runs the plan with the lowest prediction; each hint set is an arm of a contextual multi-armed bandit, and Thompson sampling decides when to explore.

- **Design:** TCNN over plan trees with per-node operator type, estimated cost and cardinality; model retrained on a sliding window of executed queries.
- **Implementation notes:** PostgreSQL extension plus a Python model server; hint sets are combinations of `enable_*` switches (about 50 in the paper).
- **Results:** better end-to-end and tail latency than PostgreSQL on its IMDb, Stack and corporate workloads; cheaper than a commercial system in cloud tests.
- **Weakness relevant here:** the paper itself shows that "disable loop joins" makes JOB 24b almost 50× slower, and later work (HERO, Lehmann et al.) reports frequent regressions on unseen queries.
- Link: [arXiv 2004.03814](https://arxiv.org/abs/2004.03814), [SIGMOD PDF](https://people.csail.mit.edu/tatbul/publications/bao_sigmod21.pdf)

### FASTgres (Woltmann et al., PVLDB 16(11), 2023)

FASTgres treats hint selection as supervised classification. It labels each training query with its fastest hint set by executing all combinations, and trains one gradient-boosting classifier per context, where a context is the set of joined tables.

- **Design:** query featurization from SQL predicates and database statistics; one classifier per context; optional retraining as new queries arrive.
- **Implementation notes:** PostgreSQL 12.4 and 14.6, Stack (6,191 queries), JOB and TPC-H; labels must be generated by the user (the repository does not ship a latency archive).
- **Results:** benchmark runtime reduced by up to 3.25× by steering the cost-based optimizer alone.
- **Relevance:** the per-context classifier is a natural baseline to wrap with the FCA guard rail, and "context = joined tables" is itself a binary attribute set.
- Link: [PVLDB PDF](https://www.vldb.org/pvldb/vol16/p3310-habich.pdf), [code](https://github.com/db-tu-dresden/FASTgres-PVLDBv16)

### Kepler (Doshi et al., SIGMOD 2023)

Kepler targets parametric queries: the same SQL template run with many parameter bindings. It generates candidate plans per template by perturbing sub-plan cardinalities (Row Count Evolution), executes them on many instances, and trains a model that maps parameter values to the best candidate.

- **Design:** SNGP models give calibrated confidence; below a confidence threshold Kepler falls back to the PostgreSQL plan.
- **Implementation notes:** PostgreSQL 13 with `pg_hint_plan`; candidate plans are full plan hints, not operator switches.
- **Results:** 2.41× geometric-mean speedup on its Stack-based benchmark, with regressions reduced by the confidence fallback.
- **Relevance:** releases SPQD, the largest public "every candidate × every instance" latency table on PostgreSQL; its confidence fallback is the uncertainty-based counterpart of JSM abstention.
- Link: [arXiv 2306.06798](https://arxiv.org/abs/2306.06798), [code and dataset](https://github.com/google/kepler)

### HERO (Zinchenko & Iazov, arXiv 2024)

HERO argues that neural latency predictors cannot give reliable hints, and replaces them with an ensemble of context-aware models stored as a graph. Queries are grouped by their default plan; vertices are observed plans and edges record which hint changed the plan and the speedup observed.

- **Problem formalization:** minimize workload latency subject to every query running no slower than with default hints (model time included).
- **Plan collision observation:** JOB 6b and 6d share a default plan but react oppositely to the same hint, so neither the default plan nor the hinted plan alone predicts the outcome.
- **Reliability mechanism:** plans are "infinitely far" if their logical structure differs, otherwise compared by relative difference of statistics vectors; HERO abstains when the distance exceeds a threshold.
- **Search:** parameterized local search over 7 operator switches × dop ∈ {1, 16, 64}, informed by openGauss semantics (e.g. disabling index nested loop needs three switches).
- **Results on JOB (static workload):** HERO reaches 98.4% of the optimal end-to-end speedup with 0% timeouts and 0% degradations; exhaustive NN search (Bao-like) shows 8.8% timeouts and 10.6% degradations; HERO inference is more than 5× faster.
- **Results on unseen queries:** under random, structure-based and latency-based splits HERO gains less (0–15.8%) but keeps degradations at 0–4.2%, while NN variants degrade 9–45% of queries.
- **Relevance:** releases hbo\_bench, the dataset this project uses; HERO's per-default-plan clustering is a hand-built special case of what FCA concepts generalize.
- Link: [arXiv 2412.02372](https://arxiv.org/abs/2412.02372), [code](https://github.com/zinchse/hero), [hbo\_bench](https://github.com/zinchse/hbo_bench)

### Eraser (Weng et al., PVLDB 17(5), 2024)

Eraser is a plugin that sits between any learned optimizer and plan execution and removes candidate plans whose predicted cost is unreliable. It does not try to predict latency itself; it predicts where the underlying model is wrong.

- **Stage 1 – unexpected plan explorer:** plans with feature values unseen in training are grouped into subspaces; the model's accuracy is measured on generated plans per subspace, and imprecise subspaces are filtered.
- **Stage 2 – segment model:** one decision tree per logical plan structure clusters the remaining plans; clusters with a wide reliability interval are filtered, others get their cost corrected.
- **Objective:** minimize total regression R′ minus a weighted loss of benefit B′, where R and B are sums of per-query time differences against PostgreSQL.
- **Plan encoding:** join-type set, scan-type set, join-relation bit vector, predicate ranges, plan structure; mostly categorical, close to an FCA attribute set.
- **Results:** when Lero, HyperQO or PerfGuard are 1.1–2.9× slower than PostgreSQL, Eraser brings them back to PostgreSQL level; ablation on IMDB with 25% training data removes 96% of Lero's regression; overhead 0.17–24 ms per query.
- **Relevance:** the closest competitor for the guard-rail component; its R/B metrics should be reported alongside ours.
- Link: [PVLDB PDF](https://www.vldb.org/pvldb/vol17/p926-zhu.pdf), [code](https://github.com/duoyw/Eraser)

### Lehmann, Sulimov & Stockinger (PVLDB 17(7), 2024)

This paper re-evaluates Neo, Bao, Balsa, LEON and HybridQO in one framework and shows that reported LQO gains largely depend on how queries are split into training and test sets.

- **Splits:** Leave-One-Out (one variant per JOB base query in the test set, "easy"), Random ("medium"), Base Query (all variants of a base query on the same side, "hard").
- **Protocol:** fixed, published splits; repeated runs; end-to-end time including planning and inference.
- **Result:** PostgreSQL beats the evaluated LQOs in almost all experiments, depending on the split.
- **Relevance:** this project adopts its split types and reporting protocol.
- Link: [arXiv 2309.01551](https://arxiv.org/abs/2309.01551), [PVLDB PDF](https://www.vldb.org/pvldb/vol17/p1565-lehmann.pdf), [code and splits](https://github.com/edualc/lqo_ml_perspective)

### Leis et al., "How Good Are Query Optimizers, Really?" (PVLDB 9(3), 2015)

The paper introduces JOB (113 queries over IMDb) and shows that cardinality misestimation, which grows with the number of joins, is the main cause of bad plans, and that PostgreSQL's preference for nested loops on underestimated inputs is a frequent failure.

- **Relevance:** provides the ground truth against which regression signatures are checked (do mined signatures name underestimated nested-loop inputs?).
- Link: [PVLDB PDF](https://www.vldb.org/pvldb/vol9/p204-leis.pdf)

### Other related work (one line each)

| Work | One-sentence summary |
| --- | --- |
| [AutoSteer (Anneser et al., PVLDB 2023)](https://vldb.org/pvldb/vol16/p3515-anneser.pdf) | Extends Bao to any SQL engine with tunable knobs, using greedy search over hint combinations. |
| QO-Advisor (Zhang et al., SIGMOD 2022) | Production hint steering at Microsoft restricted to single-hint changes and validated by A/B testing. |
| PerfGuard (Ammerlaan et al., PVLDB 2021) | A pairwise model that blocks plan changes predicted to regress, deployed for ML-for-systems at Microsoft. |
| Lero (Zhu et al., PVLDB 2023) | Learning-to-rank optimizer that compares candidate plans pairwise instead of predicting latency. |
| Neo / Balsa | End-to-end learned optimizers that build plans from scratch; included in Lehmann et al.'s evaluation. |

## What SQL text and EXPLAIN output contain

A guard rail may use only what exists before the query runs: the SQL text and the EXPLAIN output of the default and the proposed hinted plan. Actual row counts and runtimes appear only in EXPLAIN ANALYZE, after execution, so they can label and explain regressions but cannot drive decisions. All examples below are taken from hbo\_bench (openGauss, dop 64) for JOB query 1a.

### When each piece of information is available

| Source | Available after | Extra cost | Context 1 (decisions) | Context 2 (explanations) | Labels |
| --- | --- | --- | --- | --- | --- |
| SQL text | Query arrives | Parsing only | Yes | Yes | No |
| EXPLAIN of the default plan | One planner call | \~10 ms for 1a ("Planner Runtime") | Yes | Yes | No |
| EXPLAIN of the hinted plan for the proposed h | One more planner call | Same | Yes | Yes | No |
| EXPLAIN ANALYZE (actual rows, loops, times) | Full execution | The query's runtime | No | Yes | No |
| Total runtime per (q, h) | Full execution | The query's runtime | No | No | Yes (target) |

- The guard rail checks one proposed h, so it needs one extra planner call; Bao plans every hint set, HERO avoids most planner calls by reusing stored plans.

### SQL text: JOB 1a

```sql
SELECT MIN(mc.note) AS production_note, MIN(t.title) AS movie_title,
       MIN(t.production_year) AS movie_year
FROM company_type AS ct, info_type AS it, movie_companies AS mc,
     movie_info_idx AS mi_idx, title AS t
WHERE ct.kind = 'production companies'
  AND it.info = 'top 250 rank'
  AND mc.note NOT LIKE '%(as Metro-Goldwyn-Mayer Pictures)%'
  AND (mc.note LIKE '%(co-production)%' OR mc.note LIKE '%(presents)%')
  AND ct.id = mc.company_type_id AND t.id = mc.movie_id
  AND t.id = mi_idx.movie_id AND mc.movie_id = mi_idx.movie_id
  AND it.id = mi_idx.info_type_id;
```

| SQL element | What can be extracted | Value for 1a | Kept as attribute? |
| --- | --- | --- | --- |
| FROM list | Base tables and aliases | 5 tables: company\_type, info\_type, movie\_companies, movie\_info\_idx, title | Yes, one attribute per table |
| Column = column predicates | Join graph: edges, number of joins, cycles | 5 join edges; cycle t–mc–mi\_idx | Yes: join count (ordinal), edges, "cyclic" |
| Column op constant predicates | Filter type per table: =, range, LIKE, NOT LIKE, IN, IS NULL, OR | ct: =, it: =, mc: NOT LIKE and OR of LIKEs | Yes, as table:type pairs |
| Constant values | Literal strings and numbers | 'top 250 rank', '%(presents)%' | No: they identify one query and do not generalize |
| SELECT list | Aggregates and output columns | MIN(...) only, as in every JOB query | No: constant over the benchmark |

### EXPLAIN output (planning time)

EXPLAIN returns the chosen plan as a tree in JSON; hbo\_bench uses PostgreSQL's field names, plus openGauss "Streaming" nodes for parallel data exchange.

| Field | Meaning | Example from 1a's default plan | Used? |
| --- | --- | --- | --- |
| Node Type | Physical operator | Nested Loop, Seq Scan, Index Scan, Aggregate | Yes |
| Relation Name / Alias | Table read by a scan node | Index Scan on movie\_info\_idx (mi\_idx) | Yes |
| Parent Relationship | Whether a child is the outer (first) or inner (second) input | Index Scan mi\_idx is the Inner child of a Nested Loop | Yes, to tell NL sides apart |
| Join Type | Inner, Left, Semi, Anti | Inner | Yes, if not constant |
| Plan Rows | Estimated output rows per execution of the node | Nested Loop: 19,769; Index Scan mi\_idx: 2 per lookup | Yes, bucketed |
| Startup / Total Cost | Optimizer cost units | Root: 90,609.75 | Default plan only (see note) |
| Index Name, Index Cond | Index used and its lookup condition | title\_pkey with id = mi\_idx.movie\_id | Yes: a condition that names another alias marks an index nested loop |
| Filter, Join Filter, Hash Cond, Merge Cond | Predicates evaluated at the node | Join Filter mc.movie\_id = t.id | Only their presence |
| Inner Unique | Planner knows each outer row matches at most one inner row | true for the join with title | Yes |
| Streaming(type: … dop: …) | openGauss parallel exchange: BROADCAST, LOCAL GATHER, REDISTRIBUTE | Appears in plans of other queries | Yes, as exchange type |

- Disabled operators are implemented as a large cost penalty, so hinted-plan costs are not comparable with default-plan costs (HERO makes the same point); only row estimates are compared across plans.
- A disabled operator can still appear when the planner has no alternative: 52% of hinted plans in hbo\_bench (dop 64) still contain at least one operator type their hint set disables.
- There is no "Index Nested Loop" node type; it is a Nested Loop whose inner child is an Index Scan with an Index Cond referring to the outer side.

### EXPLAIN ANALYZE output (after execution)

| Field | Meaning | Note |
| --- | --- | --- |
| Actual Rows | Rows produced by the node | openGauss reports the total over all loops; PostgreSQL reports the per-loop average |
| Actual Loops | Times the node was executed | 28,657 for the Index Scan on mi\_idx in 1a |
| Actual Startup / Total Time | Time to first / last row, in ms | Per node, inclusive of children |
| Rows Removed by Filter / Join Filter | Rows read but discarded | 61,875 rows removed by a Join Filter in 1a |
| Total Runtime, Planner Runtime | Query runtime and planning time, in ms | Timed-out runs store only a "Timeout" key |

- The estimation error of a node is the q-error between Plan Rows × Actual Loops and Actual Rows on openGauss; using Actual Rows directly would overstate the error of every inner node by the loop count.

### Worked example: three plans for JOB 1a

Notation: operator, alias, then estimated / actual rows; first child = outer input.

```
Default plan (no hint), 1,885 ms
Aggregate                              1 / 1
└ Nested Loop                      4,942 / 142
  ├ Nested Loop                    4,942 / 142
  │ ├ Seq Scan it                      1 / 1
  │ └ Nested Loop                 19,769 / 62,017
  │   ├ Nested Loop               12,864 / 28,657
  │   │ ├ Seq Scan ct                  1 / 1
  │   │ └ Seq Scan mc             25,728 / 28,889
  │   └ Index Scan mi_idx      2 × 28,657 / 62,017   (index nested loop)
  └ Index Scan t                 1 × 142 / 142       (index nested loop)

Best hint set (disable NL, MJ, Index Only, Index, Seq), 0.37 × default
Aggregate
└ Nested Loop                      4,942 / 142       (disabled NL kept)
  ├ Hash Join                      4,942 / 142
  │ ├ Nested Loop                 12,864 / 28,657
  │ │ ├ Bitmap Heap Scan ct            1 / 1
  │ │ └ Bitmap Heap Scan mc       12,864 / 28,657
  │ └ Hash ← Nested Loop         345,008 / 250
  │          ├ Bitmap Heap Scan it     1 / 1
  │          └ Bitmap Heap Scan mi_idx 345,008 / 250
  └ Bitmap Heap Scan t                 1 / 142

Disable NL, HJ, Bitmap, Index Only, Index, Seq: timed out (> 2 × default)
Aggregate
└ Merge Join over Sort, Merge Join, Materialize nodes;
  title is read by a full Index Scan estimated at 2,528,311 rows
```

| Observable fact | Planning time? | Attribute it becomes |
| --- | --- | --- |
| Default plan has two index nested loops (mi\_idx, t) | Yes | `def:INL(mi_idx)`, `def:INL(t)` |
| Largest estimated join output in the default plan is 19,769 rows | Yes | `def:max_join_est≥1e4` |
| Best hint replaces the mi\_idx index lookups with a hash join | Yes | `hint:+HashJoin`, `hint:−INL(mi_idx)` |
| Best hint changes the join order (ct, mc first) | Yes | `hint:join_order_changed` |
| Best hint still contains a Nested Loop | Yes | `hint:disabled_op_kept` |
| Timed-out hint builds sort-merge joins and scans all of title | Yes | `hint:+MergeJoin`, `hint:+Sort`, `hint:max_scan_est≥1e6` |
| Default plan overestimates its top joins about 35× (4,942 vs 142) | No | Context 2 label `q-error≥10` |

### Label distribution in hbo\_bench (dop 64)

Most hint sets make a query slower, so "regression" is the majority class among all (q, h) pairs; the scarce class is a real speedup.

| Benchmark | (q, h) pairs | Same plan as default | Slower by ≥ 1.2× | of which timed out | Faster by ≥ 1.2× |
| --- | --- | --- | --- | --- | --- |
| JOB (113 queries) | 14,351 | 1,066 (7.4%) | 7,621 (53.1%) | 4,210 | 1,596 (11.1%) |
| SQ (40) | 5,080 | 124 (2.4%) | 2,656 (52.3%) | 1,441 | 1,026 (20.2%) |
| TPC-H (22) | 2,794 | 446 (16.0%) | 1,524 (54.5%) | 955 | 232 (8.3%) |

- Counted against the default hint set at the same dop, from the raw hbo\_bench files; dop 1 and 16 give similar shares.
- JOB's 113 queries have 88 distinct default plans (same operators, tables and shape), so default-plan attributes alone cannot separate all queries.

## Project design: which FCA methods are applied

The project builds three formal contexts from the same latency tables: a guard-rail context over (query, hint set) pairs, a regression-signature context over (default plan, hinted plan) pairs, and an optional interval context over SPQD parameter bindings. All methods are existing ones; the novelty is in the problem mapping and the evaluation.

&#91;embedded content: guard-rail pipeline · offline mining, online decision\]

Hypotheses are mined once per training split; for each test query the guard rail turns the selector's proposed hint set into allow, veto or abstain, and only an allowed hint set changes the plan.

### Novelty

- First use of FCA/JSM hypotheses for hint-based query optimization, as far as a \~30-search scan found (a DBLP/Semantic Scholar sweep over ICFCA, CLA and CONCEPTS proceedings is still needed before claiming it).
- A guard rail whose decisions are exact, data-checkable statements ("no training query with attributes X regressed under h"), unlike Kepler's confidence scores or Eraser's reliability intervals.
- Abstention that follows from the data: HERO's plan-collision problem (same description, opposite outcome) appears in FCA as a contradictory description, which JSM classification leaves undetermined by construction.
- Regression signatures expressed as closed sets of small subplans that were added or removed by the hint, a plan-level explanation that Lehmann et al.'s pipeline-level analysis and Eraser's segment trees do not provide.

### Context 1: guard rail over (query, hint set) pairs

Context 1 describes each (query, hint set) pair only by facts available at planning time (see "What SQL text and EXPLAIN output contain"). Its attributes come from a fixed candidate pool and are reduced in seven steps; choices between attribute groups are made on validation folds, never on test queries.

- **Objects G:** pairs (q, h) for every training query q and non-default hint set h; in hbo\_bench 175 queries × 127 hint sets per dop setting (about 22,000 pairs per dop).
- **Target:** relative latency r(q, h) = t(q, h) / t(q, default).
  - Regression class G₊: r ≥ 1.2, including timeouts (the nominal hbo\_bench timeout is 2× the default latency, so a timed-out run is a regression even though its time is unknown).
  - Safe class G₋: r < 1.2.
  - Regression is the majority class (about 53% of pairs), so the guard rail is evaluated on the hint sets selectors actually propose, not on all pairs.
- **Pairs with the same plan as the default** (2–16% depending on benchmark) are always safe and are removed before mining.
- **Variant:** one context per hint set h (objects = queries only) is kept as an ablation; it is simpler but has only 113–175 objects per context.

| Group | Attribute pattern | Derived from | Example: JOB 1a with the best hint set |
| --- | --- | --- | --- |
| G1 Tables | `tbl:<table>` | SQL FROM list | `tbl:title`, `tbl:movie_companies`, `tbl:movie_info_idx`, `tbl:info_type`, `tbl:company_type` |
| G2 Join graph | `joins≥k` (k = 2, 4, 6, 8, 12), `join:<t1>–<t2>`, `join_graph:cyclic` | SQL column = column predicates | `joins≥4`, `join:mc–t`, `join_graph:cyclic` |
| G3 Filters | `<table>:<eq / range / LIKE / NOT LIKE / IN / IS NULL / OR>` | SQL column op constant predicates | `ct:eq`, `it:eq`, `mc:NOT LIKE`, `mc:OR` |
| G4 Default-plan operators | `def:op=<type>`, `def:<scan type>(<table>)`, `def:root_join=<type>` | EXPLAIN default: Node Type, Relation Name | `def:op=NL`, `def:Seq(mc)`, `def:Idx(mi_idx)`, `def:root_join=NL` |
| G5 Default-plan shape | `def:INL(<table>)`, `def:left_deep`, `def:depth≥k`, `def:exchange=<BROADCAST / REDISTRIBUTE / GATHER>` | EXPLAIN default: tree shape, Index Cond, Streaming nodes | `def:INL(mi_idx)`, `def:INL(t)`, `def:left_deep` |
| G6 Default-plan estimates | `def:max_join_est≥10^k`, `def:NL_outer_est≥10^k`, `def:max_scan_est≥10^k` | EXPLAIN default: Plan Rows | `def:max_join_est≥1e4`, `def:NL_outer_est≥1e4` |
| G7 Hint set | `off:<operator>`, `dop=<1 / 16 / 64>` | Hint bitmask | `off:NL`, `off:MJ`, `off:IdxOnly`, `off:Idx`, `off:Seq`, `dop=64` |
| G8 Hinted-plan change | `hint:+<op>`, `hint:−<op>`, `hint:−INL(<table>)`, `hint:join_order_changed`, `hint:disabled_op_kept`, `hint:max_scan_est≥10^k`, `hint:max_join_est_ratio≥k` | EXPLAIN of hinted plan compared with default (row estimates only, not costs) | `hint:+HashJoin`, `hint:+BitmapScan`, `hint:−INL(mi_idx)`, `hint:join_order_changed`, `hint:disabled_op_kept` |

#### Why attribute choice matters for JSM classification

- **Too coarse:** pairs with identical descriptions and opposite labels make every hypothesis that covers them contradictory, so the guard rail abstains. HERO's JOB 6b / 6d collision is this case for default-plan attributes alone.
- **Too fine or noisy:** the intersection of a test pair with a positive example keeps accidental attributes that no negative example happens to contain, which creates spurious hypotheses; very specific hypotheses also match no test pair, so the guard rail abstains again.
- Selection therefore balances two abstention modes against wrong allows and vetoes. With 113–175 queries it is done per attribute group, not per attribute, to avoid fitting the selection to a few queries.

#### Selection procedure

1. **Candidate pool:** generate every attribute of groups G1–G8 from fixed templates, before looking at labels.
2. **Availability filter:** drop everything that needs EXPLAIN ANALYZE or the runtime, and all hinted-plan costs (inflated by the disable penalty).
3. **Identity filter:** drop literal constants, query names and exact table sets; drop any attribute that occurs in only one base query of the training split, since it can only memorize that query.
4. **Scaling:** turn numbers into ordinal attributes with thresholds fixed in advance (row estimates at 10², 10³, …, 10⁷; ratios at 2, 10, 100), not fitted to the data.
5. **Context reduction (standard FCA, training data only):**
   - drop attributes held by all objects or by none;
   - merge attributes with identical extents (clarification);
   - drop attributes whose extent equals the intersection of other attributes' extents (reducible attributes).
   - The last two reductions leave the concept lattice of the training data unchanged, so no hypothesis is lost.
6. **Support filter:** keep an attribute only if it occurs in at least s\_min training queries (default 3).
7. **Group selection on validation folds:** compare G1–G3 (SQL only), + G4–G6 (default plan), + G7 (hint set), + G8 (hinted-plan change) by the removed-regression / kept-benefit trade-off, freeze the winning set and its attribute dictionary, then run the test split.

- The final number of attributes per group is reported with every result; the target after reduction is roughly 100–250 attributes.
- Feature ideas found by inspecting Context 2 signatures may be added to the pool, but only from training folds (see "Why Contexts 1 and 2 are separate").

### Context 2: regression signatures over plan pairs (projected tree pattern structure)

- **Objects:** the same (q, h) pairs, now described by how the plan changed.
- **Description:** δ(q, h) = (removed subtrees, added subtrees), where each plan is replaced by the set of its connected subtrees with at most k nodes (k = 2 or 3).
- **Node labels, two levels:**
  - planning-time label: operator type, table name for scans, bucket of estimated rows (Plan Rows × expected loops);
  - analysis label: the planning-time label plus a bucket of the node's q-error between estimated and actual rows (from EXPLAIN ANALYZE, loop-corrected as described above).
- **Context 2-P** uses planning-time labels only; **Context 2-A** uses analysis labels.
- **Why a projection:** the full tree meet (maximal common subtrees) is exponential; the k-subtree map is a projection in the Ganter–Kuznetsov sense, and the projected structure is an ordinary binary context.
- **Target:** same regression class as Context 1.
- **Output:** closed attribute sets (signatures) whose extent is mostly regressions, e.g. "added NestedLoop(·, IndexScan(cast\_info)) whose outer input has q-error ≥ 100".

### Why Contexts 1 and 2 are separate

The split follows the information boundary, not the data source: decisions may use only what is known before execution, while the most informative part of Context 2, the estimation error of each node, exists only after the hinted plan has run. The planning-time part of Context 2 (2-P) has no such restriction and is tested as an extra attribute group for the guard rail.

| Aspect | Context 1 | Context 2-P | Context 2-A |
| --- | --- | --- | --- |
| Question answered | Should h run for q? | Which plan changes predict a regression? | Why did this (q, h) regress? |
| Information used | SQL text, EXPLAIN of default and hinted plan | EXPLAIN of default and hinted plan | Same plus EXPLAIN ANALYZE (actual rows, loops) |
| Available | Before execution | Before execution | After execution |
| Description | Flat attributes of query, default plan, hint and plan change | Added / removed k-node subtrees with estimate buckets | Added / removed k-node subtrees with q-error buckets |
| Typical size | 100–250 attributes after reduction | Hundreds to thousands of subtree attributes | Same as 2-P, multiplied by error buckets |
| FCA method | Lazy JSM classification with abstention | As Context 1, as extra group G9 | Closed sets, Δ-stability, coverage |
| Used for decisions | Yes | Optional, tested in E4 | No |
| Judged by | Removed regression, kept benefit, abstention | Same as Context 1 | Coverage@k, precision, case-study agreement |

**Reasons for keeping them apart**

- **Leakage:** a q-error bucket for the hinted plan requires executing that plan, which already reveals its latency. A guard rail trained and tested with it would look far better offline than any real deployment could be.
- **Different goals:** guard-rail rules must transfer to unseen templates and are scored by workload metrics; signatures must name a mechanism precisely, even if they cover few queries, and are scored by coverage and precision.
- **Cost and abstention:** subtree diffs produce many sparse attributes; lazy classification cost grows with the number of attributes, and many specific attributes raise the "no hypothesis applies" abstention rate.
- **No circular evaluation:** keeping the two outputs separate means signatures are not validated by the same decisions they would influence.

**How the two contexts still connect**

- **Context 2-P as guard-rail input:** its subtree-diff attributes are added to Context 1 as group G9 in ablation E4.
- **Signatures as a source of planning-time attributes:** a signature such as "added nested loop over an input with q-error ≥ 100" suggests a planning-time proxy ("added nested loop whose outer input is estimated at ≤ 10 rows"); E4 checks whether the proxy keeps the signal. Such attributes are derived from training folds only.
- **Explaining vetoes after the fact:** each vetoed regression in the test set is matched against the signatures, so the paper can say which mechanism the guard rail prevented.

### Context 3 (optional): interval pattern structure on SPQD

- **Objects:** query instances of one SPQD template.
- **Description:** vector of parameter values or estimated selectivities, one interval per dimension.
- **Target:** for each RCE candidate plan p, whether p regresses against the default plan on that instance.
- **Output:** hypotheses are hyper-rectangles in parameter space where p is safe, a symbolic counterpart of Kepler's SNGP confidence region.

### Methods

| Method | Used for | Key reference | Implementation |
| --- | --- | --- | --- |
| Lazy JSM classification with relaxed hypotheses (min support s, at most α counter-examples) | Guard-rail decision per (q, h) at test time | Kuznetsov 2013 | Own code, \~100 lines over bitsets |
| Hypothesis mining (closed sets of G₊ not contained in any G₋ description) | Exporting the guard-rail rule set for inspection | Ganter & Kuznetsov 2000 | caspailleur `mine_concepts` on G₊ + filter |
| Δ-stability and support filtering | Keeping only robust hypotheses and signatures | Kuznetsov 2007; Buzmakov et al. 2014 | caspailleur `min_delta_stability` |
| Implications with the target in the conclusion | "premise → regression" rules with exact confidence 1 | Duquenne–Guigues basis | caspailleur |
| k-subtree projection | Building Context 2 | Ganter & Kuznetsov 2001; Buzmakov et al. 2015 | Own code over plan JSON |
| Interval pattern concepts | Context 3 | Kaytoue et al. 2011 | paspailleur `IntervalPS` |

### Guard-rail decision rule

A base selector S (default, DT, GBDT, FASTgres-style, HERO-like nearest plan, or oracle) proposes a hint set h for query q. The guard rail classifies (q, h) and returns one of three outcomes:

1. **Allow:** the description of (q, h) contains a safe hypothesis and no regression hypothesis; run h.
2. **Veto:** it contains a regression hypothesis and no safe hypothesis; run the default plan or the selector's next-ranked allowed hint set.
3. **Abstain:** it contains both or neither; run the default plan.

- Two policies are compared: **strict** (run h only on Allow) and **veto-only** (run h unless Veto).
- Hyper-parameters s (minimum support) and α (tolerated counter-examples) set the trade-off between kept speedup and removed regressions; they are tuned on a validation split only.

## Datasets

hbo\_bench is the primary dataset: it stores the plan and latency of every query under every hint set, so any selector or guard rail can be evaluated by table lookup. SPQD is the secondary dataset for the PostgreSQL and parametric setting.

| Dataset | DBMS | Workloads | Choices per query | What is stored | Use in this project |
| --- | --- | --- | --- | --- | --- |
| [hbo\_bench](https://github.com/zinchse/hbo_bench) (HERO) | openGauss | JOB (113 queries), SQ (40), TPC-H SF10 (22) | 128 operator hint sets × dop ∈ {1, 16, 64} | EXPLAIN plan and planning time per hint set; EXPLAIN ANALYZE plan with actual rows and runtime per distinct plan | Contexts 1 and 2, all main results |
| [SPQD](https://github.com/google/kepler) (Kepler) | PostgreSQL 13 + pg\_hint\_plan | 87 Stack templates (42 extracted, 45 hand-written), up to 50,000 instances each | RCE candidate plans per template | Latency of every candidate plan on every instance; template parameters | Context 3 and a second-DBMS check of Context 1 |
| [Lehmann et al. artifacts](https://github.com/edualc/lqo_ml_perspective) | PostgreSQL | JOB, Stack | Depends on the LQO | Fixed train/test splits, experiment logs, checkpoints | Split definitions for JOB; logs only if they contain plans (to check) |
| [Eraser artifacts](https://github.com/duoyw/Eraser) | PostgreSQL | IMDB, STATS, TPC-H | Lero / HyperQO / PerfGuard candidates | Candidate plans and models used in the paper (to check) | Optional: run the guard rail on the same candidates as Eraser |

### hbo\_bench structure

- Archive `src/hbo_bench/data/raw/raw_data.7z` unpacks to `dop{1,16,64}/{JOB,sample_queries,tpch_10gb}.json`.
- Each file maps a query name (e.g. `1b.sql`) to three dictionaries:
  - `hs_to_explain_plan`: hint-set id (0–127) → EXPLAIN JSON of the plan the optimizer builds under that hint set.
  - `hs_to_planning_time`: hint-set id → planning time.
  - `explain_plan_to_explain_analyze_plan`: serialized EXPLAIN plan → EXPLAIN ANALYZE JSON with actual rows and `Total Runtime`.
- Hint-set ids are 7-bit masks over (NL, Merge, Hash, Bitmap, Index Only Scan, Index Scan, Seq Scan), highest bit = Nested Loop.
- The nominal timeout is 2× the default runtime, so a timed-out plan has a known label but an unknown runtime. The limit was not applied uniformly: 10.7 % of finished non-default runs are slower than 2× default.
- Many hint sets collapse to the same plan: on JOB, 43,392 (query, hint, dop) states produce only 7,692 distinct plans.
- The `Oracle` class in the repository answers "plan / runtime for (query, hint set, dop)" lookups, and `query_explorer.py` prototypes exploration strategies.
- All data were collected sequentially on an idle 128-core Kunpeng-920 server with warmed caches and frozen statistics.

### SPQD structure

- `stack_query_templates_with_metadata.json`: templates, instance parameter bindings, auxiliary metadata.
- `training_metadata/`: table-content information used for featurization (e.g. vocabularies).
- `execution_data/hints/`: RCE-generated candidate plans per template, as pg\_hint\_plan hints.
- `execution_data/results/<template>/execution_output/`: latency of each candidate on each instance, plus plan-cover metadata.
- The repository's `DatabaseSimulator` serves lookups without a live database; the full archive is 2.7 GB.

### Dataset caveats

- hbo\_bench is small in queries (175) but large in pairs (\~67,000 (q, h) pairs over all three dop settings), so per-query splits are essential to avoid leakage.
- openGauss and PostgreSQL react differently to the same hint (e.g. disabling nested loops), so rules mined on hbo\_bench are not claimed to transfer.
- SPQD candidates are full plans rather than operator switches, so Context 1's hint attributes become "candidate id" attributes there.

## Metrics

Every result is reported with the metrics HERO and Eraser use, so numbers can be put side by side; guard-rail and rule-quality metrics are added on top. All metrics are computed per split type and averaged over folds or seeds (mean ± std).

For a policy π that picks a hint set π(q) for each query q, with default plan t\_def(q) and per-query oracle t\_opt(q):

```latex
\text{E2E boost} = \frac{T_{def} - T_{\pi}}{T_{def}}, \quad \text{boost of optimum} = \frac{T_{def} - T_{\pi}}{T_{def} - T_{opt}}, \quad T_{\pi} = \sum_q t(q, \pi(q))
```

```latex
R = \sum_{q:\ t(q,\pi(q)) > t_{def}(q)} \big(t(q,\pi(q)) - t_{def}(q)\big), \qquad B = \sum_{q:\ t(q,\pi(q)) \le t_{def}(q)} \big(t_{def}(q) - t(q,\pi(q))\big)
```

### Workload performance (comparable with prior work)

| Metric | Definition | Reported by |
| --- | --- | --- |
| Total workload time T\_π | Sum of execution (and, where available, planning) time | Bao, FASTgres, Lehmann et al., Eraser |
| E2E boost, % | 1 − T\_π / T\_def | HERO |
| Boost of optimum, % | Share of the oracle's gain that π captures | HERO |
| Geometric-mean speedup | GM over queries of t\_def(q) / t(q, π(q)) | Kepler |
| Tail latency | P95 / P99 of per-query latency, and the worst slowdown max r | Bao, Kepler |

### Regression metrics

| Metric | Definition | Reported by |
| --- | --- | --- |
| Degradation rate, % | Share of queries with r(q, π(q)) ≥ 1.2 | HERO |
| Timeout rate, % | Share of queries whose chosen plan hit the 2× timeout | HERO |
| Total regression R and benefit B | Formulas above | Eraser |
| Removed regression | 1 − R′/R after wrapping a selector with the guard rail | Eraser (ablation) |
| Kept benefit | B′/B after wrapping | Eraser |

- Timed-out runs enter T\_π at 2× the default time, which is a lower bound; results affected by this are flagged.

### Guard-rail metrics (new in this project)

| Metric | Definition |
| --- | --- |
| Veto precision / recall | Among vetoed (q, h), the share that are true regressions / among true regressions proposed by the selector, the share vetoed |
| False-veto rate | Share of beneficial hint choices that were vetoed or abstained on |
| Abstention rate | Share of (q, h) left undetermined, reported separately for "no hypothesis" and "conflicting hypotheses" |
| Decision cost | Wall time of lazy classification per query on the analysis machine (offline estimate only) |

### Rule and signature quality

| Metric | Definition |
| --- | --- |
| Rule-set size and length | Number of hypotheses used and mean number of attributes per premise |
| Support and Δ-stability | Per hypothesis or signature, as defined in the primer |
| Rule stability across folds | Jaccard similarity of rule sets mined on different folds or bootstrap samples |
| Signature coverage@k | Share of test regressions matched by at least one of the top-k signatures |
| Signature precision | Share of test pairs matching a signature that are regressions |
| Case-study agreement | Whether top signatures name operators and estimation errors reported as causes in Leis et al. (manual check) |

## Proposed methodology

The evaluation copies HERO's offline lookup setting and Lehmann et al.'s split discipline, and reports Eraser's regression/benefit metrics, so that each result has a direct counterpart in prior work.

### Setting

- **Offline lookup:** a policy's cost is read from hbo\_bench / SPQD instead of executing queries (HERO's approach).
- **Search space:** all 384 (hint set, dop) combinations on hbo\_bench; the oracle is the per-query minimum.
- **No online learning:** models are trained once per split, matching HERO's "static workload" and Eraser's "stable model" scenarios.

### Splits

| Split | Definition | Taken from | Difficulty |
| --- | --- | --- | --- |
| Leave-One-Out | One variant per JOB base query in test | Lehmann et al. | Easy |
| Random | Random query-level split, 5 seeds | Lehmann et al., HERO | Medium |
| Base Query | All variants of a JOB base query on one side, k-fold over the 33 base queries | Lehmann et al. | Hard |
| Default-plan structure | Test queries share no default logical plan with training queries | HERO | Hard |
| Fast-to-slow / slow-to-fast | Train on the fastest (slowest) queries by default runtime, test on the rest | HERO, Eraser (FAST/SLOW-IMDB) | Shift |
| JOB → SQ | Train on JOB, test on SQ (in-distribution vs OOD parts as in HERO) | HERO | Shift |
| SPQD instance / template | Held-out instances within a template; held-out templates | Kepler (instances) | Medium / hard |

All splits are made at query level, so no (q, h) pair of a test query is seen in training.

### Selectors and guard rails compared

| Role | Variant | Purpose |
| --- | --- | --- |
| Reference | Default plan | Lower reference (zero regressions by definition) |
| Reference | Oracle | Upper bound on gain |
| Reference | Best single global hint set (chosen on train) | Naive baseline that many papers omit |
| Selector | DT and GBDT on Context 1 attributes | Interpretable ML baselines |
| Selector | FASTgres-style: one GBDT per joined-table set | Published supervised baseline |
| Selector | HERO-like: reuse best hint of training queries with the same default plan, abstain otherwise | Published reliability baseline |
| Selector (optional) | TCNN latency model from [btcnn](https://github.com/handdl/btcnn) | Bao-like neural baseline |
| Guard rail | FCA strict and FCA veto-only | Proposed method |
| Guard rail | GBDT regression classifier with a probability threshold | Uncertainty-style control (Kepler analogue) |
| Guard rail | Unseen-feature filter (veto if any attribute value never occurred in training) | Simplified Eraser stage 1 |

Every selector is run bare and wrapped by every guard rail.

### Protocol

1. Parse all plans, build Contexts 1–2 (and 3 for SPQD), and freeze the attribute dictionary.
2. For each split and fold, train selectors and mine hypotheses on the training queries only.
3. Tune guard-rail parameters (minimum support s, tolerated counter-examples α, GBDT threshold) on an inner validation split of the training queries.
4. Apply each (selector, guard rail) pair to the test queries and read latencies from the table.
5. Compute the metrics of the Metrics section; repeat over folds and seeds.
6. Mine regression signatures on training pairs, then measure coverage@k and precision on test pairs.
7. Inspect the top-10 signatures manually against known failure modes (Leis et al.; HERO's index-nested-loop observation).

### Experiments

| ID | Question | Output |
| --- | --- | --- |
| E1 | RQ1: regressions removed and benefit kept by each guard rail, per selector | Table: T\_π, boost of optimum, degradation %, R′/R, B′/B |
| E2 | RQ2: same as E1 under the hard and shift splits | Table per split type |
| E3 | Trade-off curve: sweep s and α | Removed regression vs kept benefit, FCA vs GBDT threshold |
| E4 | Ablation: attribute groups (SQL only / + default plan / + hint set / + hinted-plan change / + Context 2-P subtree diff as G9), signature-derived proxy attributes, per-hint vs pooled context | Table |
| E5 | RQ3: regression signatures, k = 2 vs 3 | Coverage@k, precision, top-10 signature table with case notes |
| E6 | Interpretability comparison: FCA hypotheses vs DT paths vs SHAP top features | Rule count, length, stability across folds |
| E7 (optional) | Second DBMS: Context 1 and 3 on SPQD | Same metrics as E1 |

### Statistics

- Differences in T\_π between two policies are tested with a paired bootstrap over test queries (10,000 resamples, 95% interval).
- Degradation counts are small, so they are reported as counts and percentages, not only as percentages.

## Implementation plan

About 1,200 lines of new Python are needed; data access, concept mining, interval patterns and ML baselines are reused from existing packages. Everything runs in memory on a laptop, since no query is executed.

### Modules

| # | Module | Function | Reused implementation | New code (approx.) |
| --- | --- | --- | --- | --- |
| 1 | Data access | Lookup of plan, planning time and runtime per (query, hint set, dop) or (instance, candidate) | [hbo\_bench](https://github.com/zinchse/hbo_bench) `Oracle`; Kepler `DatabaseSimulator` from [google/kepler](https://github.com/google/kepler) | Thin adapters, 80 lines |
| 2 | SQL features | Tables, join count, predicate types per table | [sqlglot](https://github.com/tobymao/sqlglot) parser | 150 lines |
| 3 | Plan parser | EXPLAIN / EXPLAIN ANALYZE JSON → tree with operator, relation, estimated and actual rows | None (openGauss JSON field names must be checked against PostgreSQL's) | 200 lines |
| 4 | Plan diff and k-subtree enumeration | Added/removed labeled subtrees between default and hinted plan | None | 150 lines |
| 5 | Context builder | Binary object × attribute matrix, ordinal scaling, attribute dictionary, target columns, split ids | pandas, bitarray | 120 lines |
| 6 | Lazy JSM classifier | Allow / veto / abstain per (q, h) with support s and tolerance α | None; cross-checked against caspailleur on toy contexts | 150 lines |
| 7 | Hypothesis, implication and stability mining | Rule export, Δ-stability filter, signatures | [caspailleur](https://github.com/smartFCA/caspailleur) (`mine_concepts`, implication bases) | Wrappers, 60 lines |
| 8 | Interval patterns (SPQD) | Interval concepts and hypotheses over parameter vectors | [paspailleur](https://github.com/smartFCA/paspailleur) `IntervalPS` | Wrappers, 60 lines |
| 9 | Baseline selectors | DT, GBDT, FASTgres-style per-context GBDT, HERO-like same-default-plan reuse, optional TCNN | scikit-learn, LightGBM; [btcnn](https://github.com/handdl/btcnn) for TCNN | 160 lines |
| 10 | Baseline guard rails | GBDT probability threshold; unseen-feature filter | scikit-learn | 50 lines |
| 11 | Evaluation harness | Splits, policy application, all metrics, bootstrap tests | Split lists from [lqo\_ml\_perspective](https://github.com/edualc/lqo_ml_perspective) | 200 lines |
| 12 | Explanations and figures | SHAP for GBDT, rule and signature tables, trade-off plots | shap, matplotlib | 100 lines |

Alternatives if a package does not fit: [FCApy](https://github.com/EgorDudyrev/FCApy) (lattices, decision lattices) and fcaR (R, implication bases and lattice drawing).

### Interfaces fixed before parallel work

- **Context file:** Parquet table with one row per object, binary attribute columns, `target_regress`, `ratio`, `query_id`, `hint_id`, `dop`, `split_*` columns; plus `attributes.json` mapping each column to a readable description.
- **Rule file:** JSON list of `{premise: [attr], target, support, delta_stability, covered_object_ids}`.
- **Policy:** a function `policy(query_id) -> (hint_id, dop) | None`, where `None` means "run the default plan".
- **Evaluation API:** `evaluate(policy, split) -> dict` returning every metric in the Metrics section.

### Performance notes

- Naive lazy JSM on the pooled context costs |G₊|·|G₋|·|M| per test object, which is too slow for \~67,000 pairs.
- Two standard reductions keep it fast:
  - Compare a test pair only with training pairs of the same hint set (or the same join-hint bits), leaving at most \~175 examples per class.
  - Deduplicate identical descriptions (hbo\_bench has 7,692 distinct plans for 43,392 JOB states) and, for the pooled variant, subsample examples as in Kuznetsov 2013.
- Attribute sets are stored as Python integers or packed NumPy arrays, so intersection and containment tests are bitwise operations.

### Suggested repository layout

```
fca-hbo/
  data/            # downloaded hbo_bench / SPQD (not committed)
  fcahbo/
    io/            # module 1
    features/      # modules 2-5
    fca/           # modules 6-8
    baselines/     # modules 9-10
    eval/          # module 11
  notebooks/       # module 12, figures for the paper
  configs/         # thresholds, splits, attribute scales
```

## Risks and open questions

The main risk is that hard splits leave most test queries undetermined, so the guard rail removes regressions only by falling back to the default plan; this outcome is still reportable if the kept-benefit curve is compared fairly with the GBDT-threshold control.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Few queries (113 JOB, 40 SQ, 22 TPC-H) | High abstention under Base Query and structure splits | Report abstention explicitly; use relaxed hypotheses (α > 0); add SPQD for scale |
| Results specific to openGauss | Rules do not transfer to PostgreSQL | State the scope; repeat the guard-rail experiment on SPQD (PostgreSQL) |
| Attribute explosion from ordinal scaling | Many trivial hypotheses, slow mining | Coarse log-scale buckets; Δ-stability and support filters |
| Projection loss in Context 2 | Signatures miss long-range plan structure | Compare k = 2 and 3; state the projection as a formal approximation |
| Timeouts censor runtimes | T\_π is a lower bound for policies that hit timeouts | Flag affected numbers; labels at the 1.2× threshold are unaffected |
| Novelty claim incomplete | A prior FCA-for-query-optimization paper may exist | Keyword sweep of DBLP / Semantic Scholar and ICFCA, CLA, CONCEPTS proceedings in week 1 |
| Comparison with HERO and Eraser is indirect | Their full systems are not re-run | Re-implement their core mechanisms as baselines (same-default-plan reuse; unseen-feature filter) and say so |

### Open questions

- [ ] Is 1.2× the right regression threshold, or should results be shown for 1.1×, 1.2× and 2×?
- [ ] Do Lehmann et al.'s or Eraser's artifacts include stored plans and latencies usable as a third dataset?
- [ ] Should the dop dimension be kept, or should the main experiments use dop = 64 (openGauss default) only?
- [ ] Does openGauss EXPLAIN JSON expose estimated and actual rows under the same keys as PostgreSQL?
- [ ] Which selector is the main one to wrap in the headline table (GBDT or HERO-like)?

## References

Linked entries were opened while preparing this document; entries without links are cited from memory and should be checked before submission.

### Query optimization

- Marcus et al. Bao: Making Learned Query Optimization Practical. SIGMOD 2021. [arXiv](https://arxiv.org/abs/2004.03814), [PDF](https://people.csail.mit.edu/tatbul/publications/bao_sigmod21.pdf)
- Woltmann et al. FASTgres: Making Learned Query Optimizer Hinting Effective. PVLDB 16(11), 2023. [PDF](https://www.vldb.org/pvldb/vol16/p3310-habich.pdf)
- Doshi et al. Kepler: Robust Learning for Faster Parametric Query Optimization. SIGMOD 2023. [arXiv](https://arxiv.org/abs/2306.06798)
- Zinchenko & Iazov. HERO: Hint-Based Efficient and Reliable Query Optimizer. arXiv 2024. [arXiv](https://arxiv.org/abs/2412.02372)
- Weng et al. Eraser: Eliminating Performance Regression on Learned Query Optimizer. PVLDB 17(5), 2024. [PDF](https://www.vldb.org/pvldb/vol17/p926-zhu.pdf)
- Lehmann, Sulimov & Stockinger. Is Your Learned Query Optimizer Behaving As You Expect? A Machine Learning Perspective. PVLDB 17(7), 2024. [arXiv](https://arxiv.org/abs/2309.01551)
- Leis et al. How Good Are Query Optimizers, Really? PVLDB 9(3), 2015. [PDF](https://www.vldb.org/pvldb/vol9/p204-leis.pdf)
- Anneser et al. AutoSteer: Learned Query Optimization for Any SQL Database. PVLDB 16(12), 2023. [PDF](https://vldb.org/pvldb/vol16/p3515-anneser.pdf)
- Zhang et al. Deploying a Steered Query Optimizer in Production at Microsoft (QO-Advisor). SIGMOD 2022.
- Ammerlaan et al. PerfGuard: Deploying ML-for-Systems without Performance Regressions, Almost! PVLDB 14(13), 2021.
- Zhu et al. Lero: A Learning-to-Rank Query Optimizer. PVLDB 16(6), 2023.

### FCA and pattern structures

- Ganter & Wille. Formal Concept Analysis: Mathematical Foundations. Springer, 1999.
- Ganter & Kuznetsov. Formalizing Hypotheses with Concepts. ICCS 2000, LNAI 1867.
- Ganter & Kuznetsov. Pattern Structures and Their Projections. ICCS 2001, LNCS 2120. [DOI](https://doi.org/10.1007/3-540-44583-8_10)
- Kuznetsov & Obiedkov. Comparing performance of algorithms for generating concept lattices. JETAI 14(2–3), 2002.
- Kuznetsov. Complexity of learning in concept lattices from positive and negative examples. Discrete Applied Mathematics 142, 2004.
- Kuznetsov. On stability of a formal concept. Annals of Mathematics and Artificial Intelligence 49, 2007.
- Kaytoue, Kuznetsov, Napoli & Duplessis. Mining gene expression data with pattern structures in formal concept analysis. Information Sciences 181(10), 2011.
- Kuznetsov. Fitting Pattern Structures to Knowledge Discovery in Big Data. ICFCA 2013, LNCS 7880. [DOI](https://doi.org/10.1007/978-3-642-38317-5_17), [open copy](https://eship.hse.ru/data/2014/05/19/1322069822/78800254.pdf)
- Buzmakov, Kuznetsov & Napoli. Revisiting Pattern Structure Projections. ICFCA 2015. [arXiv](https://arxiv.org/abs/1506.05018)

### Datasets and software

- [hbo\_bench](https://github.com/zinchse/hbo_bench), [HERO code](https://github.com/zinchse/hero), [btcnn](https://github.com/handdl/btcnn)
- [Kepler and SPQD](https://github.com/google/kepler)
- [lqo\_ml\_perspective](https://github.com/edualc/lqo_ml_perspective) (Lehmann et al. splits)
- [Eraser code](https://github.com/duoyw/Eraser)
- [FASTgres code](https://github.com/db-tu-dresden/FASTgres-PVLDBv16)
- [caspailleur](https://github.com/smartFCA/caspailleur), [paspailleur](https://github.com/smartFCA/paspailleur), [FCApy](https://github.com/EgorDudyrev/FCApy)
