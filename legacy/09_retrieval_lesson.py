# Databricks notebook source

# MAGIC %md
# MAGIC # Advanced Retrieval & Context Engineering
# MAGIC
# MAGIC **Format**: For each question, write your answer in the cell below it. We'll discuss as a group afterward.
# MAGIC
# MAGIC **Reference notebooks** (in this repo):
# MAGIC | Notebook | Architecture |
# MAGIC |----------|-------------|
# MAGIC | `02a_simple_rag.py` | Single-agent RAG with one vector index (LangGraph) |
# MAGIC | `02b_parallel_rag.py` | Orchestrator → parallel vector workers → synthesizer → judge |
# MAGIC | `03_context_for_genie.py` | 4-way routing with Genie integration + context rewriting |
# MAGIC | `06a_dspy_simple_rag.py` | DSPy `ChainOfThought` RAG |
# MAGIC | `06b_custom_simple_rag.py` | Custom RAG (no framework, raw OpenAI calls) |
# MAGIC | `07a_dspy_agent_supervisor.py` | DSPy `ReAct` supervisor with retrieval + summarization tools |
# MAGIC | `07b_custom_agent_supervisor.py` | Custom supervisor with function-calling loop |
# MAGIC | `08_dspy_optimization.py` | MIPROv2 prompt optimization over the DSPy RAG module |
# MAGIC
# MAGIC **External reference**: [dbxmetagen](https://github.com/databricks/dbxmetagen) -- a metadata intelligence platform with vector search, knowledge graphs, and GraphRAG.

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 1: RAG Architecture Trade-offs (Simple vs Parallel)
# MAGIC
# MAGIC *Reference: `02a_simple_rag.py`, `02b_parallel_rag.py`, `06a_dspy_simple_rag.py`, `06b_custom_simple_rag.py`*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q1 — Parallelism in Retrieval
# MAGIC
# MAGIC The simple RAG (`02a`) queries a **single** vector index. The parallel RAG (`02b`) fans out to **4 indexes** (genes, proteins, pathways, compounds) via LangGraph's `Send`, then merges results in a synthesizer.
# MAGIC
# MAGIC 1. What are the **latency**, **relevance**, and **failure-mode** trade-offs of single-index vs multi-index parallel retrieval?
# MAGIC 2. Under what conditions does parallelism actually **hurt** retrieval quality? (Think about noise, conflicting results, synthesis errors.)
# MAGIC 3. The parallel workers each return a `confidence` score. How reliable is self-reported confidence from an LLM, and how would you calibrate it?
# MAGIC
# MAGIC *Hint: Look at the `merge_worker_results` reducer in `02b` and think about what happens when Worker 1 returns high-confidence noise.*

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Parallelism adds latency only at the merge/synthesis step (wall-clock is max of workers, not sum). But irrelevant results from one worker dilute the synthesis.
# MAGIC - Self-reported LLM confidence is notoriously uncalibrated. Better: use retrieval scores (cosine similarity) as a proxy, or train a lightweight calibration model on held-out data.
# MAGIC - Failure modes: one worker returns empty results (index miss), synthesizer hallucinates a connection between unrelated worker outputs, judge can't distinguish synthesis quality from verbosity.
# MAGIC - Parallelism hurts when the question is narrow (only one domain relevant) -- the other workers add noise that the synthesizer must filter.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q2 — Routing Failures and Fallbacks
# MAGIC
# MAGIC In `02b`, the orchestrator classifies each query as `"sql"` or `"vector"` using a single LLM call with a one-word response. In `03`, this expands to 4 routes: `sql`, `genie`, `genie_context`, `vector`.
# MAGIC
# MAGIC 1. What happens when the routing decision is **wrong**? (e.g., a semantic question gets routed to SQL, or a counts question goes to vector search)
# MAGIC 2. Design a **fallback strategy** that detects routing errors without doubling latency.
# MAGIC 3. How would you evaluate routing accuracy offline? What does a "routing test set" look like?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Wrong route → either empty/garbage result or wasted tokens. SQL route for a semantic question returns nothing useful; vector route for a counts question returns prose instead of numbers.
# MAGIC - Fallback strategies: (a) speculative execution -- run both paths in parallel, pick the better result (expensive); (b) confidence gating -- if the routed path returns low-confidence or empty, try the other; (c) classifier ensemble -- use embedding similarity + keyword rules + LLM as a voting ensemble.
# MAGIC - A routing test set needs: query, gold route, and rationale. Build it from production logs by labeling which route *actually* produced the best answer.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q3 — Post-hoc Judging vs Inline Re-ranking
# MAGIC
# MAGIC In `02b`, the **judge node** evaluates the synthesizer's output *after* all retrieval and synthesis is complete. It checks whether the synthesis reflects the worker results, assesses confidence, and identifies gaps.
# MAGIC
# MAGIC 1. What are the **costs** (latency, tokens, complexity) of this post-hoc evaluation?
# MAGIC 2. Compare this to **inline re-ranking** (scoring retrieved passages before they reach the synthesizer). What does each approach catch that the other misses?
# MAGIC 3. Redesign the judge to be **retrieval-aware**: it can trigger **re-retrieval** with a modified query if it detects gaps. What signals should trigger re-retrieval, and how do you prevent infinite loops?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Post-hoc judge adds one full LLM call of latency. It catches synthesis errors (hallucinated connections, dropped facts) but can't fix bad retrieval -- the passages are already consumed.
# MAGIC - Inline re-ranking (e.g., cross-encoder scoring, MMR diversity) catches irrelevant passages *before* generation, reducing hallucination risk. But it can't evaluate the coherence of the final answer.
# MAGIC - Best of both: re-rank before synthesis + lightweight judge after. Re-retrieval trigger signals: low cosine similarity in retrieved passages, judge detects "insufficient information", answer contradicts retrieved evidence. Bound loops with a max retry count (1-2) and monotonically increasing query specificity.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 2: DSPy vs LangGraph — Framework Philosophy
# MAGIC
# MAGIC *Reference: `06a` vs `02a`, `07a` vs `07b`, `08_dspy_optimization.py`*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q4 — Signatures vs Static Prompts
# MAGIC
# MAGIC DSPy treats prompts as **signatures** (`"context, question -> answer"`) that MIPROv2 can automatically optimize with few-shot examples and instruction tuning. LangGraph treats prompts as **static strings** embedded in node functions.
# MAGIC
# MAGIC 1. What are the implications for **prompt maintenance** over time? (Think: model upgrades, domain drift, new use cases.)
# MAGIC 2. How would you **A/B test** prompt changes in each framework?
# MAGIC 3. DSPy's optimization is automatic but opaque. LangGraph's prompts are manual but transparent. For a **regulated industry** (finance, healthcare), which trade-off would you choose and why?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - DSPy: re-run optimization when model changes → prompts auto-adapt. But you lose interpretability of *why* a prompt works. LangGraph: every prompt change is a code change → version controlled, reviewable, but manual effort.
# MAGIC - A/B testing in DSPy: save optimized programs as JSON, load different versions per request. In LangGraph: feature flags around prompt strings, or deploy separate graph versions.
# MAGIC - Regulated industries often need explainability of *every component*. DSPy's auto-optimized prompts may not pass audit. But DSPy's `inspect_history()` and saved programs provide some transparency. The real answer: use DSPy for exploration, freeze the best prompt into a static LangGraph node for production.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q5 — Tool Calling: Implicit vs Explicit
# MAGIC
# MAGIC DSPy's `ReAct` (`07a`) manages tool calling internally -- it decides when to call `search_databricks_docs` and `summarize_passages` as part of its reasoning loop. LangGraph (`02b`) gives you explicit control: you define nodes, edges, routing functions, and state reducers.
# MAGIC
# MAGIC 1. For a system that needs **deterministic audit trails** (e.g., every retrieval decision must be logged with rationale), which approach is safer? What would you need to add to each framework to meet this requirement?
# MAGIC 2. DSPy's ReAct can call tools in any order. LangGraph's graph constrains the execution order. When is **unconstrained** tool ordering an advantage, and when is it dangerous?
# MAGIC 3. How does each approach handle **tool failures** (e.g., vector search returns 0 results, SQL times out)?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - LangGraph is inherently more auditable: each node transition is a discrete, logged event in the state. DSPy's ReAct loop is a single trace -- you'd need MLflow tracing + custom callbacks to get equivalent visibility.
# MAGIC - Unconstrained tool ordering is powerful for exploratory tasks (the agent discovers what it needs). It's dangerous when tools have side effects or when ordering affects correctness (e.g., must check permissions before accessing data).
# MAGIC - Tool failures: LangGraph lets you define explicit error-handling edges. DSPy's ReAct typically retries or gives up after `max_iters` -- you'd need to wrap tools with error handling yourself.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q6 — Prompt Optimization Failure Modes
# MAGIC
# MAGIC MIPROv2 (`08`) optimizes instructions and few-shot examples using an LLM-as-judge metric on a training set of 20 examples. The optimized program is saved to JSON for reuse.
# MAGIC
# MAGIC 1. What are the **failure modes** of this optimization? (Think: overfitting to 20 examples, judge bias, distribution shift between train and production queries.)
# MAGIC 2. After deploying an optimized prompt, how would you **detect regression** in production? What metrics would you track?
# MAGIC 3. The judge uses `dspy.ChainOfThought` with a binary "yes/no" correctness signal. How would you improve this metric to capture **partial correctness**, **hallucination**, and **retrieval quality**?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - 20 examples is very small -- high variance in optimization outcome. The optimized prompt may exploit quirks of the training set. Mitigation: use a held-out validation set, run optimization multiple times, take the ensemble.
# MAGIC - Production regression detection: track answer length distribution, retrieval score distributions, user feedback signals, LLM-as-judge scores on a rolling sample. Alert on distribution shift (KL divergence, PSI).
# MAGIC - Better metrics: Likert-scale correctness (1-5), separate hallucination detector (does the answer contain claims not in the context?), retrieval precision@k, RAGAS-style faithfulness + relevance scores.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 3: Context Engineering for Genie
# MAGIC
# MAGIC *Reference: `03_context_for_genie.py`*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q7 — Context Rewriting vs HyDE
# MAGIC
# MAGIC In `03`, the **context rewriter** takes vector search results and the original question, then rewrites the question with explicit entity IDs for Genie:
# MAGIC
# MAGIC > *"What compounds do we have for kinases?"* → *"Show me data for compounds COMP_0048, COMP_0052 that target kinases, including their confidence scores and bioavailability"*
# MAGIC
# MAGIC This is essentially **query expansion via retrieval**.
# MAGIC
# MAGIC 1. How does this differ from **HyDE** (Hypothetical Document Embeddings), where you generate a hypothetical answer first and use its embedding for retrieval?
# MAGIC 2. When would context rewriting **fail**? When would HyDE fail? Are there queries where **both** fail?
# MAGIC 3. The rewriter uses an LLM to extract IDs from vector search results. What happens if the vector search returns **wrong entities** and the rewriter faithfully includes them?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Context rewriting is grounded in *actual* retrieved data -- it extracts real IDs. HyDE is grounded in the LLM's parametric knowledge -- it generates a plausible-sounding document that may not exist.
# MAGIC - Context rewriting fails when vector search returns irrelevant entities (garbage in → garbage out to Genie). HyDE fails when the LLM's parametric knowledge is wrong or outdated (the hypothetical document is in a different embedding neighborhood than the real one).
# MAGIC - Both fail on truly novel entities that aren't in the index AND that the LLM hasn't seen. Error propagation: the rewriter has no way to verify entity correctness -- it trusts vector search. A verification step (check that IDs exist in the source table) would help.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q8 — Routing with Partial Retrieval
# MAGIC
# MAGIC The 4-way orchestrator in `03` classifies intent (`sql` / `genie` / `genie_context` / `vector`) **before any retrieval happens**, using only the raw query text.
# MAGIC
# MAGIC 1. What happens when the question is **ambiguous**? (e.g., "Tell me about our kinase data" -- is this a semantic question or a structured data request?)
# MAGIC 2. Design a routing strategy that uses **partial retrieval** (a lightweight, fast retrieval step) to inform the routing decision. What would you retrieve, and how would you use it?
# MAGIC 3. What is the latency cost of this "retrieve-then-route" approach, and how would you minimize it?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Ambiguous queries get misrouted ~30-50% of the time with single-LLM classification. The routing prompt tries to be exhaustive but can't cover all edge cases.
# MAGIC - Partial retrieval strategy: (a) run a fast top-1 vector search (cheap, ~50ms), (b) check if the result is a table/column doc (→ structured data, route to genie) or an entity/concept doc (→ semantic, route to vector), (c) check if the query contains aggregation keywords (count, average, top N → sql/genie).
# MAGIC - Latency cost: one extra vector search call (~50-100ms). Minimize by: caching frequent queries, using a lightweight embedding model for routing, or pre-classifying query patterns with a fine-tuned classifier.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q9 — Feedback Loops and Retry Bounds
# MAGIC
# MAGIC In `03`, the **quality check** node after Genie evaluates the response. If it fails, the system retries via the context fetcher → vector workers → context rewriter → Genie path. This creates a **feedback loop**.
# MAGIC
# MAGIC 1. What are the risks of this loop? (Cost, latency, infinite retry, oscillation between strategies.)
# MAGIC 2. How would you **bound** this loop? What **signal** would you use to decide "give up and return the best available answer"?
# MAGIC 3. The quality check uses binary pass/fail. Design a **graded quality signal** that allows partial retries (e.g., "the data is right but incomplete -- try expanding the query" vs "completely wrong -- try a different route").

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Current implementation only retries once (direct genie → fail → context fetcher path). But extending this creates: cost explosion (each retry is 3-4 LLM calls + vector search), latency (seconds per retry), and oscillation (retry produces the same bad result).
# MAGIC - Bounding: max 2 retries, exponential backoff on scope (first retry: add context, second retry: fall back to vector-only). Signal to give up: if retrieval scores don't improve between retries, or if the rewritten query is identical to the previous one.
# MAGIC - Graded signals: (a) "data correct but incomplete" → expand num_results, broaden query; (b) "wrong entities" → re-retrieve with negation; (c) "format error" → reformat without re-retrieval; (d) "total failure" → fall back to vector-only synthesis.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 4: Vector Index Design
# MAGIC
# MAGIC *Reference: dbxmetagen's `metadata_documents` index — a single vector index containing 5 different document types (table, column, entity, metric_view, fk_relationship) with managed embeddings via `databricks-gte-large-en`.*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q10 — Multi-Type Indexes and Embedding Space Geometry
# MAGIC
# MAGIC dbxmetagen stores 5 different `doc_type`s in a **single** vector index:
# MAGIC
# MAGIC | doc_type | Example content |
# MAGIC |----------|----------------|
# MAGIC | `table` | Rich narrative: domain, relationships, FK joins, row count |
# MAGIC | `column` | Column name, data type, classification, FK role |
# MAGIC | `entity` | Entity name, type, role, description, source tables |
# MAGIC | `metric_view` | Metric name, measures, dimensions, sample questions |
# MAGIC | `fk_relationship` | FK definition, join expression, confidence, reasoning |
# MAGIC
# MAGIC 1. What are the **embedding space implications** of mixing these fundamentally different document structures in one index? (Think about cluster separation, nearest-neighbor quality, and query bias.)
# MAGIC 2. Would **separate indexes per doc_type** improve retrieval precision? What would you lose?
# MAGIC 3. How would you use **metadata filtering** (e.g., `doc_type = 'table'`) at query time to get the best of both worlds?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Mixed doc types create a heterogeneous embedding space. Short column docs ("customer_id, STRING, primary key") occupy a different region than rich table narratives. A query like "customer data" may retrieve column docs when you wanted table-level context, because the column doc is a closer lexical match.
# MAGIC - Separate indexes: better precision per type, but you lose cross-type discovery (a query about "revenue metrics" won't find the FK relationship that connects the tables). Also: 5x index management overhead, 5x embedding compute.
# MAGIC - Best of both: single index + metadata filters. Route broad queries to unfiltered search; route specific queries (e.g., "what columns have PII") to `doc_type = 'column'` filter. Hybrid search (keyword + semantic) also helps because column names are often keyword-matchable.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q11 — Embedding Model Divergence
# MAGIC
# MAGIC dbxmetagen uses **two different embedding models**:
# MAGIC - `databricks-gte-large-en` for the vector search index (managed embeddings on `metadata_documents`)
# MAGIC - `databricks-bge-large-en` for graph node embeddings (stored in `graph_nodes.embedding`, used for similarity edges)
# MAGIC
# MAGIC 1. Why might you intentionally choose **different** embedding models for vector search vs graph similarity?
# MAGIC 2. When you query with the same text across both systems, the embedding neighborhoods will differ. What problems does this create for the `expand_vs_hits` bridge (which maps VS results → graph nodes)?
# MAGIC 3. How would you **align** the two embedding spaces? Is alignment even necessary given the `node_id` join?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Different models for different tasks: GTE may be better for passage retrieval (trained on MSMARCO-like data), BGE may be better for short-text similarity (entity names, column descriptions). The optimal model depends on the input distribution.
# MAGIC - The `expand_vs_hits` bridge uses `node_id` (a string join), NOT embedding similarity -- so embedding space divergence doesn't directly break the bridge. But: `find_similar_nodes` (graph side) and `search_metadata` (VS side) may return *different* neighbors for the same concept, creating inconsistent context.
# MAGIC - Alignment options: (a) use the same model everywhere (simplest), (b) learn a linear projection between spaces (Procrustes alignment), (c) accept divergence and use `node_id` joins as the canonical bridge. Option (c) is what dbxmetagen does -- pragmatic and sufficient.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q12 — Content Construction and Retrieval Precision
# MAGIC
# MAGIC The `content` column in `metadata_documents` is constructed **differently per doc_type**:
# MAGIC - **Tables**: full narrative with domain, relationships, FK joins, row count, column properties
# MAGIC - **Columns**: name, type, comment, classification, FK role
# MAGIC - **Entities**: name, type, role, description, source tables, relationships
# MAGIC
# MAGIC 1. How does this **heterogeneous content construction** affect retrieval precision? (A table doc might be 500 tokens; a column doc might be 30 tokens.)
# MAGIC 2. Longer documents tend to have **higher recall but lower precision** in embedding-based retrieval. How would you balance this across doc types?
# MAGIC 3. **Design exercise**: Write a content template for a new doc_type called `data_quality_issue` that would be embedded alongside the existing types. What fields would you include, and how would you structure the text for optimal retrieval?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Token length asymmetry: long table docs have more "surface area" for matching, so they dominate retrieval results. Short column docs only match on very specific queries. This creates systematic bias toward table-level results.
# MAGIC - Balancing strategies: (a) normalize document lengths (summarize tables, expand columns), (b) use separate retrieval calls with doc_type filters, (c) post-retrieval re-ranking with a cross-encoder that's length-aware, (d) chunk long documents and deduplicate at the doc level.
# MAGIC - `data_quality_issue` template should include: issue type (nulls, duplicates, outliers), affected table + column, severity, detection date, sample values, and recommended action. Structure as a natural-language paragraph so the embedding captures the *semantics*, not just the field names.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 5: GraphRAG on Databricks
# MAGIC
# MAGIC *Reference: dbxmetagen's knowledge graph (graph_nodes, graph_edges), similarity edges, deep analysis agent, and metadata tools.*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q13 — "Retrieve then Traverse" vs Microsoft GraphRAG
# MAGIC
# MAGIC dbxmetagen uses a **"retrieve then traverse"** pattern:
# MAGIC 1. `search_metadata` → semantic search over `metadata_documents`
# MAGIC 2. Extract `node_id` from hits
# MAGIC 3. `expand_vs_hits` → 1-hop graph expansion from those node_ids
# MAGIC 4. `traverse_graph` → multi-hop BFS exploration
# MAGIC
# MAGIC Microsoft's GraphRAG uses a fundamentally different approach:
# MAGIC 1. Build **community summaries** via hierarchical clustering (Leiden algorithm)
# MAGIC 2. **Map** each community summary against the query
# MAGIC 3. **Reduce** community answers into a final response
# MAGIC
# MAGIC Questions:
# MAGIC 1. What types of questions does each approach handle **better**? (Think: local/specific vs global/thematic queries.)
# MAGIC 2. How would you implement **community detection** on Databricks using the existing `graph_nodes` / `graph_edges` Delta tables? What compute would you use?
# MAGIC 3. Could you **combine** both approaches? Describe a hybrid architecture.

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - dbxmetagen's approach excels at **local** queries ("what tables are related to this customer entity?") because it starts from a specific node and expands. Microsoft GraphRAG excels at **global** queries ("what are the main themes in this dataset?") because community summaries capture high-level structure.
# MAGIC - Community detection on Databricks: (a) export edges to a NetworkX graph in a single-node job, run Leiden, write communities back to Delta; (b) use GraphFrames on Spark for connected components, then hierarchical clustering; (c) use Spark's label propagation (approximate but scalable). For <100K nodes, NetworkX on a single driver is fine.
# MAGIC - Hybrid: use community summaries for query classification (which community is relevant?), then switch to "retrieve then traverse" within that community. Community summaries act as a coarse-grained index over the graph.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q14 — Similarity Edge Blocking Strategies
# MAGIC
# MAGIC dbxmetagen computes **similarity edges** between graph nodes via cosine similarity on embeddings:
# MAGIC - Threshold: 0.7–0.8
# MAGIC - For **large graphs** (5000+ nodes), full cross-join is infeasible, so **blocking** is used:
# MAGIC   - **Intra-domain**: compare nodes within the same `domain`
# MAGIC   - **Cross-domain**: only compare columns whose names match `(_id|_key|_code)$`
# MAGIC - Top `max_edges_per_node` (10–15) edges are kept per node.
# MAGIC
# MAGIC Questions:
# MAGIC 1. What are the **precision/recall trade-offs** of this blocking strategy? What valid similarity edges will it miss?
# MAGIC 2. The `_id/_key/_code` regex for cross-domain blocking is a strong heuristic. When does it **break**? Design a more general blocking scheme.
# MAGIC 3. For a **healthcare ontology** with entities like diagnoses, procedures, medications, and lab results — design a blocking scheme that captures clinically meaningful similarities while remaining computationally feasible.

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - The blocking strategy has high precision (same-domain nodes are likely similar) but misses cross-domain semantic similarity (e.g., a "patient_age" column in demographics and a "subject_age" column in clinical trials are similar but in different domains and don't match `_id/_key/_code`).
# MAGIC - Better blocking: (a) LSH (locality-sensitive hashing) on embeddings for approximate nearest neighbors -- no domain or naming assumptions; (b) coarse clustering (k-means on embeddings) and only compare within + adjacent clusters; (c) use the ontology itself as a blocking key (same entity_type → compare).
# MAGIC - Healthcare blocking: block by (a) same LOINC/SNOMED category, (b) same clinical department, (c) embedding LSH buckets. Capture medication-lab interactions by allowing cross-block comparisons for known interaction patterns (e.g., medication → lab result edges from clinical knowledge bases).
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q15 — Plan Verification in Multi-Stage Agents
# MAGIC
# MAGIC dbxmetagen's deep analysis agent uses a **4-stage pipeline**: `plan → retrieve → analyze → respond`. A supervisor LLM routes between stages. The retrieval stage is a ReAct agent with **9 tools** including vector search, graph traversal, SQL, and the VS→graph bridge.
# MAGIC
# MAGIC 1. What happens when the **planner's plan is wrong**? (e.g., it says "search for patient data" but the graph has no patient nodes -- only "subject" nodes.)
# MAGIC 2. How would you implement **plan verification** -- checking whether the plan is feasible *before* executing it?
# MAGIC 3. How would you implement **plan revision** -- updating the plan *during* retrieval based on what's actually found? What state would you need to track?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Wrong plans waste retrieval budget: the ReAct agent burns through `max_iters` searching for something that doesn't exist, then returns empty or hallucinated results. The analyst then works with garbage.
# MAGIC - Plan verification: (a) lightweight pre-flight check -- query graph_nodes for the entities mentioned in the plan, verify they exist; (b) schema-aware planning -- include the list of available node_types and domains in the planner's context; (c) plan-as-query -- convert the plan into test queries and check if they return results.
# MAGIC - Plan revision: after each retrieval step, compare actual results to expected results. If a step returns empty, revise the plan (e.g., broaden the search term, try synonyms, switch from graph traversal to SQL). Track: original plan, executed steps, results per step, revision history.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q16 — Design Exercise: GraphRAG from Scratch on Databricks
# MAGIC
# MAGIC You're building a **GraphRAG system from scratch** on Databricks for a large enterprise data catalog (10,000+ tables, 500,000+ columns, 50+ domains).
# MAGIC
# MAGIC Design your architecture. For each component, justify your choice:
# MAGIC
# MAGIC | Component | Options to consider |
# MAGIC |-----------|-------------------|
# MAGIC | **Graph storage** | Delta tables, Lakebase (managed PostgreSQL), Neo4j on Databricks, or a hybrid |
# MAGIC | **Traversal engine** | SQL queries on Delta/Lakebase, GraphFrames on Spark, NetworkX in driver, or REST API |
# MAGIC | **Embedding pipeline** | Spark Declarative Pipeline (SDP) for incremental updates, batch job, or real-time |
# MAGIC | **Retrieval strategy** | VS-first → graph expand, graph-first → VS enrich, or parallel VS + graph |
# MAGIC | **Community detection** | For global queries — Leiden, label propagation, or embedding clustering |
# MAGIC
# MAGIC Sketch an architecture diagram in your answer.

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - **Graph storage**: Delta tables are sufficient for batch traversal; Lakebase PostgreSQL is better for low-latency point lookups in a serving context (dbxmetagen uses both with a fallback). At 10K tables / 500K columns, the graph fits in PostgreSQL easily.
# MAGIC - **Traversal**: SQL-based BFS (recursive CTEs or iterative queries) works for 1-3 hops. For deeper traversal or complex path queries, consider GraphFrames or export to NetworkX. dbxmetagen's iterative BFS in Python is pragmatic for ≤5 hops.
# MAGIC - **Embedding pipeline**: SDP (streaming table) for incremental embedding updates as new tables/columns are cataloged. Batch recomputation for model upgrades. Real-time is overkill for catalog metadata.
# MAGIC - **Retrieval**: VS-first → graph expand is the pragmatic default (fast semantic entry point, then structured expansion). Graph-first is better when you know the starting node (e.g., "explore relationships of table X"). Parallel is expensive but most comprehensive.
# MAGIC - **Community detection**: Leiden for high-quality communities (run offline, store as a node attribute). Use community labels as a coarse-grained routing signal for queries.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 6: Production Retrieval Systems
# MAGIC
# MAGIC *Synthesis across all notebooks and architectures.*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q17 — Unified Retrieval Endpoint
# MAGIC
# MAGIC You need to serve **all three architectures** (simple RAG, parallel RAG, Genie-with-context) behind a **single Model Serving endpoint**.
# MAGIC
# MAGIC 1. How would you design the **routing layer** that decides which architecture handles each query?
# MAGIC 2. What **signals** would you use? Consider: query complexity, required data sources, latency SLA, cost budget, and historical performance.
# MAGIC 3. How would you handle **graceful degradation**? (e.g., Genie is down, vector search is slow, one index is stale)
# MAGIC 4. How would you **evaluate** this unified system end-to-end? What does the test set look like?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Routing layer: cascading classifier. First: keyword/pattern rules (aggregation keywords → Genie, "explain" / "what is" → simple RAG). Then: lightweight embedding classifier trained on historical query→architecture performance data. Finally: LLM fallback for ambiguous queries.
# MAGIC - Signals: query token count (short → simple, long → parallel), presence of entity names (→ Genie with context), question type (factoid → simple, comparative → parallel, analytical → Genie).
# MAGIC - Graceful degradation: health checks per architecture, automatic fallback chain (Genie → parallel → simple). Cache recent successful results for common queries. Circuit breaker pattern for consistently failing paths.
# MAGIC - Evaluation: stratified test set with queries labeled by "ideal architecture" + gold answers. Metrics: answer quality (LLM judge), latency p50/p95, cost per query, routing accuracy. Track per-architecture performance separately.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q18 — End-to-End Retrieval Optimization
# MAGIC
# MAGIC DSPy's MIPROv2 optimizes the **generation** step (prompts, few-shot examples) but treats retrieval as a fixed function. The retrieval step (`similarity_search` with hardcoded `num_results=5`) is never optimized.
# MAGIC
# MAGIC 1. How would you optimize **retrieval itself**? Consider: query rewriting, re-ranking, adaptive `num_results`, index selection, and hybrid search (keyword + semantic) tuning.
# MAGIC 2. Design an **end-to-end optimization pipeline** that tunes retrieval and generation **jointly**. What is your objective function? What are the knobs you're turning?
# MAGIC 3. DSPy's `BootstrapFinetune` can fine-tune the LM on optimized traces. Could you apply a similar idea to **fine-tune the embedding model** on retrieval traces? What training signal would you use?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points</summary>
# MAGIC
# MAGIC - Retrieval optimization knobs: (a) query rewriting (expand acronyms, add domain terms), (b) num_results as a tunable parameter (more results = more context but more noise), (c) re-ranking with a cross-encoder after initial retrieval, (d) hybrid search alpha (balance between keyword and semantic), (e) index-time chunking strategy.
# MAGIC - Joint optimization objective: end-to-end answer quality (not just retrieval precision). Use DSPy's metric function but backpropagate signal to retrieval parameters. Practical approach: grid search over retrieval parameters, run MIPROv2 for each configuration, pick the combination with best validation score.
# MAGIC - Fine-tuning embeddings: use (query, relevant_passage, irrelevant_passage) triplets mined from production traces. Positive signal: passages that appeared in correct answers. Negative signal: passages that were retrieved but not used, or appeared in wrong answers. This is essentially contrastive learning on your domain data -- very powerful but requires sufficient trace volume.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Section 7: Open Research Questions
# MAGIC
# MAGIC *These questions are intentionally beyond standard practitioner knowledge. You will likely need to consult research papers, Perplexity, or textbooks. That's the point.*

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q19 — The Curse of Retrieval Augmentation
# MAGIC
# MAGIC Recent research (Shi et al., "Large Language Models Can Be Easily Distracted by Irrelevant Context", ICML 2023; Yoran et al., "Making Retrieval-Augmented Language Models Robust to Irrelevant Context", ICLR 2024) demonstrates that **adding retrieved context can make LLM answers worse** -- even when the retrieved passages contain the correct answer. The model gets "distracted" by irrelevant passages in the context window.
# MAGIC
# MAGIC 1. Our parallel RAG (`02b`) retrieves from 4 indexes and concatenates all results into the synthesizer's context. Under what formal conditions does **more retrieval hurt** generation quality? Is there a theoretical framework (information-theoretic or otherwise) that predicts when retrieval augmentation has negative expected value?
# MAGIC 2. The "lost in the middle" phenomenon (Liu et al., 2023) shows that LLMs underweight information in the middle of long contexts. How would you formalize the **optimal ordering** of retrieved passages to maximize extraction probability? Is this equivalent to a known combinatorial optimization problem?
# MAGIC 3. Propose an experiment you could run on the parallel RAG system to **measure the marginal value of each additional retrieved passage**. How would you determine the optimal `num_results` per index as a function of query complexity?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points (research directions, not definitive answers)</summary>
# MAGIC
# MAGIC - Shi et al. show that even 1 irrelevant passage in a 5-passage context can drop accuracy by 20%+ on GSM8K. The effect is stronger for reasoning tasks than factoid recall. No clean theoretical framework exists yet -- most analysis is empirical.
# MAGIC - "Lost in the middle" suggests a U-shaped attention curve (primacy + recency bias). Optimal ordering is related to the "secretary problem" (optimal stopping) and weighted bipartite matching (assign most relevant passages to highest-attention positions). But the attention curve varies by model, context length, and task -- so the "optimal" ordering is model-specific.
# MAGIC - Experiment: ablation study. For each query, retrieve k=1..20 passages, measure answer quality at each k. Plot the curve. Expect: quality rises then falls. The inflection point is query-dependent. Could model this as a contextual bandit: state = query embedding, action = num_results, reward = answer quality.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q20 — Embedding Collapse and Representation Degeneration
# MAGIC
# MAGIC Embedding models used for retrieval (GTE, BGE, E5, etc.) suffer from **representation degeneration** -- embeddings tend to occupy a narrow cone in the high-dimensional space, meaning cosine similarity between *any* two documents is high (often 0.5-0.8 even for unrelated texts). This is sometimes called "embedding collapse" or the "anisotropy problem."
# MAGIC
# MAGIC 1. dbxmetagen uses a similarity threshold of 0.7-0.8 for constructing `similar_embedding` edges. Given representation degeneration, how do you know this threshold is **meaningful**? How would you empirically determine whether your embedding space is degenerate, and what would you do about it?
# MAGIC 2. The vector search index mixes 5 doc_types. Representation degeneration predicts that **cross-type similarity will be artificially inflated**. Design an experiment to measure this effect and a post-hoc correction method.
# MAGIC 3. Recent work on **Matryoshka Representation Learning** (Kusupati et al., NeurIPS 2022) trains embeddings that are useful at multiple dimensionalities. How would this change your vector index design? Could you use different dimensionalities for different retrieval stages (coarse-to-fine)?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points (research directions)</summary>
# MAGIC
# MAGIC - Anisotropy test: compute the mean cosine similarity of N random document pairs. If it's >> 0 (e.g., 0.4+), your space is degenerate. Fix: (a) whitening / isotropy calibration (Su et al., "Whitening Sentence Representations for Better Semantics and Faster Retrieval"), (b) use a relative threshold (top-k by rank rather than absolute cosine), (c) normalize to zero-mean per dimension before computing similarity.
# MAGIC - Cross-type inflation experiment: sample 1000 same-type pairs and 1000 cross-type pairs, plot similarity distributions. If the distributions overlap heavily, absolute thresholds are meaningless across types. Correction: per-type z-score normalization, or learn a type-aware similarity function.
# MAGIC - Matryoshka embeddings: store full-dimensional embeddings, use low-dimensional prefix for fast ANN (coarse retrieval), full dimensions for re-ranking (fine retrieval). This is a natural fit for a two-stage retrieve-then-rerank pipeline. Databricks Vector Search doesn't natively support this yet, but you could implement it with two indexes at different dimensions or by truncating at query time.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Q21 — Kolmogorov Complexity and the Limits of Retrieval
# MAGIC
# MAGIC Consider retrieval from an information-theoretic perspective. A RAG system is essentially a **channel** that selects and transmits a subset of a corpus to a decoder (the LLM). The LLM's context window is a **bandwidth constraint**.
# MAGIC
# MAGIC 1. Given a corpus of N documents, a context window of W tokens, and documents of variable length, the retrieval problem is: **select a subset S that maximizes the mutual information I(Answer; S | Query)**. This is a variant of the **maximum coverage problem** (NP-hard). What practical approximations exist, and how do they relate to the retrieval strategies in our notebooks (top-k, MMR, diversity sampling)?
# MAGIC 2. The LLM itself has **compressed knowledge** of the training corpus in its parameters (~bits per parameter). When does the LLM's parametric knowledge make retrieval **redundant**? Can you formalize the condition under which `P(correct | query, retrieved_context) <= P(correct | query)` -- i.e., retrieval actively hurts?
# MAGIC 3. Our GraphRAG system retrieves via two channels: vector similarity (continuous) and graph traversal (discrete/structural). From an information-theoretic view, these channels have different **capacity** and **noise** characteristics. How would you model the information gain of graph edges vs embedding similarity, and when does one dominate the other?

# COMMAND ----------

# Your answer here

# COMMAND ----------

# MAGIC %md
# MAGIC <details><summary>Discussion Points (these are genuinely open research questions)</summary>
# MAGIC
# MAGIC - Maximum coverage with submodular objectives: top-k maximizes relevance but not coverage. MMR (Maximal Marginal Relevance) adds a diversity penalty -- this is a greedy approximation to submodular maximization with a (1-1/e) guarantee. But the objective (mutual information with the answer) is not directly observable. Practical proxy: maximize coverage of query facets (decompose query, ensure each facet is covered).
# MAGIC - Parametric vs retrieved knowledge: formalized in the "knowledge conflict" literature (Longpre et al., 2022). LLMs prefer parametric knowledge when confident, retrieved knowledge when uncertain. The crossover depends on the model's training data overlap with the corpus. For enterprise data (not in pretraining), retrieval almost always helps. For common knowledge, retrieval can introduce noise.
# MAGIC - Graph vs vector information: graph edges encode relational/structural information (X references Y, X contains Z). Vector similarity encodes semantic similarity. Graph dominates for queries about relationships, lineage, and structure. Vector dominates for queries about meaning, concepts, and similarity. An information-theoretic model: graph edges are binary (connected/not, low entropy per edge but combinatorial richness), embeddings are continuous (high entropy per dimension but noisy). The optimal mix depends on query type -- a classifier over query types is itself an information-routing problem.
# MAGIC </details>

# COMMAND ----------

# MAGIC %md
# MAGIC ---
# MAGIC ## Wrap-up
# MAGIC
# MAGIC **Key themes to revisit in discussion**:
# MAGIC
# MAGIC 1. **Retrieval is the bottleneck** -- generation quality is bounded by what you retrieve. Optimizing prompts on bad context is polishing garbage.
# MAGIC 2. **Context engineering is query engineering** -- the best retrieval systems transform queries before searching (rewriting, expansion, decomposition).
# MAGIC 3. **Graphs add structure to retrieval** -- vector search finds semantically similar documents; graphs find structurally related ones. The combination is more powerful than either alone.
# MAGIC 4. **Frameworks encode trade-offs** -- DSPy trades transparency for optimizability; LangGraph trades convenience for control. Know what you're giving up.
# MAGIC 5. **Production retrieval is a routing problem** -- the hardest part isn't any single retrieval strategy; it's knowing which one to use for each query.
