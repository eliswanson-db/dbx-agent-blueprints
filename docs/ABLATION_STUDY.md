# Ablation Study: Component Attribution for LLM Retrieval Accuracy

## Objective

Isolate which components drive factual accuracy in LLM-powered data retrieval over structured clinical trial data. Prior benchmarks showed complex agents outperforming simple ones, but couldn't attribute *why* -- was it the routing, the metadata context, the SQL execution, or the architecture?

## Method

Created minimal approach variants that differ by exactly one component from their pair. Each variant is deployed as an independent serving endpoint and evaluated on the same 10-question stratified dataset (weighted toward SQL-bearing tiers L1/L2).

### Component Matrix

| ID | Components | Controls for |
|----|-----------|--------------|
| X01 | LLM + SQL execution | Baseline text-to-SQL |
| X02 | LLM + SQL execution + **metadata** | +metadata for SQL gen |
| X03 | LLM + protocol RAG | Baseline narrative retrieval |
| X04 | LLM + protocol RAG + **metadata** | +metadata for RAG |
| X05 | LLM + protocol RAG + metadata + **SQL fallback** | +SQL execution for RAG |
| R03 | Genie (NL-to-SQL black box) | Baseline Genie |
| X07 | Genie + **metadata rewriting** | +metadata for Genie |
| X08 | Router -> Genie/RAG (no metadata) | Baseline routing |
| A04 | Router -> Genie/RAG + **metadata** | +metadata for routing |

### Evaluation

- **Factual Accuracy**: Execute ground-truth SQL, compare model answer against actual data via LLM judge (strict binary)
- **Correctness**: MLflow built-in LLM judge (lenient structural assessment)
- **Relevance**: MLflow built-in
- **Token Count / Cost**: Measured via provider-reported usage or character estimation

## Results

| Approach | Factual Acc | Correctness | Tokens | Cost/query | Quality/1kT |
|----------|:-----------:|:-----------:|-------:|-----------:|------------:|
| R03 (Genie) | **85.7%** | 70% | 196 | $0.0006 | 5.051 |
| X02 (SQL+Meta) | **85.7%** | 60% | 1,724 | $0.0052 | 0.616 |
| X08 (Router) | 71.4% | 50% | 7,876 | $0.0236 | 0.303 |
| A04 (Router+Meta) | 57.1% | 60% | 10,182 | $0.0305 | 0.316 |
| X05 (RAG+Meta+SQL) | 57.1% | 50% | 8,459 | $0.0254 | 0.060 |
| X07 (Genie+Meta) | 42.9% | 40% | 828 | $0.0025 | 0.609 |
| X01 (SQL only) | 28.6% | 20% | 1,158 | $0.0035 | 0.303 |
| X03 (RAG only) | 28.6% | 10% | 7,144 | $0.0214 | 0.014 |
| X04 (RAG+Meta) | 0.0% | 10% | 7,739 | $0.0232 | 0.014 |

## Component Attribution

### Pairwise Deltas (Factual Accuracy)

```
X01 (28.6%) --[+metadata]--> X02 (85.7%)     Delta: +57.1pp
X03 (28.6%) --[+metadata]--> X04 (0.0%)      Delta: -28.6pp
X04 (0.0%)  --[+SQL exec]--> X05 (57.1%)     Delta: +57.1pp
R03 (85.7%) --[+meta rewrite]--> X07 (42.9%) Delta: -42.8pp
X08 (71.4%) --[+metadata]--> A04 (57.1%)     Delta: -14.3pp
```

### Conclusions

1. **Table metadata is transformative for SQL generation** (+57pp). When the LLM knows column names, value domains, join keys, and query patterns, it writes dramatically better SQL. This is the single largest component lift.

2. **SQL execution is the fundamental requirement** for structured data questions. Without it (X03, X04), factual accuracy is 0-28% regardless of how much context you provide. RAG cannot answer "how many Phase III NSCLC trials are recruiting?" from protocol narrative text.

3. **Metadata hurts when applied to systems that already have schema understanding.** Both Genie (R03->X07: -43pp) and the Router (X08->A04: -14pp) degraded when metadata was injected. Genie has its own internal schema model; rewriting the question introduced noise. The router's metadata-enriched RAG branch produced confident-sounding but wrong answers.

4. **Genie is the most efficient approach** -- 85.7% accuracy at 196 tokens ($0.0006/query). Its internal NL-to-SQL engine already has schema awareness, making external metadata redundant.

5. **The optimal architecture depends on your constraints:**
   - If you have Genie: use it directly (R03). Don't add middleware.
   - If you need custom SQL: add a metadata index (X02 pattern). The schema context is worth 3x the accuracy.
   - If you need both structured + unstructured: use routing (X08) to delegate, not a single agent trying to do both.

## Architecture Recommendations

### For structured data questions:
```
Question -> Metadata VS lookup -> LLM SQL generation -> SQL execution -> LLM synthesis
```
This is the X02 pattern. 85.7% factual accuracy, 1,724 tokens, $0.005/query.

### For mixed workloads:
```
Question -> Classifier -> [structured] -> Genie or SQL+Meta
                       -> [unstructured] -> Protocol RAG
                       -> [hybrid] -> both, then merge
```
This is the X08/Router pattern. Route cleanly; don't pollute each path with the other's context.

### Anti-patterns:
- Adding metadata to Genie (it already knows the schema)
- Expecting RAG to answer structured questions (it fundamentally cannot)
- Using metadata to "help" systems that have their own schema models

## Reproduction

```bash
# Deploy ablation endpoints
databricks bundle deploy -t dev -p DMVM
databricks bundle run agentbench_deploy_endpoints -t dev -p DMVM

# Run benchmark (set benchmark_approaches in variables.yml to X01-X08,R03,A04)
databricks bundle run agentbench_benchmark -t dev -p DMVM
```

### Metadata Index

The table metadata vector search index (`vs_table_metadata`) contains 20 documents covering:
- Table overviews (schema, row counts, primary use cases)
- Relationships (join keys, cardinality)
- Value domains (categorical distributions)
- Query patterns (common SQL templates)
- Column semantics (clinical definitions, units, ranges)

Source table: `eswanson_demo.clinical_trials.table_metadata_docs`
Index: `eswanson_demo.clinical_trials.vs_table_metadata`
Endpoint: `agentbench_vs_endpoint`
Embedding model: `databricks-bge-large-en`

## Dataset

6 tables in `eswanson_demo.clinical_trials`:
- `trials` (5,000 rows) -- trial registry
- `patients` (50,000 rows) -- patient enrollments
- `adverse_events` (300,000 rows) -- safety events
- `lab_results` (500,000 rows) -- lab measurements
- `protocol_amendments` (2,000 rows) -- protocol changes
- `site_performance` (15,000 rows) -- operational metrics

Evaluation questions from `eswanson_demo.evals.eval_questions` with ground-truth SQL for L1/L2 tiers.
