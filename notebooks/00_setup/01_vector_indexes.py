# Databricks notebook source
# MAGIC %md
# MAGIC # Vector Search Index Setup
# MAGIC
# MAGIC Creates 4 vector search indexes over the protocol_amendments table, each designed
# MAGIC to surface specific retrieval tradeoffs:
# MAGIC
# MAGIC | Index | Purpose | Teaching Point |
# MAGIC |-------|---------|----------------|
# MAGIC | `vs_protocols_dense` | Standard Delta Sync, similarity_search | Baseline semantic retrieval |
# MAGIC | `vs_protocols_hybrid` | Same corpus, query_type='hybrid' (RRF fusion) | Hybrid vs. dense recall tradeoff |
# MAGIC | `vs_protocols_fine_chunk` | 200-token chunks, more granular | Chunk size effect on precision vs. recall |
# MAGIC | `vs_amendments_metadata` | Amendment text + trial metadata columns | Metadata-filtered retrieval |

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-vectorsearch databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("vs_endpoint", "agentbench_vs_endpoint", "Vector Search Endpoint")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
vs_endpoint = dbutils.widgets.get("vs_endpoint")

fq = lambda t: f"{catalog}.{schema}.{t}"

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search Endpoint
# MAGIC
# MAGIC A single endpoint hosts all 4 indexes.

# COMMAND ----------

try:
    vsc.get_endpoint(vs_endpoint)
    print(f"Endpoint '{vs_endpoint}' already exists.")
except Exception:
    vsc.create_endpoint(name=vs_endpoint, endpoint_type="STANDARD")
    print(f"Creating endpoint '{vs_endpoint}' — this may take a few minutes.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare Source Tables
# MAGIC
# MAGIC Vector Search Delta Sync indexes require a source Delta table with a primary key
# MAGIC and a text column. We create two views: one with full rationale_text (standard
# MAGIC chunking) and one pre-chunked at ~200 tokens for the fine-chunk index.

# COMMAND ----------

from pyspark.sql import functions as F

amendments = spark.table(fq("protocol_amendments"))
trials = spark.table(fq("trials"))

amendments_enriched = (
    amendments
    .join(trials.select("trial_id", "phase", "indication", "sponsor", "prior_therapy_required"),
          on="trial_id", how="left")
    .withColumn("doc_text", F.concat_ws(
        "\n",
        F.concat(F.lit("Trial: "), F.col("trial_id"),
                 F.lit(" | Phase: "), F.col("phase"),
                 F.lit(" | Indication: "), F.col("indication")),
        F.concat(F.lit("Amendment Type: "), F.col("amendment_type"),
                 F.lit(" | Version: "), F.col("version_number").cast("string")),
        F.col("rationale_text"),
    ))
)

amendments_enriched.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq("amendments_enriched"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Fine-chunk preparation (~200-token splits)

# COMMAND ----------

from pyspark.sql.types import ArrayType, StringType

@F.udf(ArrayType(StringType()))
def split_into_chunks(text, max_words=150):
    if not text:
        return []
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

fine_chunks = (
    amendments_enriched
    .withColumn("chunks", split_into_chunks(F.col("doc_text")))
    .select("amendment_id", "trial_id", "amendment_type", F.posexplode("chunks").alias("chunk_idx", "chunk_text"))
    .withColumn("chunk_id", F.concat_ws("-", F.col("amendment_id").cast("string"), F.col("chunk_idx").cast("string")))
)

fine_chunks.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq("amendments_fine_chunks"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Index 1: vs_protocols_dense
# MAGIC
# MAGIC Standard Delta Sync with managed embeddings (databricks-bge-large-en).
# MAGIC Default similarity_search query type.

# COMMAND ----------

INDEX_DENSE = fq("vs_protocols_dense")

try:
    vsc.get_index(vs_endpoint, INDEX_DENSE)
    print(f"Index '{INDEX_DENSE}' already exists.")
except Exception:
    vsc.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        index_name=INDEX_DENSE,
        source_table_name=fq("amendments_enriched"),
        primary_key="amendment_id",
        embedding_source_column="doc_text",
        embedding_model_endpoint_name="databricks-bge-large-en",
        pipeline_type="TRIGGERED",
    )
    print(f"Creating index '{INDEX_DENSE}' — sync will start automatically.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Index 2: vs_protocols_hybrid
# MAGIC
# MAGIC Same corpus but uses hybrid search (dense + keyword via RRF fusion).
# MAGIC Queries should set `query_type='hybrid'`.

# COMMAND ----------

INDEX_HYBRID = fq("vs_protocols_hybrid")

try:
    vsc.get_index(vs_endpoint, INDEX_HYBRID)
    print(f"Index '{INDEX_HYBRID}' already exists.")
except Exception:
    vsc.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        index_name=INDEX_HYBRID,
        source_table_name=fq("amendments_enriched"),
        primary_key="amendment_id",
        embedding_source_column="doc_text",
        embedding_model_endpoint_name="databricks-bge-large-en",
        pipeline_type="TRIGGERED",
    )
    print(f"Creating index '{INDEX_HYBRID}' — use query_type='hybrid' at query time.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Index 3: vs_protocols_fine_chunk
# MAGIC
# MAGIC Fine-grained ~200-token chunks. More chunks returned at top-k but each
# MAGIC carries less context. Tests the precision vs. recall tradeoff of chunk size.

# COMMAND ----------

INDEX_FINE = fq("vs_protocols_fine_chunk")

try:
    vsc.get_index(vs_endpoint, INDEX_FINE)
    print(f"Index '{INDEX_FINE}' already exists.")
except Exception:
    vsc.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        index_name=INDEX_FINE,
        source_table_name=fq("amendments_fine_chunks"),
        primary_key="chunk_id",
        embedding_source_column="chunk_text",
        embedding_model_endpoint_name="databricks-bge-large-en",
        pipeline_type="TRIGGERED",
    )
    print(f"Creating index '{INDEX_FINE}'.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Index 4: vs_amendments_metadata
# MAGIC
# MAGIC Amendment text enriched with metadata columns (trial_id, amendment_type)
# MAGIC that can be used as filters at query time via the `filters` parameter.

# COMMAND ----------

INDEX_META = fq("vs_amendments_metadata")

try:
    vsc.get_index(vs_endpoint, INDEX_META)
    print(f"Index '{INDEX_META}' already exists.")
except Exception:
    vsc.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        index_name=INDEX_META,
        source_table_name=fq("amendments_enriched"),
        primary_key="amendment_id",
        embedding_source_column="doc_text",
        embedding_model_endpoint_name="databricks-bge-large-en",
        pipeline_type="TRIGGERED",
        columns_to_sync=["amendment_id", "trial_id", "amendment_type", "phase", "indication", "doc_text"],
    )
    print(f"Creating index '{INDEX_META}' with synced metadata columns.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification
# MAGIC
# MAGIC Check that all 4 indexes are registered. Note: initial sync may still be running.

# COMMAND ----------

for idx_name in [INDEX_DENSE, INDEX_HYBRID, INDEX_FINE, INDEX_META]:
    try:
        info = vsc.get_index(vs_endpoint, idx_name)
        print(f"{idx_name}: status={info.describe().get('status', {}).get('ready', 'UNKNOWN')}")
    except Exception as e:
        print(f"{idx_name}: NOT FOUND — {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC All four indexes use the same embedding model but differ in corpus preparation
# MAGIC and query-time behavior. In the retrieval notebooks (R-02 through R-09), you
# MAGIC will query all four and compare recall@5 on the same question set.
# MAGIC
# MAGIC - **Dense vs. Hybrid**: Hybrid adds BM25-style keyword matching via RRF. On
# MAGIC   questions with specific clinical terms (drug names, MedDRA codes), hybrid
# MAGIC   often recovers documents that dense misses.
# MAGIC - **Standard vs. Fine-chunk**: Smaller chunks improve precision when the answer
# MAGIC   is a single sentence, but lose surrounding context needed for synthesis.
# MAGIC - **Metadata-filtered**: Adding `filters={"indication": "NSCLC"}` to a query
# MAGIC   narrows results to relevant trials — crucial for operational queries.
