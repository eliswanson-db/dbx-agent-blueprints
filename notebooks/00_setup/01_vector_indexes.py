# Databricks notebook source
# MAGIC %md
# MAGIC # Vector Search Endpoint + Indexes (auto setup)
# MAGIC
# MAGIC Creates a **Vector Search endpoint** (if missing), waits until it is **online**, then builds **4 Delta Sync indexes**
# MAGIC over `protocol_amendments` with **retries**, **exponential backoff**, and **post-create polling** so job runs do not fail
# MAGIC on eventual consistency or cold-start provisioning.
# MAGIC
# MAGIC | Index | Purpose | Teaching Point |
# MAGIC |-------|---------|----------------|
# MAGIC | `vs_protocols_dense` | Standard Delta Sync, similarity_search | Baseline semantic retrieval |
# MAGIC | `vs_protocols_hybrid` | Same corpus, query_type='hybrid' (RRF fusion) | Hybrid vs. dense recall tradeoff |
# MAGIC | `vs_protocols_fine_chunk` | 200-token chunks | Chunk size effect on precision vs. recall |
# MAGIC | `vs_amendments_metadata` | Amendment text + trial metadata columns | Metadata-filtered retrieval |

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-vectorsearch databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import random
import time

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("vs_endpoint", "agentbench_vs_endpoint", "Vector Search Endpoint")
dbutils.widgets.text("endpoint_wait_timeout_s", "1800", "Max seconds to wait for endpoint ONLINE")
dbutils.widgets.text("index_wait_timeout_s", "3600", "Max seconds to wait per index READY sync")
dbutils.widgets.text("create_max_attempts", "8", "Max attempts per create_* API call (transient errors)")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
vs_endpoint = dbutils.widgets.get("vs_endpoint").strip()
endpoint_wait_timeout_s = int(dbutils.widgets.get("endpoint_wait_timeout_s").strip() or "1800")
index_wait_timeout_s = int(dbutils.widgets.get("index_wait_timeout_s").strip() or "3600")
create_max_attempts = int(dbutils.widgets.get("create_max_attempts").strip() or "8")

fq = lambda t: f"{catalog}.{schema}.{t}"


def _enable_cdf_for_vs_source(table_short: str) -> None:
    """Delta Sync indexes require change data feed on the source Delta table."""
    t = fq(table_short)
    spark.sql(
        f"ALTER TABLE `{catalog}`.`{schema}`.`{table_short}` "
        "SET TBLPROPERTIES (delta.enableChangeDataFeed = true)"
    )
    print(f"Enabled change data feed on {t}")


# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Retry helpers (exponential backoff + jitter)

# COMMAND ----------


def _sleep_backoff(attempt: int, base: float = 2.0, cap: float = 90.0) -> None:
    delay = min(cap, base * (2 ** min(attempt, 12)) + random.uniform(0, 2))
    time.sleep(delay)


def _is_transient_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    patterns = (
        "429",
        "503",
        "timeout",
        "timed out",
        "throttl",
        "rate limit",
        "temporar",
        "try again",
        "unavailable",
        "connection reset",
        "provision",
        "not ready",
        "still being",
    )
    return any(p in msg for p in patterns)


def _endpoint_status_blob(ep) -> str:
    if ep is None:
        return ""
    for attr in ("endpoint_status", "status", "state"):
        if hasattr(ep, attr):
            return str(getattr(ep, attr) or "")
    if isinstance(ep, dict):
        return str(ep.get("endpoint_status") or ep.get("status") or ep.get("state") or "")
    try:
        if hasattr(ep, "describe"):
            d = ep.describe()
            if isinstance(d, dict):
                return str(d.get("endpoint_status") or d.get("status") or d.get("state") or "")
    except Exception:
        pass
    return str(ep)


def _endpoint_ready(status: str) -> bool:
    u = status.upper()
    return "ONLINE" in u or "READY" in u or "ACTIVE" in u


def _index_ready_from_describe(info) -> bool:
    try:
        desc = info.describe() if hasattr(info, "describe") else {}
        if not isinstance(desc, dict):
            return False
        st = desc.get("status")
        if isinstance(st, dict):
            if st.get("ready") is True:
                return True
            detail = str(st.get("detailed_state") or st.get("status") or "").upper()
            return "ONLINE" in detail or "READY" in detail
        if isinstance(st, str) and _endpoint_ready(st):
            return True
    except Exception:
        return False
    return False


def ensure_endpoint_online(vsc: VectorSearchClient, name: str, timeout_s: int) -> None:
    exists = False
    try:
        vsc.get_endpoint(name)
        exists = True
    except Exception:
        exists = False

    if not exists:
        print(f"Creating Vector Search endpoint {name!r} (STANDARD)...")
        for attempt in range(create_max_attempts):
            try:
                vsc.create_endpoint(name=name, endpoint_type="STANDARD")
                break
            except Exception as e:
                low = str(e).lower()
                if "already exists" in low or "resource_already_exists" in low:
                    print("  Endpoint create raced or already exists; continuing.")
                    break
                if _is_transient_error(e) and attempt < create_max_attempts - 1:
                    print(f"  create_endpoint transient: {e!r}; retrying...")
                    _sleep_backoff(attempt)
                    continue
                raise

    deadline = time.time() + timeout_s
    poll = 0
    while time.time() < deadline:
        try:
            ep = vsc.get_endpoint(name)
            st = _endpoint_status_blob(ep)
            print(f"  endpoint status: {st!r}")
            if _endpoint_ready(st):
                print(f"Endpoint {name!r} is ready.")
                return
        except Exception as e:
            print(f"  get_endpoint (will retry): {e!r}")
        _sleep_backoff(poll)
        poll += 1

    raise TimeoutError(
        f"Vector Search endpoint {name!r} not ONLINE within {timeout_s}s. "
        "Check workspace limits and endpoint quota, then re-run."
    )


def create_delta_sync_with_retries(
    vsc: VectorSearchClient,
    *,
    endpoint_name: str,
    index_name: str,
    source_table_name: str,
    primary_key: str,
    embedding_source_column: str,
    embedding_model_endpoint_name: str,
    pipeline_type: str,
    columns_to_sync: list | None = None,
) -> None:
    attempt = 0
    while attempt < create_max_attempts:
        try:
            if columns_to_sync is not None:
                vsc.create_delta_sync_index(
                    endpoint_name=endpoint_name,
                    index_name=index_name,
                    source_table_name=source_table_name,
                    primary_key=primary_key,
                    embedding_source_column=embedding_source_column,
                    embedding_model_endpoint_name=embedding_model_endpoint_name,
                    pipeline_type=pipeline_type,
                    columns_to_sync=columns_to_sync,
                )
            else:
                vsc.create_delta_sync_index(
                    endpoint_name=endpoint_name,
                    index_name=index_name,
                    source_table_name=source_table_name,
                    primary_key=primary_key,
                    embedding_source_column=embedding_source_column,
                    embedding_model_endpoint_name=embedding_model_endpoint_name,
                    pipeline_type=pipeline_type,
                )
            print(f"  create_delta_sync_index accepted for {index_name}")
            return
        except Exception as e:
            low = str(e).lower()
            if "already exists" in low or "resource_already_exists" in low:
                print(f"  Index already exists: {index_name}")
                return
            if _is_transient_error(e) and attempt < create_max_attempts - 1:
                print(f"  transient create error: {e!r}; backoff and retry ({attempt + 1}/{create_max_attempts})")
                _sleep_backoff(attempt)
                attempt += 1
                continue
            raise


def wait_for_index_ready(vsc: VectorSearchClient, endpoint_name: str, index_fq: str, timeout_s: int) -> None:
    deadline = time.time() + timeout_s
    poll = 0
    while time.time() < deadline:
        try:
            info = vsc.get_index(endpoint_name, index_fq)
            if _index_ready_from_describe(info):
                print(f"  Index sync ready: {index_fq}")
                return
            try:
                desc = info.describe() if hasattr(info, "describe") else {}
                print(f"  index status (poll {poll}): {str(desc)[:500]}")
            except Exception:
                pass
        except Exception as e:
            print(f"  get_index (will retry): {e!r}")
        _sleep_backoff(poll)
        poll += 1

    print(
        f"WARNING: Index {index_fq} not reporting READY within {timeout_s}s; "
        "pipeline may still be syncing — check Vector Search UI. Continuing."
    )


def ensure_delta_sync_index(
    vsc: VectorSearchClient,
    endpoint_name: str,
    index_fq: str,
    **create_kwargs,
) -> None:
    try:
        vsc.get_index(endpoint_name, index_fq)
        print(f"Index {index_fq!r} already exists — verifying sync state.")
    except Exception:
        print(f"Creating index {index_fq!r}...")
        create_delta_sync_with_retries(vsc, endpoint_name=endpoint_name, index_name=index_fq, **create_kwargs)

    wait_for_index_ready(vsc, endpoint_name, index_fq, index_wait_timeout_s)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Create / wait for Vector Search endpoint

# COMMAND ----------

ensure_endpoint_online(vsc, vs_endpoint, endpoint_wait_timeout_s)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare Source Tables

# COMMAND ----------

from pyspark.sql import functions as F

amendments = spark.table(fq("protocol_amendments"))
trials = spark.table(fq("trials"))

amendments_enriched = (
    amendments.join(
        trials.select("trial_id", "phase", "indication", "sponsor", "prior_therapy_required"),
        on="trial_id",
        how="left",
    )
    .withColumn(
        "doc_text",
        F.concat_ws(
            "\n",
            F.concat(
                F.lit("Trial: "),
                F.col("trial_id"),
                F.lit(" | Phase: "),
                F.col("phase"),
                F.lit(" | Indication: "),
                F.col("indication"),
            ),
            F.concat(
                F.lit("Amendment Type: "),
                F.col("amendment_type"),
                F.lit(" | Version: "),
                F.col("version_number").cast("string"),
            ),
            F.col("rationale_text"),
        ),
    )
)

amendments_enriched.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq("amendments_enriched"))
_enable_cdf_for_vs_source("amendments_enriched")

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
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


fine_chunks = (
    amendments_enriched.withColumn("chunks", split_into_chunks(F.col("doc_text")))
    .select("amendment_id", "trial_id", "amendment_type", F.posexplode("chunks").alias("chunk_idx", "chunk_text"))
    .withColumn(
        "chunk_id",
        F.concat_ws("-", F.col("amendment_id").cast("string"), F.col("chunk_idx").cast("string")),
    )
)

fine_chunks.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq("amendments_fine_chunks"))
_enable_cdf_for_vs_source("amendments_fine_chunks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Indexes (create + wait for sync)

# COMMAND ----------

INDEX_DENSE = fq("vs_protocols_dense")
ensure_delta_sync_index(
    vsc,
    vs_endpoint,
    INDEX_DENSE,
    source_table_name=fq("amendments_enriched"),
    primary_key="amendment_id",
    embedding_source_column="doc_text",
    embedding_model_endpoint_name="databricks-bge-large-en",
    pipeline_type="TRIGGERED",
)

# COMMAND ----------

INDEX_HYBRID = fq("vs_protocols_hybrid")
ensure_delta_sync_index(
    vsc,
    vs_endpoint,
    INDEX_HYBRID,
    source_table_name=fq("amendments_enriched"),
    primary_key="amendment_id",
    embedding_source_column="doc_text",
    embedding_model_endpoint_name="databricks-bge-large-en",
    pipeline_type="TRIGGERED",
)

# COMMAND ----------

INDEX_FINE = fq("vs_protocols_fine_chunk")
ensure_delta_sync_index(
    vsc,
    vs_endpoint,
    INDEX_FINE,
    source_table_name=fq("amendments_fine_chunks"),
    primary_key="chunk_id",
    embedding_source_column="chunk_text",
    embedding_model_endpoint_name="databricks-bge-large-en",
    pipeline_type="TRIGGERED",
)

# COMMAND ----------

INDEX_META = fq("vs_amendments_metadata")
ensure_delta_sync_index(
    vsc,
    vs_endpoint,
    INDEX_META,
    source_table_name=fq("amendments_enriched"),
    primary_key="amendment_id",
    embedding_source_column="doc_text",
    embedding_model_endpoint_name="databricks-bge-large-en",
    pipeline_type="TRIGGERED",
    columns_to_sync=[
        "amendment_id",
        "trial_id",
        "amendment_type",
        "phase",
        "indication",
        "doc_text",
    ],
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

for idx_name in [INDEX_DENSE, INDEX_HYBRID, INDEX_FINE, INDEX_META]:
    try:
        info = vsc.get_index(vs_endpoint, idx_name)
        desc = info.describe() if hasattr(info, "describe") else {}
        print(f"{idx_name}: describe={str(desc)[:400]}...")
    except Exception as e:
        print(f"{idx_name}: NOT FOUND — {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Endpoint creation is **asynchronous**; indexes **backfill** asynchronously. This notebook **waits** until
# MAGIC the endpoint is **ONLINE** and each index reports **ready** (with timeouts) so downstream jobs are less likely to race.
# MAGIC
# MAGIC - **Dense vs. Hybrid**: Hybrid adds BM25-style keyword matching via RRF.
# MAGIC - **Standard vs. Fine-chunk**: Smaller chunks improve precision when the answer is a single sentence.
# MAGIC - **Metadata-filtered**: Use `filters` at query time to narrow by indication or trial.
