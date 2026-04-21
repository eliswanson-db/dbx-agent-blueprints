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
# MAGIC ## Table Metadata Index (Data Dictionary for agents)

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, IntegerType, StringType

metadata_docs = [
    (1, "table_overview", "TABLE: trials (5,000 rows). One row per clinical trial. Contains trial_id (primary key), phase (Phase I/II/III/IV), indication (AML, Breast Cancer, CRC, DLBCL, GBM, Melanoma, NSCLC), sponsor, status (Recruiting, Active Not Recruiting, Completed, Terminated, Withdrawn), primary_endpoint, start_year, enrollment_target, prior_therapy_required, has_biomarker_stratification."),
    (2, "table_overview", "TABLE: patients (50,000 rows). One row per patient enrollment. Contains patient_id (PK), trial_id (FK to trials), arm (Treatment A, Treatment B, Control), age, sex (M/F), ecog_score (0-5), prior_lines_of_therapy, enrollment_date, discontinuation_reason, overall_survival_days, progression_free_survival_days."),
    (3, "table_overview", "TABLE: adverse_events (300,000 rows). One row per adverse event. Contains patient_id, ae_id, ae_term, soc, grade (1-5; 1=mild, 5=fatal), relatedness (Related, Possibly Related, Not Related), onset_day, resolution_day, action_taken, trial_id (FK), led_to_discontinuation."),
    (4, "table_overview", "TABLE: lab_results (500,000 rows). One row per lab measurement. Contains lab_id, patient_id, visit_day, test_name, value, unit, reference_range_low, reference_range_high, flag (H/L/N)."),
    (5, "table_overview", "TABLE: protocol_amendments (2,000 rows). One row per amendment. Contains trial_id (FK), amendment_id, amendment_date, amendment_type, version_number, rationale_text."),
    (6, "table_overview", "TABLE: site_performance (15,000 rows). One row per site-trial. Contains site_id, trial_id (FK), country, screen_failure_rate, enrollment_rate, data_query_rate, protocol_deviation_count."),
    (10, "relationships", "RELATIONSHIPS: trial_id is the central join key. patients->trials on trial_id. adverse_events->trials on trial_id, ->patients on patient_id. lab_results->patients on patient_id (get trial via patients). protocol_amendments->trials on trial_id. site_performance->trials on trial_id."),
    (11, "relationships", "CARDINALITY: ~10 patients/trial, ~6 AEs/patient, ~10 labs/patient, ~0.4 amendments/trial, ~3 sites/trial."),
    (20, "value_domains", "INDICATIONS: AML (598), Breast Cancer (998), CRC (904), DLBCL (727), GBM (272), Melanoma (475), NSCLC (1,026). All oncology."),
    (21, "value_domains", "PHASES: Phase I (492), Phase II (1,498), Phase III (2,263), Phase IV (747). STATUS: Recruiting (1,026), Active Not Recruiting (1,218), Completed (2,009), Terminated (580), Withdrawn (167)."),
    (22, "value_domains", "ARMS: Treatment A (17,495), Treatment B (17,633), Control (14,872). AE GRADES: 1=mild (89,992), 2=moderate (90,328), 3=severe (74,557), 4=life-threatening (36,085), 5=fatal (9,038). Grade 3+ is clinically significant."),
    (23, "value_domains", "AE RELATEDNESS: Related (89,992), Possibly Related (120,019), Not Related (89,989). AMENDMENT TYPES: Dose Modification (406), Statistical Plan (404), Safety Update (402), Endpoint Change (382), Administrative (213), Eligibility Criteria (193)."),
    (30, "query_patterns", "COUNTING TRIALS: SELECT indication, COUNT(*) FROM trials GROUP BY indication. Filter Phase III NSCLC: WHERE phase='Phase III' AND indication='NSCLC'."),
    (31, "query_patterns", "SURVIVAL: SELECT arm, AVG(overall_survival_days), AVG(progression_free_survival_days) FROM patients WHERE trial_id='X' GROUP BY arm. Join trials for indication/phase filters."),
    (32, "query_patterns", "SAFETY: SELECT grade, COUNT(*) FROM adverse_events WHERE trial_id='X' GROUP BY grade. Grade 3+: WHERE grade >= 3. Related only: WHERE relatedness IN ('Related','Possibly Related')."),
    (33, "query_patterns", "SITES: SELECT site_id, country, enrollment_rate FROM site_performance WHERE trial_id='X' ORDER BY enrollment_rate DESC. Screen failure > 0.3 indicates issues."),
    (34, "query_patterns", "CROSS-TABLE: AE rates per arm: SELECT p.arm, COUNT(ae.ae_id) FROM patients p LEFT JOIN adverse_events ae ON p.patient_id=ae.patient_id AND p.trial_id=ae.trial_id WHERE p.trial_id='X' GROUP BY p.arm."),
    (40, "column_semantics", "ECOG SCORE: 0=Fully active, 1=Restricted strenuous, 2=Ambulatory self-care, 3=Limited self-care, 4=Completely disabled, 5=Dead. Most trials require 0-2."),
    (41, "column_semantics", "OVERALL SURVIVAL (days): Time enrollment to death/last follow-up. Gold standard oncology endpoint. PFS (days): Time to progression or death. Always <= OS."),
    (42, "column_semantics", "SCREEN FAILURE RATE: fraction screened who fail (0-1), >0.3 concerning. ENROLLMENT RATE: patients/month. DATA QUERY RATE: queries/patient (data quality). PROTOCOL DEVIATION COUNT: deviations at site."),
]

schema = StructType([
    StructField("doc_id", IntegerType()),
    StructField("doc_type", StringType()),
    StructField("doc_text", StringType()),
])
metadata_df = spark.createDataFrame(metadata_docs, schema=schema)
metadata_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(fq("table_metadata_docs"))
_enable_cdf_for_vs_source("table_metadata_docs")
print(f"Created {fq('table_metadata_docs')} with {metadata_df.count()} docs")

# COMMAND ----------

INDEX_TABLE_META = fq("vs_table_metadata")
ensure_delta_sync_index(
    vsc,
    vs_endpoint,
    INDEX_TABLE_META,
    source_table_name=fq("table_metadata_docs"),
    primary_key="doc_id",
    embedding_source_column="doc_text",
    embedding_model_endpoint_name="databricks-bge-large-en",
    pipeline_type="TRIGGERED",
    columns_to_sync=["doc_id", "doc_type", "doc_text"],
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

for idx_name in [INDEX_DENSE, INDEX_HYBRID, INDEX_FINE, INDEX_META, INDEX_TABLE_META]:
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
