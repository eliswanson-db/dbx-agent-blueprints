# Learning path — eval tiers and what to try first

Questions in `eval_dataset_v1` are labeled **L1–L4**:

| Tier | Intent | Try first |
|------|--------|-----------|
| **L1** | Straight SQL / counts | **R-03 Genie**, **A-04 Router** (Genie path) |
| **L2** | Multi-table analytics | Genie + **R-02 RAG** for narrative add-ons |
| **L3** | Protocol / unstructured text | **R-02 Simple RAG**, **A-02 LangGraph** |
| **L4** | Hybrid (SQL + protocol reasoning) | **A-02 LangGraph**, **A-01 ReAct**, fusion patterns (R-04+) |

**New to retrieval:** R-01 → R-02 → R-03.  
**New to agents:** A-04 → A-01 → A-02.  
**Expert compare:** Run E-02 on **R02 vs A02** with the same `dataset_hash` and compare MLflow runs side by side.
