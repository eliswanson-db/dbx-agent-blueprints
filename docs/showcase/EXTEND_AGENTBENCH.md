# Extend AgentBench with a new approach

1. **Implement** a packaged module under `agents/` with `def invoke(question: str) -> dict` returning at least `{"answer": "..."}`.
2. **Register** in `backend/models/approach.py`: add one `Approach(...)` entry with `deploy_module`, `pip_extra`, `endpoint_name`, `deployed=True`, and `notebook_path` to your teaching notebook.
3. **Scorers** — Add a row to `APPROACH_SCORER_MAP` in `backend/scorers/registry.py` (and keep `notebooks/evals/E01_scorer_definitions.py` teaching narrative in sync if you use it standalone).
4. **Deploy** — Run `notebooks/00_setup/06_deploy_endpoints.py` with your short_id, or rely on `deploy_approaches` in the bundle job.
5. **Tests** — Add a unit test if the approach exposes new API surface; run `pytest tests/ -v`.

Single source of truth for deploy metadata is **`Approach.deploy_module`** + **`deploy_specs()`** — do not duplicate endpoint names in the deploy notebook.
