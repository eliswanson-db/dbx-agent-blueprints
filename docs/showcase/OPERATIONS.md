# AgentBench operations (showcase deployments)

See also: [`roadmaps/PLAN_NEXT_AGENTBENCH.md`](../../roadmaps/PLAN_NEXT_AGENTBENCH.md) for the working checklist.

## Per-workspace settings

| Variable | Where | Purpose |
|----------|--------|---------|
| **`sql_warehouse_id`** | `resources/variables.yml` or target `variables` in `databricks.yml` | SQL + Genie; must exist in **this** workspace |
| **`DATABRICKS_HOST`** | App environment (e.g. bundle) | UI builds MLflow links (`GET /api/config/mlflow`) |
| **`AGENTBENCH_JUDGE_ENDPOINT`** | App / job env | Optional override for E-02 / `/benchmark/run` judge model |

**Verify warehouse ID** (must match target profile):

```bash
databricks warehouses list -p YOUR_PROFILE
```

If queries fail with invalid warehouse, update the bundle variable or pass `--var sql_warehouse_id=<id>` on deploy.

## App limit (100 apps per workspace)

If deploy fails with *maximum limit of 100 apps*:

1. Delete unused apps in **Workspace → Apps**, or  
2. Deploy with the jobs-only bundle (no App resource):

From the `parallel_workers/` root (same directory as `databricks.yml`):

```bash
databricks bundle deploy -t dev -p YOUR_PROFILE -f databricks.jobs.yml
```

This alternate bundle omits the App resource; see [`databricks.jobs.yml`](../../databricks.jobs.yml).

## App permissions

The bundle may omit explicit `permissions` on the App resource so deployment succeeds in tenants where Terraform permission grants fail. The app creator retains **CAN_MANAGE**; grant others via the Apps UI if needed.

## Judge model for evals

Batch evals (E-02, API `/benchmark/run`) use scorers from `backend/scorers/registry.py`. Override the judge endpoint with:

`AGENTBENCH_JUDGE_ENDPOINT` (e.g. `databricks-meta-llama-3-3-70b-instruct`).
