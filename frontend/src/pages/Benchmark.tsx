import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchApproaches,
  getBenchmarkResults,
  getBenchmarkStatus,
  getEvalScores,
  runBenchmark,
  type BenchmarkJobStatus,
} from "@/api/client";
import { STATIC_APPROACHES } from "@/data/staticApproaches";
import { RadarChart } from "@/components/RadarChart";
import { ScoreHeatmap, type HeatmapCell } from "@/components/ScoreHeatmap";
import { cn } from "@/lib/utils";

function pivotForRadar(
  rows: { approach: string; scorer: string; score: number }[],
): { data: { name: string; [k: string]: string | number }[]; approaches: string[] } {
  const approaches = [...new Set(rows.map((r) => r.approach))];
  const scorers = [...new Set(rows.map((r) => r.scorer))];
  const data: { name: string; [k: string]: string | number }[] = scorers.map((scorer) => {
    const row: { name: string; [k: string]: string | number } = { name: scorer };
    for (const a of approaches) {
      const match = rows.find((r) => r.approach === a && r.scorer === scorer);
      row[a] = match ? Math.round(match.score * 100) : 0;
    }
    return row;
  });
  return { data, approaches };
}

function toHeatmap(
  rows: { approach: string; tier: string; scorer: string; score: number }[],
  scorer: string,
): HeatmapCell[] {
  return rows
    .filter((r) => r.scorer === scorer)
    .map((r) => ({ approach: r.approach, tier: r.tier, score: r.score }));
}

function toLatencyScatter(
  rows: { approach: string; scorer: string; score: number }[],
): { approach: string; correctness: number; latency: number }[] {
  const map = new Map<string, { correctness: number; latency: number }>();
  for (const r of rows) {
    if (!map.has(r.approach)) map.set(r.approach, { correctness: 0, latency: 0 });
    const entry = map.get(r.approach)!;
    if (r.scorer.toLowerCase().includes("correctness")) entry.correctness = r.score * 100;
    if (r.scorer.toLowerCase().includes("latency")) entry.latency = r.score;
  }
  return Array.from(map.entries()).map(([approach, v]) => ({ approach, ...v }));
}

function toCostBars(
  rows: { approach: string; scorer: string; score: number }[],
): { approach: string; tokens: number }[] {
  const map = new Map<string, number>();
  for (const r of rows) {
    if (r.scorer.toLowerCase().includes("token") || r.scorer.toLowerCase().includes("cost")) {
      map.set(r.approach, (map.get(r.approach) || 0) + r.score);
    }
  }
  if (map.size === 0) {
    const approaches = [...new Set(rows.map((r) => r.approach))];
    for (const a of approaches) map.set(a, 0);
  }
  return Array.from(map.entries()).map(([approach, tokens]) => ({ approach, tokens: Math.round(tokens) }));
}

function RunBenchmarkPanel() {
  const queryClient = useQueryClient();
  const { data: apiApproaches } = useQuery({ queryKey: ["approaches"], queryFn: fetchApproaches });
  const approaches = apiApproaches && apiApproaches.length > 0 ? apiApproaches : STATIC_APPROACHES;

  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [job, setJob] = useState<BenchmarkJobStatus | null>(null);
  const [running, setRunning] = useState(false);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const toggle = (id: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });

  const selectAll = () =>
    setSelected(selected.size === approaches.length ? new Set() : new Set(approaches.map((a) => a.id)));

  const stopPolling = useCallback(() => {
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  async function start() {
    if (selected.size === 0) return;
    setRunning(true);
    setJob(null);
    const status = await runBenchmark([...selected], "v1");
    setJob(status);
    pollRef.current = setInterval(async () => {
      const s = await getBenchmarkStatus(status.job_id);
      setJob(s);
      if (s.status === "completed" || s.status === "failed") {
        stopPolling();
        setRunning(false);
        queryClient.invalidateQueries({ queryKey: ["benchmark-results"] });
      }
    }, 3000);
  }

  const progress = job?.progress ?? 0;

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 space-y-4">
      <h3 className="text-sm font-semibold uppercase tracking-wide text-slate-500">Run Benchmark</h3>
      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={selectAll} className="rounded-full border border-slate-700 px-3 py-1 text-xs text-slate-300 hover:bg-slate-800">
          {selected.size === approaches.length ? "Deselect All" : "Select All"}
        </button>
        {approaches.map((a) => (
          <button
            key={a.id}
            type="button"
            onClick={() => toggle(a.id)}
            className={cn(
              "rounded-full px-3 py-1 text-xs font-medium transition-colors",
              selected.has(a.id)
                ? "bg-indigo-600 text-white"
                : "bg-slate-800 text-slate-400 hover:bg-slate-700",
            )}
          >
            {a.short_id}
          </button>
        ))}
      </div>
      <div className="flex items-center gap-4">
        <button
          type="button"
          onClick={() => void start()}
          disabled={running || selected.size === 0}
          className={cn(
            "rounded-lg px-4 py-2 text-sm font-semibold transition-colors",
            running || selected.size === 0
              ? "cursor-not-allowed bg-slate-700 text-slate-400"
              : "bg-indigo-600 text-white hover:bg-indigo-500",
          )}
        >
          {running ? "Running..." : `Run ${selected.size} Approach${selected.size !== 1 ? "es" : ""}`}
        </button>
        {job && (
          <div className="flex items-center gap-3 text-sm text-slate-400">
            <div className="h-2 w-40 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-indigo-500 transition-all"
                style={{ width: `${Math.round(progress * 100)}%` }}
              />
            </div>
            <span>{Math.round(progress * 100)}%</span>
            <span className="capitalize text-xs">{job.status}</span>
          </div>
        )}
      </div>
    </section>
  );
}

export function Benchmark() {
  const [heatmapScorer, setHeatmapScorer] = useState("Correctness");

  const { data: benchmarkRows = [], isLoading: loadingBench } = useQuery({
    queryKey: ["benchmark-results"],
    queryFn: () => getBenchmarkResults(),
  });

  const { data: evalScores = [], isLoading: loadingScores } = useQuery({
    queryKey: ["eval-scores"],
    queryFn: () => getEvalScores(),
  });

  const allRows = benchmarkRows.length > 0 ? benchmarkRows : evalScores.map((s) => ({ ...s, run_id: "" }));
  const { data: radarData, approaches: radarApproaches } = pivotForRadar(allRows);
  const scorerNames = [...new Set(allRows.map((r) => r.scorer))];
  const heatmapData = toHeatmap(allRows, heatmapScorer);
  const scatterData = toLatencyScatter(allRows);
  const costData = toCostBars(allRows);

  const loading = loadingBench || loadingScores;

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white">Benchmark Dashboard</h2>
        <p className="mt-1 text-slate-400">
          Compare approaches across quality, latency, and cost.
        </p>
      </div>

      <RunBenchmarkPanel />

      {loading ? (
        <p className="text-slate-500">Loading benchmark data...</p>
      ) : allRows.length === 0 ? (
        <p className="rounded-xl border border-dashed border-slate-700 p-8 text-center text-slate-500">
          No benchmark results yet. Run a benchmark from the API or notebooks first.
        </p>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
            <h3 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
              Radar -- Multi-Metric Comparison
            </h3>
            <RadarChart data={radarData} metrics={radarApproaches} />
          </section>

          <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
                Score Heatmap
              </h3>
              <select
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
                value={heatmapScorer}
                onChange={(e) => setHeatmapScorer(e.target.value)}
              >
                {scorerNames.map((s) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
            </div>
            <ScoreHeatmap data={heatmapData} />
          </section>

          <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
            <h3 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
              Latency vs Correctness
            </h3>
            <div className="h-[280px]">
              {scatterData.length === 0 ? (
                <p className="flex h-full items-center justify-center text-sm text-slate-500">
                  No latency data available.
                </p>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis
                      dataKey="latency"
                      name="Latency (ms)"
                      type="number"
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      label={{ value: "Latency (ms)", position: "bottom", fill: "#64748b", fontSize: 11 }}
                    />
                    <YAxis
                      dataKey="correctness"
                      name="Correctness"
                      type="number"
                      domain={[0, 100]}
                      tick={{ fill: "#94a3b8", fontSize: 11 }}
                      label={{ value: "Correctness", angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }}
                    />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      contentStyle={{ backgroundColor: "#1e293b", border: "1px solid #334155", borderRadius: 8, color: "#e2e8f0" }}
                      formatter={(value: number, name: string) => [value.toFixed(1), name]}
                      labelFormatter={(_, payload) => payload?.[0]?.payload?.approach || ""}
                    />
                    <Scatter data={scatterData} fill="#6366f1" />
                  </ScatterChart>
                </ResponsiveContainer>
              )}
            </div>
          </section>

          <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
            <h3 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
              Token Cost by Approach
            </h3>
            <div className="h-[280px]">
              {costData.every((d) => d.tokens === 0) ? (
                <p className="flex h-full items-center justify-center text-sm text-slate-500">
                  No token cost data. Run benchmarks with token tracking enabled.
                </p>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={costData} margin={{ top: 10, right: 20, bottom: 40, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                    <XAxis
                      dataKey="approach"
                      tick={{ fill: "#94a3b8", fontSize: 10 }}
                      angle={-35}
                      interval={0}
                      height={60}
                    />
                    <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#1e293b", border: "1px solid #334155", borderRadius: 8, color: "#e2e8f0" }}
                    />
                    <Bar dataKey="tokens" fill="#22c55e" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
