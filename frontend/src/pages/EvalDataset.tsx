import { useQuery } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { getEvalDataset } from "@/api/client";
import type { EvalQuestion } from "@/api/client";
import { cn } from "@/lib/utils";

const TIERS = ["all", "L1", "L2", "L3", "L4"] as const;

function downloadCsv(data: EvalQuestion[], filename: string) {
  if (data.length === 0) return;
  const cols = ["question_id", "tier", "question", "expected_facts", "ground_truth_sql", "source_tables", "difficulty_notes", "question_style"] as const;
  const header = cols.join(",");
  const rows = data.map((r) =>
    cols.map((c) => {
      const v = r[c as keyof EvalQuestion];
      const s = Array.isArray(v) ? v.join("; ") : String(v ?? "");
      return `"${s.replace(/"/g, '""')}"`;
    }).join(",")
  );
  const blob = new Blob([header + "\n" + rows.join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function EvalDataset() {
  const [tier, setTier] = useState<(typeof TIERS)[number]>("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const tierParam = tier === "all" ? undefined : tier;

  const { data = [], isLoading, isError } = useQuery({
    queryKey: ["eval-dataset", tierParam],
    queryFn: () => getEvalDataset(tierParam),
  });

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Evaluation Dataset</h2>
          <p className="mt-1 text-slate-400">
            Filter eval questions by difficulty tier.
          </p>
        </div>
        <button
          type="button"
          onClick={() => downloadCsv(data, `eval_dataset_${tier}.csv`)}
          disabled={data.length === 0}
          className={cn(
            "rounded-lg px-4 py-2 text-sm font-semibold transition-colors",
            data.length === 0
              ? "cursor-not-allowed bg-slate-700 text-slate-400"
              : "bg-indigo-600 text-white hover:bg-indigo-500",
          )}
        >
          Export CSV
        </button>
      </div>

      <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-4">
        {TIERS.map((t) => (
          <button
            key={t}
            type="button"
            onClick={() => setTier(t)}
            className={cn(
              "rounded-full px-4 py-1.5 text-sm font-medium capitalize transition-colors",
              tier === t
                ? "bg-indigo-600 text-white"
                : "bg-slate-800 text-slate-300 hover:bg-slate-700",
            )}
          >
            {t}
          </button>
        ))}
      </div>

      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/50">
        {isLoading ? (
          <p className="p-6 text-slate-500">Loading...</p>
        ) : isError ? (
          <p className="p-6 text-red-400">
            Failed to load dataset. Is the API running?
          </p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/80 text-xs uppercase text-slate-500">
              <tr>
                <th className="px-4 py-3 font-medium">ID</th>
                <th className="px-4 py-3 font-medium">Tier</th>
                <th className="px-4 py-3 font-medium">Question</th>
                <th className="px-4 py-3 font-medium">Expected Facts</th>
                <th className="px-4 py-3 font-medium">Sources</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {data.length === 0 ? (
                <tr>
                  <td
                    colSpan={5}
                    className="px-4 py-8 text-center text-slate-500"
                  >
                    No evaluation questions match the current filter.
                  </td>
                </tr>
              ) : (
                data.map((row) => (
                  <Fragment key={row.question_id}>
                    <tr
                      className="cursor-pointer hover:bg-slate-800/40"
                      onClick={() => setExpandedId(expandedId === row.question_id ? null : row.question_id)}
                    >
                      <td className="px-4 py-3 font-mono text-xs text-slate-400">
                        {row.question_id}
                      </td>
                      <td className="px-4 py-3 capitalize text-slate-300">
                        {row.tier}
                      </td>
                      <td className="px-4 py-3 text-slate-200">{row.question}</td>
                      <td className="max-w-[200px] truncate px-4 py-3 text-xs text-slate-400">
                        {row.expected_facts?.join(", ") || "-"}
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-400">
                        {row.source_tables?.join(", ") || "-"}
                      </td>
                    </tr>
                    {expandedId === row.question_id && (
                      <tr key={`${row.question_id}-detail`}>
                        <td colSpan={5} className="bg-slate-950/60 px-6 py-4">
                          <div className="grid gap-3 text-xs md:grid-cols-2">
                            {row.ground_truth_sql && (
                              <div>
                                <span className="font-semibold text-slate-400">Gold SQL:</span>
                                <pre className="mt-1 overflow-x-auto rounded bg-slate-900 p-2 text-slate-300">
                                  {row.ground_truth_sql}
                                </pre>
                              </div>
                            )}
                            {row.difficulty_notes && (
                              <div>
                                <span className="font-semibold text-slate-400">Difficulty Notes:</span>
                                <p className="mt-1 text-slate-300">{row.difficulty_notes}</p>
                              </div>
                            )}
                            {row.question_style && (
                              <div>
                                <span className="font-semibold text-slate-400">Style:</span>
                                <span className="ml-2 text-slate-300">{row.question_style}</span>
                              </div>
                            )}
                            {row.original_template && (
                              <div>
                                <span className="font-semibold text-slate-400">Template:</span>
                                <p className="mt-1 text-slate-300">{row.original_template}</p>
                              </div>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))
              )}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
