import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart as RechartsRadar,
  ResponsiveContainer,
} from "recharts";

export type RadarDatum = Record<string, string | number>;

type RadarChartProps = {
  data: RadarDatum[];
  metrics: string[];
  /** Optional name key for legend (default: "name") */
  nameKey?: string;
};

/** Radar chart: rows are spokes (scorers), each Radar polygon is an approach. */
export function RadarChart({ data, metrics, nameKey = "name" }: RadarChartProps) {
  const colors = ["#6366f1", "#22c55e", "#f97316", "#ec4899"];

  return (
    <div className="h-[320px] w-full">
      {data.length === 0 ? (
        <p className="flex h-full items-center justify-center text-sm text-slate-500">
          No benchmark data available.
        </p>
      ) : (
        <ResponsiveContainer width="100%" height="100%">
          <RechartsRadar cx="50%" cy="50%" outerRadius="70%" data={data}>
            <PolarGrid stroke="#334155" />
            <PolarAngleAxis
              dataKey={nameKey}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
            />
            <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: "#64748b" }} />
            {metrics.map((m, i) => (
              <Radar
                key={m}
                name={m}
                dataKey={m}
                stroke={colors[i % colors.length]}
                fill={colors[i % colors.length]}
                fillOpacity={0.35}
              />
            ))}
            <Legend />
          </RechartsRadar>
        </ResponsiveContainer>
      )}
    </div>
  );
}
