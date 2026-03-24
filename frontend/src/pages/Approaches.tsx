import { useQuery } from "@tanstack/react-query";
import { fetchApproaches } from "@/api/client";
import { ApproachCard } from "@/components/ApproachCard";
import { STATIC_APPROACHES } from "@/data/staticApproaches";

export function Approaches() {
  const { data, isError } = useQuery({
    queryKey: ["approaches"],
    queryFn: fetchApproaches,
    retry: false,
  });

  const list = !isError && data?.length ? data : STATIC_APPROACHES;

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white">Approach Explorer</h2>
        <p className="mt-1 text-slate-400">
          {isError
            ? "API unavailable — showing static catalog."
            : "Browse registered benchmarking approaches."}
        </p>
      </div>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {list.map((a) => (
          <ApproachCard key={a.id} approach={a} />
        ))}
      </div>
    </div>
  );
}
