// Pythia / Copyright (c) 2025 Kevin Wyjad

export type CyclePart = {
  part: string;
  label: string;
  kind: "required" | "optional" | "unranked";
  drop_rank: number | null;
  spent_usd: number;
  pending_usd: number;
  estimate_usd: number | null;
};

export type CycleCostResponse = {
  cycle: string;
  total_usd: number;
  budget_usd: number;
  warn_usd: number;
  status: string;
  one_off_usd: number;
  estimate_from: string | null;
  parts: CyclePart[];
  one_off: { name: string; usd: number }[];
  dropped: { part: string; label: string; reason: string }[];
};

const usd = (v: number | null) => (v === null ? "" : `$${v.toFixed(2)}`);

const KIND: Record<CyclePart["kind"], string> = {
  required: "always runs",
  optional: "dropped first if money runs short",
  unranked: "keeps to its own cap",
};

// One monthly cycle, from the data update on the 11th to the last report,
// against its budget (pythia/cycle_budget.py). A failed request says so: an
// empty table would read as a month that cost nothing.
export default function CycleCost({ data }: { data: CycleCostResponse | null }) {
  return (
    <section className="space-y-2">
      <h2 className="text-xl font-semibold">This cycle against its budget</h2>
      {!data ? (
        <p className="text-sm text-fred-text">The cycle&apos;s cost could not be loaded.</p>
      ) : (
        <>
          <p className="text-sm text-fred-text">
            Cycle of {data.cycle}: {usd(data.total_usd)} spent of a budget of ${data.budget_usd.toFixed(0)}.
            A cycle runs from the data update on the 11th to the last published report. Work done once,
            such as filling in old months, is counted apart: {usd(data.one_off_usd)}.
          </p>
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="text-left">
                  <th className="px-2 py-1">Part</th>
                  <th className="px-2 py-1">Place in the budget</th>
                  <th className="px-2 py-1 text-right">Spent</th>
                  <th className="px-2 py-1 text-right">Submitted, estimated</th>
                  <th className="px-2 py-1 text-right">Expected</th>
                </tr>
              </thead>
              <tbody>
                {data.parts.map((p) => (
                  <tr key={p.part} className="border-t border-fred-border">
                    <td className="px-2 py-1">{p.label}</td>
                    <td className="px-2 py-1">{KIND[p.kind]}</td>
                    <td className="px-2 py-1 text-right">{usd(p.spent_usd)}</td>
                    <td className="px-2 py-1 text-right">{p.pending_usd > 0 ? usd(p.pending_usd) : ""}</td>
                    <td className="px-2 py-1 text-right">{usd(p.estimate_usd)}</td>
                  </tr>
                ))}
                {data.one_off.map((o) => (
                  <tr key={o.name} className="border-t border-fred-border">
                    <td className="px-2 py-1">{o.name}</td>
                    <td className="px-2 py-1">one-off, counted apart</td>
                    <td className="px-2 py-1 text-right">{usd(o.usd)}</td>
                    <td />
                    <td />
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-sm text-fred-text">
            {data.dropped.length === 0
              ? "Nothing was dropped to stay inside the budget."
              : `Dropped to stay inside the budget: ${data.dropped.map((d) => d.label).join(", ")}.`}
          </p>
        </>
      )}
    </section>
  );
}
