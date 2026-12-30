import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";

import CycleCost from "../../app/how-it-works/costs/CycleCost";

const cycle = {
  cycle: "2026-12", total_usd: 58.7, budget_usd: 100, warn_usd: 80, status: "ok",
  one_off_usd: 6.64, estimate_from: "2026-11",
  parts: [{ part: "critic", label: "Sibyl critic", kind: "optional" as const, drop_rank: 2,
    spent_usd: 0, pending_usd: 0, estimate_usd: null }],
  one_off: [{ name: "hindcast", usd: 6.64 }],
  dropped: [],
};

describe("CycleCost", () => {
  it("says the request failed and shows no zero", () => {
    const html = renderToStaticMarkup(<CycleCost data={null} />);
    expect(html).toContain("could not be loaded");
    expect(html).not.toContain("$0");
  });

  it("counts one-off work apart and names what was dropped", () => {
    expect(renderToStaticMarkup(<CycleCost data={cycle} />)).toContain("Nothing was dropped");
    const html = renderToStaticMarkup(
      <CycleCost data={{ ...cycle, dropped: [{ part: "critic", label: "Sibyl critic", reason: "x" }] }} />,
    );
    expect(html).toContain("$58.70 spent of a budget of $100");
    expect(html).toContain("one-off, counted apart");
    expect(html).toContain("Dropped to stay inside the budget: Sibyl critic.");
  });
});
