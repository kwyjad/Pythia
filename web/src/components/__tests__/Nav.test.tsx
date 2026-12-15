import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const push = vi.fn();
let pathname = "/questions";
let search = "";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push }),
  usePathname: () => pathname,
  useSearchParams: () => new URLSearchParams(search),
}));

vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: any) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

import Nav, { NAV_LINKS, isActivePath } from "../Nav";

const mainNav = () => screen.getByRole("navigation", { name: "Main" });

describe("Nav", () => {
  beforeEach(() => {
    push.mockReset();
    pathname = "/questions";
    search = "";
  });

  it("shows the five primary items in the top bar", () => {
    render(<Nav />);
    const nav = mainNav();
    for (const label of [
      "This month's forecast",
      "Countries",
      "All forecasts",
      "Track record",
      "How it works",
    ]) {
      expect(within(nav).getByRole("link", { name: label })).toBeInTheDocument();
    }
    expect(NAV_LINKS).toHaveLength(5);
  });

  it("marks the active item with aria-current", () => {
    render(<Nav />);
    const nav = mainNav();
    expect(within(nav).getByRole("link", { name: "All forecasts" })).toHaveAttribute(
      "aria-current",
      "page"
    );
    expect(within(nav).getByRole("link", { name: "Countries" })).not.toHaveAttribute(
      "aria-current"
    );
  });

  it("does not treat /performance-analysis as /performance", () => {
    expect(isActivePath("/performance-analysis", "/performance")).toBe(false);
    expect(isActivePath("/performance/x", "/performance")).toBe(true);
    expect(isActivePath("/countries", "/")).toBe(false);
  });

  it("has no More menu and no test toggle in the header", () => {
    render(<Nav />);
    expect(within(mainNav()).queryByRole("button", { name: /More/ })).toBeNull();
    expect(within(mainNav()).getAllByRole("link")).toHaveLength(5);
    expect(screen.queryByText(/Test runs/)).toBeNull();
    expect(within(mainNav()).getByRole("link", { name: "How it works" })).toHaveAttribute(
      "href",
      "/how-it-works"
    );
  });

  it("marks How it works active on its system pages", () => {
    pathname = "/how-it-works/costs";
    render(<Nav />);
    expect(within(mainNav()).getByRole("link", { name: "How it works" })).toHaveAttribute(
      "aria-current",
      "page"
    );
  });

  it("still shows the test strip when include_test is on", () => {
    search = "include_test=true&x=1";
    render(<Nav />);
    expect(screen.getByText(/Showing test run data/)).toBeInTheDocument();
  });

  it("shows the forecast banner and no Substack link", () => {
    render(<Nav />);
    expect(screen.getByText(/Experimental system\./)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "What this means" })).toHaveAttribute(
      "href",
      "/how-it-works#limits"
    );
    expect(screen.queryByText(/Substack/)).toBeNull();
  });
});
