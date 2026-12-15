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

import Nav, { MORE_LINKS, NAV_LINKS, isActivePath } from "../Nav";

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

  it("keeps the system pages in the More menu", () => {
    render(<Nav />);
    fireEvent.click(within(mainNav()).getByRole("button", { name: /More/ }));
    const menu = screen.getByRole("menu", { name: "More pages" });
    for (const link of MORE_LINKS) {
      expect(within(menu).getByRole("menuitem", { name: link.label })).toHaveAttribute(
        "href",
        link.href
      );
    }
  });

  it("the Test toggle still sets include_test", () => {
    render(<Nav />);
    fireEvent.click(within(mainNav()).getByRole("button", { name: /More/ }));
    const menu = screen.getByRole("menu", { name: "More pages" });
    fireEvent.click(within(menu).getByRole("menuitem", { name: /Test runs/ }));
    expect(push).toHaveBeenCalledWith("/questions?include_test=true");
  });

  it("shows the test strip and turns include_test off", () => {
    search = "include_test=true&x=1";
    render(<Nav />);
    expect(screen.getByText(/Showing test run data/)).toBeInTheDocument();
    fireEvent.click(within(mainNav()).getByRole("button", { name: /More/ }));
    const menu = screen.getByRole("menu", { name: "More pages" });
    fireEvent.click(within(menu).getByRole("menuitem", { name: /Test ON/ }));
    expect(push).toHaveBeenCalledWith("/questions?x=1");
  });

  it("shows the forecast banner and no Substack link", () => {
    render(<Nav />);
    expect(screen.getByText(/Experimental system\./)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "What this means" })).toHaveAttribute(
      "href",
      "/about#limits"
    );
    expect(screen.queryByText(/Substack/)).toBeNull();
  });
});
