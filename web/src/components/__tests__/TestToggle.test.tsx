import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const push = vi.fn();
let search = "";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push }),
  usePathname: () => "/how-it-works/latest-run",
  useSearchParams: () => new URLSearchParams(search),
}));

import TestToggle from "../TestToggle";

describe("TestToggle", () => {
  beforeEach(() => {
    push.mockReset();
    search = "";
  });

  it("turns include_test on", () => {
    render(<TestToggle />);
    expect(screen.getByText("Test OFF")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Test runs/ }));
    expect(push).toHaveBeenCalledWith("/how-it-works/latest-run?include_test=true");
  });

  it("turns include_test off and keeps other parameters", () => {
    search = "include_test=true&x=1";
    render(<TestToggle />);
    expect(screen.getByRole("button", { name: /Test runs/ })).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(screen.getByRole("button", { name: /Test ON/ }));
    expect(push).toHaveBeenCalledWith("/how-it-works/latest-run?x=1");
  });
});
