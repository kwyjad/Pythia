"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The Test ON/OFF switch. It sets or clears include_test on the current URL;
// the amber strip under the header (Nav.tsx) shows while it is on. Since the
// Dec 2026 redesign (prompt 5) it lives on /how-it-works/latest-run rather
// than in a nav menu.

import { usePathname, useRouter, useSearchParams } from "next/navigation";

export default function TestToggle() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const includeTest = searchParams.get("include_test") === "true";

  const toggle = () => {
    const params = new URLSearchParams(searchParams.toString());
    if (includeTest) {
      params.delete("include_test");
    } else {
      params.set("include_test", "true");
    }
    const qs = params.toString();
    router.push(qs ? `${pathname}?${qs}` : pathname);
  };

  return (
    <button
      type="button"
      onClick={toggle}
      aria-pressed={includeTest}
      className="flex min-h-[44px] items-center gap-3 rounded-md border border-fred-border bg-fred-surface px-3 text-[15px] font-medium text-fred-text hover:bg-fred-bg"
      title={includeTest ? "Test data included. Click to hide." : "Test data hidden. Click to show."}
    >
      <span>Test runs</span>
      <span
        className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
          includeTest
            ? "border border-amber-300 bg-amber-100 text-amber-800"
            : "border border-fred-border bg-fred-surface text-fred-muted"
        }`}
      >
        {includeTest ? "Test ON" : "Test OFF"}
      </span>
    </button>
  );
}
