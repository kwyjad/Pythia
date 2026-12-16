"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The site header (Dec 2026 redesign). NAV_LINKS is the single list of
// primary destinations: it is rendered as a visible top bar at md and up,
// and inside the dropdown below md, so the two can never drift. Since
// prompt 5 there is no "More" menu: every system page lives under
// /how-it-works and is linked from that page, and the Test ON/OFF toggle
// sits on /how-it-works/latest-run (TestToggle.tsx).

import Link from "next/link";
import { usePathname, useSearchParams } from "next/navigation";
import { useEffect, useRef, useState } from "react";

export type NavLink = { href: string; label: string };

export const NAV_LINKS: NavLink[] = [
  { href: "/", label: "This month's forecast" },
  { href: "/countries", label: "Countries" },
  { href: "/questions", label: "All forecasts" },
  { href: "/track-record", label: "Track record" },
  { href: "/how-it-works", label: "How it works" },
];

/** Exact match, or a sub-path: "/track-record" is active on "/track-record/reports"
 *  but "/performance" is not active on "/performance-analysis". */
export function isActivePath(pathname: string | null, href: string): boolean {
  if (!pathname) return false;
  if (href === "/") return pathname === "/";
  return pathname === href || pathname.startsWith(`${href}/`);
}

export const FORECAST_BANNER_TEXT =
  "Experimental system. These are machine forecasts under evaluation, not reports of current conditions.";

export const LIMITS_HREF = "/how-it-works#limits";

function useDismissable<T extends HTMLElement>(open: boolean, close: () => void) {
  const ref = useRef<T | null>(null);
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent) => {
      if (ref.current && !ref.current.contains(event.target as Node)) close();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open, close]);
  return ref;
}

const menuItemClass = (active: boolean) =>
  `flex min-h-[44px] items-center px-4 text-[15px] font-medium hover:bg-fred-bg ${
    active ? "text-fred-primary underline decoration-2 underline-offset-4" : "text-fred-text"
  }`;

const Nav = () => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const pathname = usePathname();
  const searchParams = useSearchParams();
  const includeTest = searchParams.get("include_test") === "true";

  const mobileRef = useDismissable<HTMLDivElement>(mobileOpen, () => setMobileOpen(false));

  // Close menus on navigation, or they stay open over the new page.
  useEffect(() => {
    setMobileOpen(false);
  }, [pathname]);

  const renderMenuLinks = (links: NavLink[], onPick: () => void) =>
    links.map((link) => {
      const active = isActivePath(pathname, link.href);
      return (
        <Link
          key={link.href}
          href={link.href}
          role="menuitem"
          aria-current={active ? "page" : undefined}
          className={menuItemClass(active)}
          onClick={onPick}
        >
          {link.label}
        </Link>
      );
    });

  return (
    <>
      <header className="border-b border-fred-border bg-fred-surface">
        <div className="mx-auto flex w-full max-w-screen-2xl flex-col gap-2 px-4 py-2 md:px-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center justify-between gap-3">
            <Link href="/" className="flex min-h-[44px] items-center gap-3">
              <img
                src="/brand/fred_logo_88.png"
                alt=""
                width={44}
                height={44}
                className="h-11 w-11"
              />
              <span className="flex flex-col leading-tight">
                <span className="text-xl font-semibold text-fred-primary">Fred</span>
                <span className="text-xs text-fred-muted">Humanitarian forecasting system</span>
              </span>
            </Link>

            {/* Below md: one dropdown holding every destination. */}
            <div className="relative md:hidden" ref={mobileRef}>
              <button
                type="button"
                className="flex min-h-[44px] items-center gap-2 rounded-md border border-fred-border px-3 text-[15px] font-medium text-fred-primary"
                aria-label="Open navigation menu"
                aria-haspopup="menu"
                aria-expanded={mobileOpen}
                onClick={() => setMobileOpen((o) => !o)}
              >
                <svg
                  className="h-5 w-5"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="3" y1="6" x2="21" y2="6" />
                  <line x1="3" y1="12" x2="21" y2="12" />
                  <line x1="3" y1="18" x2="21" y2="18" />
                </svg>
                <span>Menu</span>
              </button>
              {mobileOpen ? (
                <div
                  role="menu"
                  aria-label="Site navigation"
                  className="absolute right-0 z-50 mt-2 max-h-[80vh] w-72 overflow-y-auto rounded-md border border-fred-border bg-fred-surface py-2 shadow-lg"
                >
                  {renderMenuLinks(NAV_LINKS, () => setMobileOpen(false))}
                </div>
              ) : null}
            </div>
          </div>

          {/* md and up: a visible bar. */}
          <nav aria-label="Main" className="hidden md:block">
            <ul className="flex flex-wrap items-center gap-x-1">
              {NAV_LINKS.map((link) => {
                const active = isActivePath(pathname, link.href);
                return (
                  <li key={link.href}>
                    <Link
                      href={link.href}
                      aria-current={active ? "page" : undefined}
                      className={`flex min-h-[44px] items-center border-b-2 px-3 text-[15px] font-medium transition-colors ${
                        active
                          ? "border-fred-primary text-fred-primary"
                          : "border-transparent text-fred-text hover:text-fred-primary"
                      }`}
                    >
                      {link.label}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </nav>
        </div>
      </header>

      <div className="border-b border-fred-border bg-[#EEF4F7] px-4 py-2 text-center text-[13px] text-fred-text">
        {FORECAST_BANNER_TEXT}{" "}
        <Link href={LIMITS_HREF} className="font-medium text-fred-primary underline">
          What this means
        </Link>
      </div>

      {includeTest && (
        <div className="border-b border-amber-200 bg-amber-50 px-6 py-1 text-center text-xs text-amber-700">
          Showing test run data alongside production data
        </div>
      )}
    </>
  );
};

export default Nav;
