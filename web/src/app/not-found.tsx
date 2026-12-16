// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Any address the site does not serve, inside the normal header and footer.

import Link from "next/link";

export const metadata = { title: "Page not found" };

export const NOT_FOUND_LINKS = [
  { href: "/", label: "This month's forecast" },
  { href: "/questions", label: "All forecasts" },
  { href: "/how-it-works", label: "How it works" },
];

export default function NotFound() {
  return (
    <section className="mx-auto max-w-2xl space-y-4 py-12">
      <h1 className="text-3xl font-semibold text-fred-primary">We couldn&apos;t find that page</h1>
      <p className="text-fred-text">
        The link may be old, or the page may have moved. These are good places to start:
      </p>
      <ul className="flex flex-wrap gap-3">
        {NOT_FOUND_LINKS.map((l) => (
          <li key={l.href}>
            <Link
              href={l.href}
              className="inline-block rounded-md border border-fred-primary px-4 py-2 text-sm font-medium text-fred-primary hover:bg-[#F2F7F9]"
            >
              {l.label}
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
