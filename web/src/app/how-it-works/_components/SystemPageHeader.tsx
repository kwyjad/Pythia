// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The header every page under /how-it-works carries: a breadcrumb back to
// How it works, the page's public title, an optional one-line intro, and an
// optional slot on the right (the Test toggle on Latest run).

import Link from "next/link";
import type { ReactNode } from "react";

export const HOW_IT_WORKS_HREF = "/how-it-works";

export default function SystemPageHeader({
  title,
  intro,
  right,
}: {
  title: string;
  intro?: ReactNode;
  right?: ReactNode;
}) {
  return (
    <header className="space-y-2">
      <nav aria-label="Breadcrumb" className="text-sm text-fred-muted">
        <Link href={HOW_IT_WORKS_HREF} className="font-medium text-fred-primary underline">
          How it works
        </Link>
        <span aria-hidden="true"> / </span>
        <span aria-current="page">{title}</span>
      </nav>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <h1 className="text-3xl font-semibold text-fred-text">{title}</h1>
        {right ? <div className="shrink-0">{right}</div> : null}
      </div>
      {intro ? <div className="max-w-3xl text-sm text-fred-text">{intro}</div> : null}
    </header>
  );
}
