// Pythia / Copyright (c) 2025 Kevin Wyjad

import Link from "next/link";

export const GITHUB_URL = "https://github.com/kwyjad/Pythia";

export default function Footer() {
  // The debug page is linked only when the debug UI is switched on.
  const showDebug = process.env.NEXT_PUBLIC_FRED_DEBUG_UI === "1";
  return (
    <footer className="mt-12 border-t border-fred-border bg-fred-surface">
      <div className="mx-auto flex max-w-screen-2xl flex-col gap-2 px-4 py-6 text-sm text-fred-muted md:flex-row md:items-center md:justify-between md:px-6">
        <p className="text-sm text-fred-muted">
          Fred is an experimental, open-source forecasting project.
        </p>
        <nav aria-label="Footer" className="flex gap-4">
          <Link href="/how-it-works" className="font-medium text-fred-primary underline">
            How it works
          </Link>
          {showDebug ? (
            <Link href="/debug" className="font-medium text-fred-primary underline">
              Debug
            </Link>
          ) : null}
          <a
            href={GITHUB_URL}
            rel="noreferrer noopener"
            target="_blank"
            className="font-medium text-fred-primary underline"
          >
            Code on GitHub
          </a>
        </nav>
      </div>
    </footer>
  );
}
