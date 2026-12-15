// Pythia / Copyright (c) 2025 Kevin Wyjad

import Link from "next/link";

export const GITHUB_URL = "https://github.com/kwyjad/Pythia";

export default function Footer() {
  return (
    <footer className="mt-12 border-t border-fred-border bg-fred-surface">
      <div className="mx-auto flex max-w-screen-2xl flex-col gap-2 px-4 py-6 text-sm text-fred-muted md:flex-row md:items-center md:justify-between md:px-6">
        <p className="text-sm text-fred-muted">
          Fred is an experimental, open-source forecasting project.
        </p>
        <nav aria-label="Footer" className="flex gap-4">
          <Link href="/about" className="font-medium text-fred-primary underline">
            How it works
          </Link>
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
