"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// What a visitor sees when a page throws. The error itself goes to the
// browser console only: a stack trace or an API URL is no use to a visitor
// and says more about the system than it needs to.

import Link from "next/link";
import { useEffect } from "react";

export default function ErrorPage({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <section className="mx-auto max-w-2xl space-y-4 py-12" role="alert">
      <h1 className="text-3xl font-semibold text-fred-primary">
        Something went wrong loading this page
      </h1>
      <p className="text-fred-text">
        This is usually brief, for example while a newly published forecast is loading. Try
        again in a moment.
      </p>
      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={() => reset()}
          className="rounded-md bg-fred-primary px-4 py-2 text-sm font-medium text-white hover:opacity-90"
        >
          Try again
        </button>
        <Link
          href="/"
          className="rounded-md border border-fred-primary px-4 py-2 text-sm font-medium text-fred-primary hover:bg-[#F2F7F9]"
        >
          Go to this month&apos;s forecast
        </Link>
      </div>
    </section>
  );
}
