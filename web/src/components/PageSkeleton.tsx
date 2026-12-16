// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// A light outline of a page while its data loads, so a slow API shows the
// page's structure rather than a blank screen.

type Props = {
  /** "home" adds a side column; "table" a block of rows; "tabs" a tab bar. */
  variant?: "home" | "table" | "tabs";
  label?: string;
};

const Bar = ({ className }: { className: string }) => (
  <div className={`animate-pulse rounded bg-[#E8ECEE] ${className}`} />
);

export default function PageSkeleton({ variant = "home", label = "Loading" }: Props) {
  return (
    <div
      className="mx-auto max-w-[1240px] space-y-6"
      role="status"
      aria-live="polite"
      aria-label={label}
      data-testid="page-skeleton"
    >
      <span className="sr-only">{label}…</span>
      <Bar className="h-4 w-48" />
      <Bar className="h-8 w-full max-w-2xl" />
      <Bar className="h-4 w-full max-w-xl" />
      {variant === "tabs" ? (
        <div className="flex gap-3">
          {[0, 1, 2, 3, 4].map((i) => (
            <Bar key={i} className="h-8 w-24" />
          ))}
        </div>
      ) : null}
      {variant === "home" ? (
        <div className="grid gap-8 lg:grid-cols-[minmax(0,65fr)_minmax(0,35fr)]">
          <div className="space-y-4">
            {[0, 1, 2].map((i) => (
              <div key={i} className="space-y-3 rounded-lg border border-fred-border bg-fred-surface p-4">
                <Bar className="h-5 w-2/3" />
                <Bar className="h-4 w-full" />
                <Bar className="h-4 w-5/6" />
              </div>
            ))}
          </div>
          <div className="space-y-4">
            <Bar className="h-56 w-full" />
            <Bar className="h-32 w-full" />
          </div>
        </div>
      ) : (
        <div className="space-y-2 rounded-lg border border-fred-border bg-fred-surface p-4">
          {Array.from({ length: 8 }, (_, i) => (
            <Bar key={i} className="h-6 w-full" />
          ))}
        </div>
      )}
    </div>
  );
}
