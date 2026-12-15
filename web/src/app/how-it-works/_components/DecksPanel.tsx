// Pythia
// Copyright (c) 2025 Kevin Wyjad
// Licensed under the Pythia Non-Commercial Public License v1.0.
// See the LICENSE file in the project root for details.

import type { Deck } from "../../../lib/decks";
import { formatSize, plainDeckTitle } from "../../../lib/decks";

const LINK =
  "font-medium text-fred-primary underline underline-offset-2 hover:text-fred-text";

/** The eight explainer decks: number, plain title, View, Download. */
export default function DecksPanel({ decks }: { decks: Deck[] }) {
  return (
    <section
      id="slides"
      aria-labelledby="slide-decks"
      className="scroll-mt-20 rounded-lg border border-fred-border bg-fred-surface p-5 shadow-fredCard"
    >
      <h2 id="slide-decks" className="text-xl font-semibold text-fred-text">
        Explainer slides
      </h2>
      <p className="mt-1 text-sm text-fred-text">
        Eight short slide decks that walk through Fred one part at a time. Start
        with the overview.
      </p>
      {decks.length === 0 ? (
        <p className="mt-3 text-sm text-fred-text" data-testid="decks-unavailable">
          The slide decks are not available yet. Please check back later.
        </p>
      ) : (
        <ol className="mt-3 divide-y divide-fred-border">
          {decks.map((d) => {
            const size = formatSize(d.sizeBytes);
            return (
              <li
                key={d.number}
                className="flex flex-wrap items-baseline gap-x-4 gap-y-1 py-2 text-sm"
              >
                <span className="min-w-[12rem] flex-1 text-fred-text">
                  <span className="mr-2 inline-block w-5 text-fred-muted">{d.number}</span>
                  <span title={d.title}>{plainDeckTitle(d)}</span>
                </span>
                {d.viewUrl && (
                  <a href={d.viewUrl} target="_blank" rel="noopener noreferrer" className={LINK}>
                    View
                  </a>
                )}
                {d.downloadUrl && (
                  <a href={d.downloadUrl} rel="noopener noreferrer" className={LINK}>
                    Download{size ? ` (${size})` : ""}
                  </a>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
