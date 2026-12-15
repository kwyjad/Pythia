"use client";

// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// The site's one tooltip. Three ways to give it content:
//   <InfoTooltip text="..." />              one paragraph (back-compatible)
//   <InfoTooltip term="track2" />           a GLOSSARY entry (plain + technical)
//   <InfoTooltip plain="..." technical="..." href="/how-it-works#x" label="..." />
// With both a plain and a technical part it renders them as two labelled
// sections, "In plain words" and "Technical". It opens on hover, focus and
// click or tap, closes on Escape and outside click, and is kept inside the
// viewport. The panel is portalled to <body> so a table's overflow cannot
// clip it.
//
// The trigger is a real <button>. Inside another interactive element (a
// sortable table header is itself a <button>) a nested <button> is invalid
// HTML that the browser's parser splits apart, so such containers wrap their
// content in <InsideInteractive>, and the trigger then renders as a
// focusable span with role="button" and the same keyboard handling.

import {
  createContext,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import type {
  KeyboardEvent as ReactKeyboardEvent,
  MouseEvent as ReactMouseEvent,
  ReactNode,
} from "react";

import { GLOSSARY, type GlossaryKey } from "../lib/public_names";

const NestedInteractiveContext = createContext(false);

export function InsideInteractive({ children }: { children: ReactNode }) {
  return (
    <NestedInteractiveContext.Provider value={true}>
      {children}
    </NestedInteractiveContext.Provider>
  );
}

export type InfoTooltipProps = {
  /** One paragraph of help (the original API). */
  text?: string;
  /** A GLOSSARY key; supplies label, plain and technical text. */
  term?: GlossaryKey;
  plain?: string;
  technical?: string;
  /** Optional "More" link at the foot of the panel. */
  href?: string;
  /** Names the trigger: aria-label "What is {label}?". */
  label?: string;
};

type Position = { top: number; left: number };

const OFFSET = 8;
const MAX_WIDTH = 360;
const CLOSE_DELAY_MS = 120;

function resolveContent(props: InfoTooltipProps) {
  const entry = props.term ? GLOSSARY[props.term] : undefined;
  const plain = props.plain ?? entry?.plain ?? props.text ?? "";
  const technical = props.technical ?? entry?.technical ?? "";
  const label = props.label ?? entry?.label ?? "this";
  return { plain, technical, label, href: props.href };
}

export default function InfoTooltip(props: InfoTooltipProps) {
  const { plain, technical, label, href } = resolveContent(props);
  const nested = useContext(NestedInteractiveContext);
  const tooltipId = useId();

  const triggerRef = useRef<HTMLElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const closeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [open, setOpenState] = useState(false);
  // Pinned = opened by a click or tap; hover-out and blur then leave it open
  // until a second click, Escape or an outside click. (A tap fires
  // mouseenter before click, so a plain toggle would open and shut at once.)
  const pinned = useRef(false);
  const setOpen = (value: boolean | ((prev: boolean) => boolean)) => {
    setOpenState((prev) => {
      const next = typeof value === "function" ? value(prev) : value;
      if (!next) pinned.current = false;
      return next;
    });
  };
  const [position, setPosition] = useState<Position | null>(null);

  const cancelClose = () => {
    if (closeTimer.current) {
      clearTimeout(closeTimer.current);
      closeTimer.current = null;
    }
  };
  const openNow = () => {
    cancelClose();
    setOpen(true);
  };
  // A short delay lets the pointer travel from the trigger into the panel
  // (to follow the "More" link) without the panel closing under it.
  const closeSoon = () => {
    cancelClose();
    if (pinned.current) return;
    closeTimer.current = setTimeout(() => setOpen(false), CLOSE_DELAY_MS);
  };

  const updatePosition = () => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const width = Math.min(MAX_WIDTH, vw - 2 * OFFSET);
    const left = Math.min(Math.max(OFFSET, rect.left), Math.max(OFFSET, vw - width - OFFSET));
    const panelHeight = tooltipRef.current?.offsetHeight ?? 0;
    let top = rect.bottom + OFFSET;
    // Flip above the trigger when there is no room below but room above.
    if (panelHeight && top + panelHeight > vh - OFFSET && rect.top - OFFSET - panelHeight >= OFFSET) {
      top = rect.top - OFFSET - panelHeight;
    }
    setPosition({ top, left });
  };

  useEffect(() => {
    if (!open) return;
    updatePosition();
    const onScrollOrResize = () => updatePosition();
    const onPointerDown = (event: globalThis.MouseEvent) => {
      const target = event.target as Node | null;
      if (triggerRef.current?.contains(target) || tooltipRef.current?.contains(target)) return;
      setOpen(false);
    };
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("scroll", onScrollOrResize, true);
    window.addEventListener("resize", onScrollOrResize);
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("scroll", onScrollOrResize, true);
      window.removeEventListener("resize", onScrollOrResize);
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Re-measure once the panel has rendered, so the flip uses its real height.
  useLayoutEffect(() => {
    if (open && tooltipRef.current) updatePosition();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, position === null]);

  useEffect(() => () => cancelClose(), []);

  const handleMouseDown = (event: ReactMouseEvent<HTMLElement>) => {
    // Keep a click on the trigger from also sorting a table header or
    // toggling a parent <summary>.
    event.preventDefault();
    event.stopPropagation();
  };

  const handleClick = (event: ReactMouseEvent<HTMLElement>) => {
    event.preventDefault();
    event.stopPropagation();
    cancelClose();
    if (pinned.current) {
      setOpen(false);
    } else {
      pinned.current = true;
      setOpen(true);
    }
  };

  const handleKeyDown = (event: ReactKeyboardEvent<HTMLElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      return;
    }
    if (nested && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      event.stopPropagation();
      if (pinned.current) {
        setOpen(false);
      } else {
        pinned.current = true;
        setOpen(true);
      }
    }
  };

  const triggerProps = {
    "aria-label": `What is ${label}?`,
    "aria-describedby": open ? tooltipId : undefined,
    "aria-expanded": open,
    className:
      "inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-fred-primary text-xs font-semibold leading-none text-fred-primary hover:bg-fred-primary hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-fred-primary focus-visible:ring-offset-1 align-middle",
    onMouseDown: handleMouseDown,
    onClick: handleClick,
    onKeyDown: handleKeyDown,
    onMouseEnter: openNow,
    onMouseLeave: closeSoon,
    onFocus: openNow,
    onBlur: closeSoon,
  };

  const trigger = nested ? (
    <span
      ref={(el) => {
        triggerRef.current = el;
      }}
      role="button"
      tabIndex={0}
      {...triggerProps}
    >
      ?
    </span>
  ) : (
    <button
      ref={(el) => {
        triggerRef.current = el;
      }}
      type="button"
      {...triggerProps}
    >
      ?
    </button>
  );

  const hasBoth = Boolean(plain && technical);

  const panel =
    open && typeof document !== "undefined"
      ? createPortal(
          <div
            ref={tooltipRef}
            id={tooltipId}
            role="tooltip"
            onMouseEnter={cancelClose}
            onMouseLeave={closeSoon}
            className="z-50 rounded-lg border border-fred-border bg-fred-surface p-4 text-left font-normal normal-case tracking-normal text-fred-text shadow-[0_4px_16px_rgba(0,0,0,0.12)]"
            style={{
              position: "fixed",
              top: position?.top ?? -9999,
              left: position?.left ?? -9999,
              maxWidth: MAX_WIDTH,
              width: "max-content",
              visibility: position ? "visible" : "hidden",
            }}
          >
            {hasBoth ? (
              <>
                <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-fred-primary">
                  In plain words
                </p>
                <p className="text-[15px] leading-normal text-fred-text">{plain}</p>
                <div className="my-3 border-t border-fred-border" />
                <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-fred-muted">
                  Technical
                </p>
                <p className="text-sm leading-normal text-fred-muted">{technical}</p>
              </>
            ) : (
              <p className="text-[15px] leading-normal text-fred-text">
                {plain || technical}
              </p>
            )}
            {href ? (
              <a
                href={href}
                className="mt-3 inline-block text-sm font-medium text-fred-primary underline"
              >
                More
              </a>
            ) : null}
          </div>,
          document.body
        )
      : null;

  return (
    <>
      {trigger}
      {panel}
    </>
  );
}

/**
 * A plain name with its tooltip trigger beside it, for table headers,
 * filters and dropdown labels: <Term term="track2">Single model (Track 2)</Term>.
 * Children default to the glossary label.
 */
export function Term({
  term,
  children,
  href,
}: {
  term: GlossaryKey;
  children?: ReactNode;
  href?: string;
}) {
  return (
    <span className="inline-flex items-center gap-1">
      <span>{children ?? GLOSSARY[term].label}</span>
      <InfoTooltip term={term} href={href} />
    </span>
  );
}
