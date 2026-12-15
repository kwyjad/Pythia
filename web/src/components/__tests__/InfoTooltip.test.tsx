import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import InfoTooltip, { InsideInteractive, Term } from "../InfoTooltip";
import { GLOSSARY } from "../../lib/public_names";

describe("InfoTooltip", () => {
  it("text mode keeps working and renders one paragraph", () => {
    render(<InfoTooltip text="Plain help text." />);
    const trigger = screen.getByRole("button", { name: "What is this?" });
    expect(trigger.tagName).toBe("BUTTON");
    fireEvent.click(trigger);
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("Plain help text.");
    expect(tip).not.toHaveTextContent("In plain words");
    expect(trigger).toHaveAttribute("aria-describedby", tip.id);
  });

  it("term mode shows plain and technical parts", () => {
    render(<InfoTooltip term="track2" />);
    const trigger = screen.getByRole("button", { name: `What is ${GLOSSARY.track2.label}?` });
    fireEvent.click(trigger);
    const tip = screen.getByRole("tooltip");
    expect(tip).toHaveTextContent("In plain words");
    expect(tip).toHaveTextContent(GLOSSARY.track2.plain);
    expect(tip).toHaveTextContent("Technical");
    expect(tip).toHaveTextContent(GLOSSARY.track2.technical);
  });

  it("opens on keyboard focus and closes on Escape", () => {
    render(<InfoTooltip term="brier" href="/how-it-works#scores" />);
    const trigger = screen.getByRole("button", { name: /What is Error/ });
    fireEvent.focus(trigger);
    expect(screen.getByRole("tooltip")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "More" })).toHaveAttribute("href", "/how-it-works#scores");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("closes on an outside click", () => {
    render(
      <div>
        <InfoTooltip text="x" />
        <p>outside</p>
      </div>
    );
    fireEvent.click(screen.getByRole("button", { name: "What is this?" }));
    expect(screen.getByRole("tooltip")).toBeInTheDocument();
    fireEvent.mouseDown(screen.getByText("outside"));
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("does not nest a button inside an interactive container", () => {
    render(
      <button type="button">
        <InsideInteractive>
          Header <InfoTooltip text="nested" />
        </InsideInteractive>
      </button>
    );
    const trigger = screen.getByRole("button", { name: "What is this?" });
    expect(trigger.tagName).toBe("SPAN");
    fireEvent.keyDown(trigger, { key: "Enter" });
    expect(screen.getByRole("tooltip")).toHaveTextContent("nested");
  });

  it("Term renders the label beside a trigger", () => {
    render(<Term term="track2">Single model (Track 2)</Term>);
    expect(screen.getByText("Single model (Track 2)")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "What is Single model (Track 2)?" })
    ).toBeInTheDocument();
  });
});
