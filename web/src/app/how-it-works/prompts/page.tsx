// Pythia / Copyright (c) 2025 Kevin Wyjad

import { extractAllPrompts, listPromptVersions } from "../../../lib/prompt_extractor";
import AiPromptsSection from "../_components/AiPromptsSection";
import SystemPageHeader from "../_components/SystemPageHeader";

export const dynamic = "force-dynamic";

export const metadata = {
  title: "AI prompts",
};

/** Every prompt Fred sends to an AI model, current and archived. Archived
 *  sets are fetched from /how-it-works/prompts/[version] when picked. */
export default async function PromptsPage() {
  const [prompts, versions] = await Promise.all([extractAllPrompts(), listPromptVersions()]);
  return (
    <div className="mx-auto max-w-[1240px] space-y-6">
      <SystemPageHeader
        title="AI prompts"
        intro="The exact instructions Fred gives its AI models at each step: Web search, Horizon scan, Regime Change, Forecast (SPD) and Scenario writing, with earlier versions."
      />
      <AiPromptsSection currentPrompts={prompts} versions={versions} />
    </div>
  );
}
