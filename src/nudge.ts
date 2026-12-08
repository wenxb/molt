import { formatOccurredRange, formatTokens } from "./tokens.ts";
import type {
  AgentMessage,
  CandidateRange,
  DistillationCandidate,
  MoltConfig,
  NudgeDecision,
} from "./types.ts";

function formatCandidateLine(c: CandidateRange): string {
  const parts: string[] = [];
  if (c.breakdown.toolPct > 0) parts.push(`${c.breakdown.toolPct}% tool`);
  if (c.breakdown.codePct > 0) parts.push(`${c.breakdown.codePct}% code`);
  if (c.breakdown.textPct > 0 || parts.length === 0) {
    parts.push(`${c.breakdown.textPct}% text`);
  }
  const timePart =
    c.occurredStart > 0
      ? ` [${formatOccurredRange(c.occurredStart, c.occurredEnd)}]`
      : "";
  return `- ${c.startRef}..${c.endRef} (~${formatTokens(c.tokens)} tok, ${c.messageCount} msgs: ${parts.join(", ")})${timePart}`;
}

function formatDistillationLine(d: DistillationCandidate): string {
  const sourceTier = d.targetTier - 1;
  return `- ${d.startBlockId}..${d.endBlockId} -> Tier ${d.targetTier} (~${formatTokens(d.sourceTokens)} tok across ${d.blocks.length} Tier ${sourceTier} blocks)`;
}

/**
 * Render transient `<molt-nudge>` text.
 * STRICT PAPER §4.5(ii) RULE: NEVER include context window utilization percentage (`%` of window)!
 * Composition shares of candidate ranges (e.g. "89% tool, 7% code") ARE included per §4.5(v).
 */
export function renderNudgeText(
  decision: NudgeDecision,
  config: MoltConfig
): string {
  const b = decision.breakdown;
  const lines: string[] = ["<molt-nudge>"];

  // Composition line (ZERO window %!)
  lines.push(
    `Context: ${formatTokens(b.toolTokens)} tool | ${formatTokens(b.codeTokens)} code | ${formatTokens(b.summaryTokens)} summaries | ${formatTokens(b.textTokens)} text (+${formatTokens(decision.growthSinceRef)} since last fold)`
  );

  if (decision.mode === "emergency") {
    lines.push(
      "Note: Context is very close to the model limit; folding older settled work now helps prevent overflow errors."
    );
  } else if (decision.mode === "pressure") {
    lines.push(
      "Note: Context has grown large; folding settled older history is worthwhile if clean boundaries exist."
    );
  } else if (decision.mode === "stall") {
    lines.push(
      "Note: Earlier raw history folding harvested little space; distilling older summary blocks below will free additional room."
    );
  }

  lines.push("");
  lines.push(config.prompts.compressPhilosophy);

  const includeT1 = decision.t1Candidates.length > 0;
  const allDistill = [
    ...decision.distillationCandidates,
    ...decision.piggybackDistillation,
  ];
  const includeT2 = allDistill.some((d) => d.targetTier === 2);
  const includeT3 = allDistill.some((d) => d.targetTier === 3);

  if (includeT1) {
    lines.push("");
    lines.push("[FOLDABLE RANGES (Tier 1)]");
    for (const c of decision.t1Candidates) {
      lines.push(formatCandidateLine(c));
    }
  }

  if (decision.piggybackDistillation.length > 0) {
    lines.push("");
    lines.push(
      "[DISTILLATION TARGETS — piggyback in the SAME compress call for zero extra cache cost]"
    );
    for (const d of decision.piggybackDistillation) {
      lines.push(formatDistillationLine(d));
    }
  }

  if (decision.distillationCandidates.length > 0) {
    lines.push("");
    lines.push("[DISTILLATION TARGETS]");
    for (const d of decision.distillationCandidates) {
      lines.push(formatDistillationLine(d));
    }
  }

  if (includeT1) {
    lines.push("");
    lines.push(config.prompts.tier1Rules);
  }
  if (includeT2) {
    lines.push("");
    lines.push(config.prompts.tier2DistillRules);
  }
  if (includeT3) {
    lines.push("");
    lines.push(config.prompts.tier3CondenseRules);
  }

  lines.push("");
  lines.push(
    'If folding, call compress standalone using line-form sections ("mXXXX..mYYYY [topic]", "bN..bM [topic]", or "bN [topic]" followed by summary text). If no range is settled, skip compress and continue normally.'
  );
  lines.push("</molt-nudge>");

  return lines.join("\n");
}

/**
 * Create a brand-new transient Nudge AgentMessage (no `ZYt` Symbol).
 * omp's `emitContext` automatically marks it `perCallContext = true`, causing native
 * Anthropic `ks()` to place its `cache_control` breakpoint on `messages[N-2]`.
 */
export function buildTransientNudgeMessage(
  decision: NudgeDecision,
  config: MoltConfig,
  nowMs = Date.now()
): AgentMessage {
  return {
    role: "user",
    attribution: "agent",
    synthetic: true,
    timestamp: nowMs,
    content: [{ type: "text", text: renderNudgeText(decision, config) }],
  };
}
