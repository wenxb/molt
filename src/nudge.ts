import { computeEffectiveThresholds } from "./config.ts";
import { cloneWithoutSymbols } from "./state.ts";
import {
  estimateMessageTokens,
  estimateTextTokens,
  formatOccurredRange,
  formatTokens,
} from "./tokens.ts";
import type {
  AgentMessage,
  CandidateRange,
  ContentBlock,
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
  } else if (
    decision.mode === "normal" &&
    (decision.deferredNudgeCount ?? 0) >= 2 &&
    decision.t1TotalTokens >=
      2 * computeEffectiveThresholds(config, decision.contextWindow).effectiveT1Threshold
  ) {
    lines.push(
      `Note: Substantial settled history (~${formatTokens(decision.t1TotalTokens)} tok) has accumulated across ${decision.deferredNudgeCount} deferred nudges; call compress standalone on the oldest settled range(s) now before starting the next step.`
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
    'If folding, call compress standalone using line-form sections ("mXXXX..mYYYY [topic]", "bN..bM [topic]", or "bN [topic]" followed by summary text). Otherwise continue the task without narrating compression.'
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

/**
 * F3 Part 2: Inject a transient `<molt-nudge>` into `messages`.
 * - For `openai-completions` when the last non-excluded outbound message is a `toolResult`
 *   (mid-tool-loop): do NOT append a new `role: "user"` message (which causes DeepSeek's server-side
 *   Jinja template to strip preceding `assistant.reasoning_content` and wipe out the current turn's
 *   KV cache!). Instead, replace that trailing `toolResult` with a symbol-stripped shallow clone
 *   (`perCallContext = true`, never mutating the original object or `.jsonl`) with
 *   `{ type: "text", text: "\n\n" + nudgeText }` appended to its cloned `content` array.
 * - For `anthropic-messages`, `openai-responses`, or non-`toolResult` tails: append a standalone
 *   transient `role: "user"` message so Anthropic places its `cache_control` breakpoint on `N-2`.
 */
export function injectTransientNudge(params: {
  messages: AgentMessage[];
  decision: NudgeDecision;
  config: MoltConfig;
  api?: string;
  nowMs?: number;
}): { inlined: boolean; transientNudgeTokens: number } {
  const { messages, decision, config, api, nowMs = Date.now() } = params;

  if (api === "openai-completions") {
    let lastIdx = -1;
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i]!.excludeFromContext !== true) {
        lastIdx = i;
        break;
      }
    }
    if (lastIdx >= 0 && messages[lastIdx]!.role === "toolResult") {
      const orig = messages[lastIdx]!;
      const nudgeText = renderNudgeText(decision, config);
      const suffixText = `\n\n${nudgeText}`;
      const cloned = cloneWithoutSymbols(orig);
      let nextContent: ContentBlock[];
      if (Array.isArray(orig.content)) {
        nextContent = [...orig.content, { type: "text", text: suffixText }];
      } else if (typeof orig.content === "string") {
        nextContent = [
          { type: "text", text: orig.content },
          { type: "text", text: suffixText },
        ];
      } else {
        nextContent = [{ type: "text", text: nudgeText }];
      }
      cloned.content = nextContent;
      messages[lastIdx] = cloned;
      return {
        inlined: true,
        transientNudgeTokens: estimateTextTokens(suffixText),
      };
    }
  }

  const nudgeMsg = buildTransientNudgeMessage(decision, config, nowMs);
  messages.push(nudgeMsg);
  return {
    inlined: false,
    transientNudgeTokens: estimateMessageTokens(nudgeMsg),
  };
}
