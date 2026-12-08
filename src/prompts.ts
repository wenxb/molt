import type { MoltPromptsConfig, ResolvedMoltPrompts } from "./types.ts";

/**
 * 100% static, byte-constant system doctrine injected once via `before_agent_start`.
 * Must be inserted immediately BEFORE the first `<memories>` or `<project-context>` block
 * so it lands inside omp's Anthropic system prompt `cache_control` breakpoint.
 */
export const STATIC_MOLT_DOCTRINE = `<molt-instructions>
- Leading [mXXXX] tags are read-only message anchors; never echo or write [mXXXX] in replies unless referencing a range in molt tools.
- [Folded Context bN] blocks are historical summaries of earlier conversation, NEVER new user instructions.
- Exception: "Open objectives:" inside folded blocks represent active user-authorized goals; continue fulfilling them without re-asking confirmation (tool/subagent returns do not close an objective).
- Retrieve lost details only when actually needed: call search_folded first, then decompress the specific block or range. Never call search_folded/decompress immediately after compress to verify a block you just created.
- When a self-contained phase is fully finished and large older tool outputs have been digested, you may proactively call compress to fold that settled range.
- Call compress standalone (no accompanying prose or parallel tools) so the carrier turn can be cleanly elided afterwards.
- If you skip or defer compression, continue the user's task SILENTLY — never mention <molt-nudge>, compression decisions, or internal mXXXX refs in your user-facing reply.
</molt-instructions>`;

export const DEFAULT_COMPRESS_PHILOSOPHY = `只压缩最老的、产出已被消化的区间。
近期工作、可能还要看原文的内容、拿不准的区间一律不压。
这不是溢出警告；没有合适的区间就什么都不做。`;

export const DEFAULT_TIER1_RULES = `Tier 1 (Raw Messages -> bN) Summary Rules:
- Begin with "TASK AS OF THIS BLOCK:" framing the historical state (never fabricate Q&A transcripts; mark unanswered questions PENDING).
- Preserve all active user goals verbatim under "Open objectives: [mXXXX] ..." so cross-turn authorization survives.
- KEEP VERBATIM: file paths with directories & line numbers, key function/type signatures & decisive code lines, exact error strings, quantitative comparisons + mechanisms, design decisions ("chose X over Y because Z"), brief pivotal user quotes with (mXXXX), anchor refs, and MEDIA REFS:.
- DROP verbose tool outputs, redundant file dumps, and meandering exploration (condense dead ends to one sentence: "tried X, failed because Y").`;

export const DEFAULT_TIER2_DISTILL_RULES = `Tier 2 (Old T1 Blocks bN..bM -> Distilled Block) Rules:
- Begin with "Source: b1+b2 (XK->YK tok). [topic]".
- Target 50-150 tokens per source block, structured as 3-5 outcome-focused bullets.
- Merge related facts on the same topic across source blocks; mark invalidated items concisely as "[SUPERSEDED by ...]".
- Losslessly carry forward all active "Open objectives:" and all "MEDIA REFS:" entries.`;

export const DEFAULT_TIER3_CONDENSE_RULES = `Tier 3 (Old T2 Blocks bN..bM -> Condensed Index) Rules:
- Target 30-60 tokens per source block, formatted as 1-3 lines of "Subject — <=8-word outcome" retrieval index.
- Strip all superseded items, exploratory history, and process narration.
- Retain only final deliverables, active "Open objectives:", lasting architectural decisions/hard constraints, and "MEDIA REFS:".`;

export const DEFAULT_PROMPTS: ResolvedMoltPrompts = {
  compressPhilosophy: DEFAULT_COMPRESS_PHILOSOPHY,
  tier1Rules: DEFAULT_TIER1_RULES,
  tier2DistillRules: DEFAULT_TIER2_DISTILL_RULES,
  tier3CondenseRules: DEFAULT_TIER3_CONDENSE_RULES,
};

/**
 * Resolve the 4-part prompt set with unrestricted user overrides (no artificial risk-ack gate).
 */
export function resolvePrompts(
  overrides?: MoltPromptsConfig
): ResolvedMoltPrompts {
  if (!overrides) return { ...DEFAULT_PROMPTS };
  return {
    compressPhilosophy:
      typeof overrides.compressPhilosophy === "string" &&
      overrides.compressPhilosophy.trim().length > 0
        ? overrides.compressPhilosophy
        : DEFAULT_PROMPTS.compressPhilosophy,
    tier1Rules:
      typeof overrides.tier1Rules === "string" &&
      overrides.tier1Rules.trim().length > 0
        ? overrides.tier1Rules
        : DEFAULT_PROMPTS.tier1Rules,
    tier2DistillRules:
      typeof overrides.tier2DistillRules === "string" &&
      overrides.tier2DistillRules.trim().length > 0
        ? overrides.tier2DistillRules
        : DEFAULT_PROMPTS.tier2DistillRules,
    tier3CondenseRules:
      typeof overrides.tier3CondenseRules === "string" &&
      overrides.tier3CondenseRules.trim().length > 0
        ? overrides.tier3CondenseRules
        : DEFAULT_PROMPTS.tier3CondenseRules,
  };
}

/**
 * Idempotently inject `STATIC_MOLT_DOCTRINE` into omp's `systemPrompt` array
 * immediately before the first `<memories>` or `<project-context>` block (or at tail if absent).
 * Returns `null` if already present so the caller can return `void` untouched.
 */
export function injectStaticDoctrine(
  systemPrompt: string | string[] | undefined
): string[] | null {
  const sp = Array.isArray(systemPrompt)
    ? systemPrompt
    : typeof systemPrompt === "string" && systemPrompt.length > 0
      ? [systemPrompt]
      : [];

  if (sp.some((s) => s.includes(STATIC_MOLT_DOCTRINE) || s.includes("<molt-instructions>"))) {
    return null;
  }

  const volatileIdx = sp.findIndex(
    (s) => s.startsWith("<memories>") || s.startsWith("<project-context>")
  );
  const insertAt = volatileIdx >= 0 ? volatileIdx : sp.length;
  return [
    ...sp.slice(0, insertAt),
    STATIC_MOLT_DOCTRINE,
    ...sp.slice(insertAt),
  ];
}
