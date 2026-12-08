import { extractBranchNodes, parseRefNumber } from "../branch-align.ts";
import type { CacheLedger } from "../cache-ledger.ts";
import { computeEffectiveThresholds } from "../config.ts";
import {
  type EconomicsEngine,
  extractPricingMultipliers,
} from "../economics.ts";
import {
  embedMediaRefsInSummary,
  extractFoldedImages,
  extractMediaRefsFromMessages,
  extractPersistentRefsFromText,
  mergeMediaRefs,
} from "../media.ts";
import {
  MOLT_CUSTOM_TYPE,
  buildBlockSpanMap,
  buildToolTurnGroups,
  computeProtectionZone,
  formatBlockId,
  getElidedCarrierNodeIndices,
  isRangeBlockedByFailureGuard,
  replayBranchState,
  resolveSafeFoldRange,
} from "../state.ts";
import {
  estimateMessageTokens,
  estimateTextTokens,
  formatTokens,
} from "../tokens.ts";
import type {
  BlockTier,
  ExtensionAPI,
  ExtensionContext,
  FoldBlockRecord,
  FoldedImageRef,
  LiveFoldBlock,
  MoltConfig,
  MoltEntryData,
  RewriteRecord,
  ToolDefinition,
  ToolExecuteResult,
} from "../types.ts";

export const MAX_SUMMARY_CHARS = 20_000;
export const MIN_SINGLE_SUMMARY_CHARS = 50;
export const MIN_BATCH_ITEM_CHARS = 20;
export const MIN_BATCH_TOTAL_CHARS = 50;

export interface ParsedCompressSection {
  rawHeader: string;
  kind: "range_m" | "range_b" | "single_b" | "invalid_mixed";
  startToken: string;
  endToken: string;
  topic?: string;
  summary: string;
}

const RANGE_HEADER_RE =
  /^(?:##?\s*)?(?:\[)?(m\d+|b\d+)\.\.(m\d+|b\d+)(?:\])?(?:\s+(.*))?$/i;
const SINGLE_B_FIRST_LINE_RE =
  /^(?:##?\s*)?(?:rewrite\s+)?(?:\[)?(b\d+)(?:\])?(?:\s+(.*))?$/i;
const SINGLE_B_SUBSEQUENT_RE =
  /^(?:(##?\s*)|(rewrite\s+))?(?:\[)?(b\d+)(?:\])?(?:\s+(.*))?$/i;
const SENTENCE_END_RE = /[.!?。！？]$/;

function parseSubsequentSingleBHeader(
  trimmed: string
): { bid: string; topic?: string } | null {
  const m = SINGLE_B_SUBSEQUENT_RE.exec(trimmed);
  if (!m) return null;
  const hasExplicitPrefix = Boolean(m[1] || m[2]);
  const bid = m[3]!.toLowerCase();
  const rest = m[4]?.trim() ?? "";

  // Bare `bN` or explicit `rewrite bN ...` / `## bN ...`
  if (!rest || hasExplicitPrefix) {
    return { bid, topic: normalizeTopic(rest) };
  }
  // Bracketed topic `bN [topic]`
  if (rest.startsWith("[") && rest.endsWith("]") && rest.indexOf("]") === rest.length - 1) {
    return { bid, topic: normalizeTopic(rest) };
  }
  // Short non-sentence topic after blank line/divider (e.g. `b1 topic-v1`, `b2 Auth update`)
  // Avoids splitting prose sentences like "b1 was discussed in passing here."
  if (rest.length <= 60 && !SENTENCE_END_RE.test(rest)) {
    return { bid, topic: normalizeTopic(rest) };
  }
  return null;
}

function normalizeTopic(raw: string | undefined): string | undefined {
  if (!raw) return undefined;
  let cleaned = raw.trim();
  if (cleaned.startsWith("[") && cleaned.endsWith("]")) {
    cleaned = cleaned.slice(1, -1).trim();
  }
  if (cleaned.startsWith(":") || cleaned.startsWith("-")) {
    cleaned = cleaned.slice(1).trim();
  }
  return cleaned.length > 0 ? cleaned : undefined;
}

function classifyRangeTokens(
  startToken: string,
  endToken: string
): "range_m" | "range_b" | "invalid_mixed" {
  const s = startToken.toLowerCase();
  const e = endToken.toLowerCase();
  if (s.startsWith("m") && e.startsWith("m")) return "range_m";
  if (s.startsWith("b") && e.startsWith("b")) return "range_b";
  return "invalid_mixed";
}

function tryParseJsonSections(raw: string): ParsedCompressSection[] | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }

  let items: unknown[] | null = null;
  if (Array.isArray(parsed)) {
    items = parsed;
  } else if (parsed && typeof parsed === "object") {
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj.sections)) items = obj.sections;
    else if (Array.isArray(obj.blocks)) items = obj.blocks;
    else if (
      typeof obj.target === "string" ||
      typeof obj.range === "string" ||
      typeof obj.blockId === "string" ||
      (typeof obj.start === "string" && typeof obj.end === "string")
    ) {
      items = [obj];
    }
  }
  if (!items) return null;

  const sections: ParsedCompressSection[] = [];
  for (const item of items) {
    if (!item || typeof item !== "object") return null;
    const rec = item as Record<string, unknown>;
    const summary = typeof rec.summary === "string" ? rec.summary.trim() : "";
    const topic =
      typeof rec.topic === "string" ? normalizeTopic(rec.topic) : undefined;
    let target =
      typeof rec.target === "string"
        ? rec.target.trim()
        : typeof rec.range === "string"
          ? rec.range.trim()
          : typeof rec.blockId === "string"
            ? rec.blockId.trim()
            : typeof rec.start === "string" && typeof rec.end === "string"
              ? `${rec.start.trim()}..${rec.end.trim()}`
              : "";
    if (!target) return null;

    const rm = RANGE_HEADER_RE.exec(target);
    if (rm) {
      const startToken = rm[1]!.toLowerCase();
      const endToken = rm[2]!.toLowerCase();
      sections.push({
        rawHeader: target,
        kind: classifyRangeTokens(startToken, endToken),
        startToken,
        endToken,
        topic: topic ?? normalizeTopic(rm[3]),
        summary,
      });
      continue;
    }

    const sm = SINGLE_B_FIRST_LINE_RE.exec(target);
    if (sm) {
      const bid = sm[1]!.toLowerCase();
      sections.push({
        rawHeader: target,
        kind: "single_b",
        startToken: bid,
        endToken: bid,
        topic: topic ?? normalizeTopic(sm[2]),
        summary,
      });
      continue;
    }

    return null;
  }

  return sections.length > 0 ? sections : null;
}

/**
 * Parse `compress({ content })` input supporting both line-form sections and JSON fallback.
 */
export function parseCompressContent(content: string): {
  sections: ParsedCompressSection[];
  error?: string;
} {
  if (typeof content !== "string" || content.trim().length === 0) {
    return { sections: [], error: "compress content must be a non-empty string." };
  }

  const jsonSections = tryParseJsonSections(content);
  if (jsonSections) {
    return { sections: jsonSections };
  }

  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const sections: ParsedCompressSection[] = [];
  let current: {
    rawHeader: string;
    kind: ParsedCompressSection["kind"];
    startToken: string;
    endToken: string;
    topic?: string;
    bodyLines: string[];
  } | null = null;

  let prevLineBlankOrDivider = true;

  const flush = (): void => {
    if (!current) return;
    sections.push({
      rawHeader: current.rawHeader,
      kind: current.kind,
      startToken: current.startToken,
      endToken: current.endToken,
      topic: current.topic,
      summary: current.bodyLines.join("\n").trim(),
    });
    current = null;
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (trimmed === "" || trimmed === "---") {
      if (current && trimmed === "") {
        current.bodyLines.push("");
      }
      prevLineBlankOrDivider = true;
      continue;
    }

    // Check unambiguous range header (mXXXX..mYYYY or bN..bM or mixed)
    const rangeMatch = RANGE_HEADER_RE.exec(trimmed);
    if (rangeMatch) {
      flush();
      const startToken = rangeMatch[1]!.toLowerCase();
      const endToken = rangeMatch[2]!.toLowerCase();
      current = {
        rawHeader: trimmed,
        kind: classifyRangeTokens(startToken, endToken),
        startToken,
        endToken,
        topic: normalizeTopic(rangeMatch[3]),
        bodyLines: [],
      };
      prevLineBlankOrDivider = false;
      continue;
    }

    // Check single-block rewrite header (bN [topic] or rewrite bN [topic])
    if (current === null) {
      const firstMatch = SINGLE_B_FIRST_LINE_RE.exec(trimmed);
      if (firstMatch) {
        const bid = firstMatch[1]!.toLowerCase();
        current = {
          rawHeader: trimmed,
          kind: "single_b",
          startToken: bid,
          endToken: bid,
          topic: normalizeTopic(firstMatch[2]),
          bodyLines: [],
        };
        prevLineBlankOrDivider = false;
        continue;
      }
      return {
        sections: [],
        error: `Invalid header line "${trimmed.slice(0, 80)}". Expected "mXXXX..mYYYY [topic]", "bN..bM [topic]", or "bN [topic]".`,
      };
    }

    if (prevLineBlankOrDivider) {
      const subMatch = parseSubsequentSingleBHeader(trimmed);
      if (subMatch) {
        flush();
        current = {
          rawHeader: trimmed,
          kind: "single_b",
          startToken: subMatch.bid,
          endToken: subMatch.bid,
          topic: subMatch.topic,
          bodyLines: [],
        };
        prevLineBlankOrDivider = false;
        continue;
      }
    }

    current.bodyLines.push(rawLine);
    prevLineBlankOrDivider = false;
  }

  flush();

  if (sections.length === 0) {
    return {
      sections: [],
      error:
        'No valid compress sections found. Expected headers like "m0002..m0020 [topic]", "b1..b5 [topic]", or "b1 [topic]".',
    };
  }

  return { sections };
}

export interface CompressToolDeps {
  pi: ExtensionAPI;
  getConfig: (ctx: ExtensionContext) => MoltConfig;
  economics: EconomicsEngine;
  cacheLedger: CacheLedger;
  onStateMutated: (ctx: ExtensionContext) => void;
}

function errorResult(message: string): ToolExecuteResult {
  return {
    content: [{ type: "text", text: `[compress rejected] ${message}` }],
    isError: true,
  };
}

export function createCompressTool(deps: CompressToolDeps): ToolDefinition {
  const { Type } = deps.pi.typebox;

  return {
    name: "compress",
    label: "Compress Context",
    description:
      'Fold older settled message ranges (mXXXX..mYYYY), distill older blocks (bN..bM), or rewrite an active block in-place (bN). Supply line-form sections ("m0002..m0025 [topic]\\n<summary>") or a JSON array. Call standalone without accompanying prose or parallel tool calls.',
    parameters: Type.Object({
      content: Type.String({
        description:
          'One or more fold/distill/rewrite sections in line-form ("mXXXX..mYYYY [topic]", "bN..bM [topic]", or "bN [topic]" followed by summary text).',
      }),
    }),
    execute(toolCallId, params, _signal, _onUpdate, ctx): ToolExecuteResult {
      const rawContent =
        typeof params.content === "string" ? params.content : "";
      const config = deps.getConfig(ctx);
      const branch = ctx.sessionManager.getBranch();
      const { postResetBranch, activeNodes } = extractBranchNodes(branch);
      const branchState = replayBranchState(
        postResetBranch,
        activeNodes,
        config
      );

      if (!branchState.enabled) {
        return errorResult("molt is currently disabled on this branch (/molt toggle to re-enable).");
      }

      // Parse sections
      const parsed = parseCompressContent(rawContent);
      if (parsed.error || parsed.sections.length === 0) {
        deps.economics.onCompressRejected([]);
        return errorResult(parsed.error ?? "Empty compress payload.");
      }

      const sections = parsed.sections;
      const rangeKeysForFailureTracking = sections.map((s) =>
        s.kind === "single_b"
          ? s.startToken
          : `${s.startToken}..${s.endToken}`
      );

      const fail = (msg: string): ToolExecuteResult => {
        deps.economics.onCompressRejected(rangeKeysForFailureTracking);
        return errorResult(msg);
      };

      // Optional gating: requireNudge (20-turn credit window; successful fold does not consume credit)
      if (config.requireNudge && !deps.economics.hasActiveNudgeCredit()) {
        return fail(
          "requireNudge is enabled and no recent molt nudge credit is active."
        );
      }

      // Check summary lengths (#5894 batch total validation)
      let totalSummaryChars = 0;
      for (const sec of sections) {
        if (sec.kind === "invalid_mixed") {
          return fail(
            `Mixed endpoints are not allowed: "${sec.rawHeader}". Use either mXXXX..mYYYY or bN..bM.`
          );
        }
        if (sec.summary.length > MAX_SUMMARY_CHARS) {
          return fail(
            `Summary for "${sec.rawHeader}" exceeds maximum length (${MAX_SUMMARY_CHARS} chars).`
          );
        }
        if (sections.length === 1 && sec.summary.length < MIN_SINGLE_SUMMARY_CHARS) {
          return fail(
            `Summary for "${sec.rawHeader}" is too short (${sec.summary.length} chars; minimum ${MIN_SINGLE_SUMMARY_CHARS}).`
          );
        }
        if (sections.length > 1 && sec.summary.length < MIN_BATCH_ITEM_CHARS) {
          return fail(
            `Summary for "${sec.rawHeader}" in batch is too short (${sec.summary.length} chars; minimum ${MIN_BATCH_ITEM_CHARS} per section).`
          );
        }
        totalSummaryChars += sec.summary.length;
      }
      if (totalSummaryChars < MIN_BATCH_TOTAL_CHARS) {
        return fail(
          `Combined summary length (${totalSummaryChars} chars) is below minimum ${MIN_BATCH_TOTAL_CHARS} chars.`
        );
      }

      // Duplicate-range failure guard
      for (const rk of rangeKeysForFailureTracking) {
        if (isRangeBlockedByFailureGuard(deps.economics.circuitBreaker, rk)) {
          return fail(
            `Range "${rk}" has already failed twice recently and is temporarily blocked by the failure guard.`
          );
        }
      }

      const thresholds = computeEffectiveThresholds(
        config,
        ctx.model?.contextWindow
      );
      const protection = computeProtectionZone(
        activeNodes,
        branchState,
        config,
        thresholds.effectivePreserveRecentTokens
      );
      const { spanByBlockId, blockByNodeIndex } = buildBlockSpanMap(
        activeNodes,
        branchState.activeBlocks
      );
      const { resultByCallId } = buildToolTurnGroups(activeNodes);
      const elidedIndices = getElidedCarrierNodeIndices(
        activeNodes,
        branchState.consumedCompressCallIds,
        resultByCallId
      );

      // Map ref -> index in activeNodes
      const activeIdxByRef = new Map<string, number>();
      for (let i = 0; i < activeNodes.length; i++) {
        activeIdxByRef.set(activeNodes[i]!.ref.toLowerCase(), i);
      }

      // Map active blocks by ID and timeline position
      const activeBlockPosById = new Map<string, number>();
      const activeBlockById = new Map<string, LiveFoldBlock>();
      for (let i = 0; i < branchState.activeBlocks.length; i++) {
        const b = branchState.activeBlocks[i]!;
        activeBlockPosById.set(b.blockId.toLowerCase(), i);
        activeBlockById.set(b.blockId.toLowerCase(), b);
      }

      interface PlannedNewBlock {
        tier: BlockTier;
        startIdx: number;
        endIdx: number;
        directEntryIds: string[];
        directBlockIds: string[];
        effectiveEntryIds: string[];
        compressedTokens: number;
        sourceTokens: number;
        mediaRefs: string[];
        mediaImages: FoldedImageRef[];
        topic?: string;
        rawSummary: string;
        occurredStart: number;
        occurredEnd: number;
      }

      interface PlannedRewrite {
        block: LiveFoldBlock;
        record: RewriteRecord;
        oldSummaryTokens: number;
      }

      const plannedBlocks: PlannedNewBlock[] = [];
      const plannedRewrites: PlannedRewrite[] = [];
      const rewrittenBlockIds = new Set<string>();
      const distilledBlockIds = new Set<string>();

      const planRewrite = (
        targetBlock: LiveFoldBlock,
        rawSummary: string,
        topicOverride: string | undefined
      ): string | null => {
        if (rewrittenBlockIds.has(targetBlock.blockId)) {
          return `Block ${targetBlock.blockId} cannot be rewritten twice in the same batch.`;
        }
        if (distilledBlockIds.has(targetBlock.blockId)) {
          return `Block ${targetBlock.blockId} cannot be both rewritten and distilled in the same batch.`;
        }

        const mergedMedia = mergeMediaRefs(
          targetBlock.mediaRefs,
          extractPersistentRefsFromText(rawSummary)
        );
        const finalSummary = embedMediaRefsInSummary(
          rawSummary,
          mergedMedia,
          targetBlock.mediaImages
        );
        const nextTopic =
          topicOverride !== undefined ? topicOverride : targetBlock.topic;

        if (
          finalSummary === targetBlock.summary &&
          nextTopic === targetBlock.topic
        ) {
          return `Rewrite of ${targetBlock.blockId} has identical summary and topic (no-op).`;
        }

        const newSummaryTokens = estimateTextTokens(finalSummary);
        // V2-H2: allow post-decompress additions as long as still smaller than original compressedTokens
        if (newSummaryTokens >= targetBlock.compressedTokens) {
          return `Rewrite summary for ${targetBlock.blockId} (${newSummaryTokens} tok) must remain smaller than original raw tokens (${targetBlock.compressedTokens} tok).`;
        }

        rewrittenBlockIds.add(targetBlock.blockId);
        plannedRewrites.push({
          block: targetBlock,
          oldSummaryTokens: targetBlock.summaryTokens,
          record: {
            blockId: targetBlock.blockId,
            summary: finalSummary,
            topic: nextTopic,
            summaryTokens: newSummaryTokens,
            mediaRefs: mergedMedia,
          },
        });
        return null;
      };

      for (const sec of sections) {
        // Optional requireRecommendation check (exempt rewrites)
        if (config.requireRecommendation && sec.kind !== "single_b") {
          const recs = deps.economics.lastRecommendedRanges;
          const matchesRec = recs.some((r) => {
            if (sec.kind === "range_m" && r.kind === "t1") {
              const rS = parseRefNumber(r.startRef);
              const rE = parseRefNumber(r.endRef);
              const sS = parseRefNumber(sec.startToken);
              const sE = parseRefNumber(sec.endToken);
              return (
                rS !== null &&
                rE !== null &&
                sS !== null &&
                sE !== null &&
                sS >= rS &&
                sE <= rE
              );
            }
            if (sec.kind === "range_b" && r.kind === "distill") {
              return (
                r.startRef.toLowerCase() === sec.startToken &&
                r.endRef.toLowerCase() === sec.endToken
              );
            }
            return false;
          });
          if (!matchesRec) {
            return fail(
              `requireRecommendation is enabled and "${sec.rawHeader}" is not within the latest recommended ranges.`
            );
          }
        }

        // --------------------------------------------------------------------
        // Case A: Single block in-place rewrite (`bN`)
        // --------------------------------------------------------------------
        if (sec.kind === "single_b") {
          const targetBlock = activeBlockById.get(sec.startToken);
          if (!targetBlock) {
            return fail(
              `Block "${sec.startToken}" does not exist or is not currently active.`
            );
          }
          const rwErr = planRewrite(targetBlock, sec.summary, sec.topic);
          if (rwErr) return fail(rwErr);
          continue;
        }

        // --------------------------------------------------------------------
        // Case B: Raw message range (`mXXXX..mYYYY`)
        // --------------------------------------------------------------------
        if (sec.kind === "range_m") {
          const origStart = activeIdxByRef.get(sec.startToken);
          const origEnd = activeIdxByRef.get(sec.endToken);
          if (origStart === undefined || origEnd === undefined) {
            return fail(
              `Reference out of active branch window: "${sec.startToken}..${sec.endToken}".`
            );
          }
          if (origStart > origEnd) {
            return fail(
              `Reversed message range: "${sec.startToken}..${sec.endToken}".`
            );
          }

          // Exact match of a single active block's startRef..endRef -> auto-convert to in-place rewrite!
          const exactActiveMatch = branchState.activeBlocks.find(
            (b) =>
              b.startRef.toLowerCase() === sec.startToken &&
              b.endRef.toLowerCase() === sec.endToken
          );
          if (exactActiveMatch) {
            const rwErr = planRewrite(exactActiveMatch, sec.summary, sec.topic);
            if (rwErr) return fail(rwErr);
            continue;
          }

          const validated = resolveSafeFoldRange(
            origStart,
            origEnd,
            activeNodes,
            branchState,
            protection.protectedEntryIds
          );
          if (!validated.ok) {
            return fail(
              `${sec.startToken}..${sec.endToken}: ${validated.error ?? "Invalid range."}`
            );
          }

          // Check if any existing active blocks are enclosed by this expanded range
          const enclosedBlocks: LiveFoldBlock[] = [];
          const enclosedEntrySet = new Set<string>();
          for (const b of branchState.activeBlocks) {
            const sp = spanByBlockId.get(b.blockId);
            if (
              sp &&
              sp.startIdx >= validated.startIdx &&
              sp.endIdx <= validated.endIdx
            ) {
              enclosedBlocks.push(b);
              for (const eid of b.effectiveEntryIds) {
                enclosedEntrySet.add(eid);
              }
            }
          }

          // Item 4: If partial cut into an active block expanded to exactly that single active block,
          // convert cleanly into an in-place rewrite instead of replacing/downgrading it!
          if (enclosedBlocks.length === 1) {
            const single = enclosedBlocks[0]!;
            const singleSpan = spanByBlockId.get(single.blockId);
            if (
              singleSpan &&
              singleSpan.startIdx === validated.startIdx &&
              singleSpan.endIdx === validated.endIdx
            ) {
              const rwErr = planRewrite(single, sec.summary, sec.topic);
              if (rwErr) return fail(rwErr);
              continue;
            }
          }

          // Item 4: Never silently downgrade enclosed higher-tier (Tier 2 / Tier 3) blocks into Tier 1!
          const higherTierEnclosed = enclosedBlocks.find((b) => b.tier > 1);
          if (higherTierEnclosed) {
            return fail(
              `Range "${sec.startToken}..${sec.endToken}" encloses higher-tier block ${higherTierEnclosed.blockId} (Tier ${higherTierEnclosed.tier}) and cannot downgrade it to Tier 1. Split raw ranges around ${higherTierEnclosed.blockId} or use block distillation (bN..bM).`
            );
          }

          for (const b of enclosedBlocks) {
            distilledBlockIds.add(b.blockId);
          }

          const sliceNodes = activeNodes.slice(
            validated.startIdx,
            validated.endIdx + 1
          );
          const effectiveEntryIds = sliceNodes.map((n) => n.entryId);

          const directNodes = [];
          for (let k = validated.startIdx; k <= validated.endIdx; k++) {
            if (elidedIndices.has(k)) continue;
            const n = activeNodes[k]!;
            if (!enclosedEntrySet.has(n.entryId)) {
              directNodes.push(n);
            }
          }
          const directEntryIds = directNodes.map((n) => n.entryId);
          const directBlockIds = enclosedBlocks.map((b) => b.blockId);

          const rawDirectTokens = directNodes.reduce(
            (acc, n) => acc + estimateMessageTokens(n.message),
            0
          );
          const enclosedCompressedTokens = enclosedBlocks.reduce(
            (acc, b) => acc + b.compressedTokens,
            0
          );
          const enclosedSummaryTokens = enclosedBlocks.reduce(
            (acc, b) => acc + b.summaryTokens,
            0
          );

          const compressedTokens = rawDirectTokens + enclosedCompressedTokens;
          const sourceTokens = rawDirectTokens + enclosedSummaryTokens;

          const extractedMedia = extractMediaRefsFromMessages(
            directNodes.map((n) => n.message)
          );
          const mediaRefs = mergeMediaRefs(
            ...enclosedBlocks.map((b) => b.mediaRefs),
            extractedMedia,
            extractPersistentRefsFromText(sec.summary)
          );

          const mediaImages: FoldedImageRef[] = [
            ...enclosedBlocks.flatMap((b) => b.mediaImages ?? []),
            ...extractFoldedImages(directNodes),
          ];

          let occurredStart = Number.POSITIVE_INFINITY;
          let occurredEnd = 0;
          for (const n of sliceNodes) {
            if (n.timestamp > 0) {
              if (n.timestamp < occurredStart) occurredStart = n.timestamp;
              if (n.timestamp > occurredEnd) occurredEnd = n.timestamp;
            }
          }
          if (!Number.isFinite(occurredStart)) occurredStart = 0;

          plannedBlocks.push({
            tier: 1,
            startIdx: validated.startIdx,
            endIdx: validated.endIdx,
            directEntryIds,
            directBlockIds,
            effectiveEntryIds,
            compressedTokens,
            sourceTokens,
            mediaRefs,
            mediaImages,
            topic: sec.topic,
            rawSummary: sec.summary,
            occurredStart,
            occurredEnd,
          });
          continue;
        }

        // --------------------------------------------------------------------
        // Case C: Block distillation range (`bN..bM` — V2-H1 continuity + timeline order)
        // --------------------------------------------------------------------
        if (sec.kind === "range_b") {
          const posStart = activeBlockPosById.get(sec.startToken);
          const posEnd = activeBlockPosById.get(sec.endToken);
          if (posStart === undefined || posEnd === undefined) {
            return fail(
              `Block range "${sec.startToken}..${sec.endToken}" references a nonexistent or inactive/retired block.`
            );
          }
          if (posStart > posEnd) {
            return fail(
              `Block range "${sec.startToken}..${sec.endToken}" is reversed in branch timeline order (actual order is ${sec.endToken}..${sec.startToken}).`
            );
          }
          if (posStart === posEnd) {
            return fail(
              `Use single "${sec.startToken}" (not "${sec.startToken}..${sec.endToken}") to rewrite a single block.`
            );
          }

          const rawSlice = branchState.activeBlocks.slice(posStart, posEnd + 1);
          const minTier = Math.min(...rawSlice.map((b) => b.tier));
          if (minTier >= 3) {
            return fail(
              `Blocks in "${sec.startToken}..${sec.endToken}" are already Tier 3 and cannot be distilled further. Rewrite individual blocks with "bN" instead.`
            );
          }
          const outputTier = Math.min(3, minTier + 1) as BlockTier;

          // V2-H1: strip higher-tier blocks ONLY from the outer ends; reject any internal higher-tier block!
          let left = 0;
          let right = rawSlice.length - 1;
          while (left <= right && rawSlice[left]!.tier > outputTier) {
            left += 1;
          }
          while (right >= left && rawSlice[right]!.tier > outputTier) {
            right -= 1;
          }
          const slice = rawSlice.slice(left, right + 1);

          for (const b of slice) {
            if (b.tier > outputTier) {
              return fail(
                `Non-contiguous distillation rejected: "${sec.startToken}..${sec.endToken}" encloses higher-tier block ${b.blockId} (Tier ${b.tier} > output Tier ${outputTier}). Split into separate ranges before and after ${b.blockId}.`
              );
            }
          }

          if (slice.length < 2) {
            return fail(
              `Distillation "${sec.startToken}..${sec.endToken}" requires at least 2 eligible blocks (found ${slice.length}).`
            );
          }

          const firstSpan = spanByBlockId.get(slice[0]!.blockId);
          const lastSpan = spanByBlockId.get(slice[slice.length - 1]!.blockId);
          if (!firstSpan || !lastSpan || firstSpan.startIdx > lastSpan.endIdx) {
            return fail(
              `Could not resolve timeline span for "${sec.startToken}..${sec.endToken}".`
            );
          }

          // Ensure any raw gap nodes between blocks in slice are not protected and respect tool pairs
          const coveredBySliceBlocks = new Set<number>();
          for (const b of slice) {
            const sp = spanByBlockId.get(b.blockId);
            if (!sp) continue;
            for (let k = sp.startIdx; k <= sp.endIdx; k++) {
              coveredBySliceBlocks.add(k);
            }
            if (rewrittenBlockIds.has(b.blockId)) {
              return fail(
                `Block ${b.blockId} cannot be both rewritten and distilled in the same batch.`
              );
            }
            distilledBlockIds.add(b.blockId);
          }

          const gapNodes = [];
          for (let k = firstSpan.startIdx; k <= lastSpan.endIdx; k++) {
            if (coveredBySliceBlocks.has(k)) continue;
            if (elidedIndices.has(k)) continue; // keep in effectiveEntryIds, exclude elided pure compress carriers from gapNodes/tokens
            const node = activeNodes[k]!;
            if (protection.protectedEntryIds.has(node.entryId)) {
              return fail(
                `Distillation range "${sec.startToken}..${sec.endToken}" spans across protected unfolded message ${node.ref}. Split around ${node.ref}.`
              );
            }
            gapNodes.push(node);
          }

          const spanSliceNodes = activeNodes.slice(
            firstSpan.startIdx,
            lastSpan.endIdx + 1
          );
          const effectiveEntryIds = spanSliceNodes.map((n) => n.entryId);
          const directBlockIds = slice.map((b) => b.blockId);
          const directEntryIds = gapNodes.map((n) => n.entryId);

          const gapTokens = gapNodes.reduce(
            (acc, n) => acc + estimateMessageTokens(n.message),
            0
          );
          const compressedTokens =
            slice.reduce((acc, b) => acc + b.compressedTokens, 0) + gapTokens;
          const sourceTokens =
            slice.reduce((acc, b) => acc + b.summaryTokens, 0) + gapTokens;

          const mediaRefs = mergeMediaRefs(
            ...slice.map((b) => b.mediaRefs),
            extractMediaRefsFromMessages(gapNodes.map((n) => n.message)),
            extractPersistentRefsFromText(sec.summary)
          );
          const mediaImages: FoldedImageRef[] = [
            ...slice.flatMap((b) => b.mediaImages ?? []),
            ...extractFoldedImages(gapNodes),
          ];

          let occurredStart = Number.POSITIVE_INFINITY;
          let occurredEnd = 0;
          for (const b of slice) {
            if (b.occurredStart > 0 && b.occurredStart < occurredStart) {
              occurredStart = b.occurredStart;
            }
            if (b.occurredEnd > occurredEnd) occurredEnd = b.occurredEnd;
          }
          for (const n of gapNodes) {
            if (n.timestamp > 0 && n.timestamp < occurredStart) {
              occurredStart = n.timestamp;
            }
            if (n.timestamp > occurredEnd) occurredEnd = n.timestamp;
          }
          if (!Number.isFinite(occurredStart)) occurredStart = 0;

          plannedBlocks.push({
            tier: outputTier,
            startIdx: firstSpan.startIdx,
            endIdx: lastSpan.endIdx,
            directEntryIds,
            directBlockIds,
            effectiveEntryIds,
            compressedTokens,
            sourceTokens,
            mediaRefs,
            mediaImages,
            topic: sec.topic,
            rawSummary: sec.summary,
            occurredStart,
            occurredEnd,
          });
        }
      }

      // M5: Post-closure pairwise strict disjointness check across all planned new blocks
      const sortedPlanned = [...plannedBlocks].sort(
        (a, b) => a.startIdx - b.startIdx
      );
      for (let i = 1; i < sortedPlanned.length; i++) {
        const prev = sortedPlanned[i - 1]!;
        const curr = sortedPlanned[i]!;
        if (prev.endIdx >= curr.startIdx) {
          return fail(
            `Batch ranges overlap after tool-pair/block boundary expansion (${activeNodes[prev.startIdx]!.ref}..${activeNodes[prev.endIdx]!.ref} overlaps ${activeNodes[curr.startIdx]!.ref}..${activeNodes[curr.endIdx]!.ref}). Adjust ranges so they do not share tool turns or blocks.`
          );
        }
      }

      // Verify no rewrite conflicts with a planned new block span
      for (const rw of plannedRewrites) {
        const sp = spanByBlockId.get(rw.block.blockId);
        if (!sp) continue;
        for (const nb of sortedPlanned) {
          if (!(sp.endIdx < nb.startIdx || sp.startIdx > nb.endIdx)) {
            return fail(
              `Rewrite of ${rw.block.blockId} overlaps another folded range in the same batch.`
            );
          }
        }
      }

      // Materialize FoldBlockRecords with monotonic blockIds & baked-in MEDIA REFS
      const createdAt = Date.now();
      let nextSeq = branchState.nextBlockSeq;
      const newBlocks: FoldBlockRecord[] = [];
      let totalT1FoldedTokens = 0;
      let totalNetSavedTokens = 0;
      let hasNewT1 = false;
      let hasNewHighTier = false;

      const pricing = extractPricingMultipliers(ctx.model);
      const foldedTiers: BlockTier[] = [];

      // Helper to measure real outbound prefix tokens X before `targetStartIdx`
      // (counts active blocks by `summaryTokens` and skips elided pure compress carriers!)
      const computeOutboundPrefixX = (targetStartIdx: number): number => {
        let prefixTokensX = deps.economics.billingBaseline?.overhead ?? 0;
        let pk = 0;
        while (pk < targetStartIdx) {
          if (elidedIndices.has(pk)) {
            pk += 1;
            continue;
          }
          const prevBlock = blockByNodeIndex.get(pk);
          if (prevBlock) {
            const sp = spanByBlockId.get(prevBlock.blockId);
            prefixTokensX += prevBlock.summaryTokens;
            pk = sp ? sp.endIdx + 1 : pk + 1;
            continue;
          }
          prefixTokensX += estimateMessageTokens(activeNodes[pk]!.message);
          pk += 1;
        }
        return prefixTokensX;
      };

      for (const pb of sortedPlanned) {
        const blockId = formatBlockId(nextSeq++);
        const finalSummary = embedMediaRefsInSummary(
          pb.rawSummary,
          pb.mediaRefs,
          pb.mediaImages
        );
        const summaryTokens = estimateTextTokens(finalSummary);
        const prefixTokensX = computeOutboundPrefixX(pb.startIdx);

        const record: FoldBlockRecord = {
          blockId,
          tier: pb.tier,
          startEntryId: activeNodes[pb.startIdx]!.entryId,
          endEntryId: activeNodes[pb.endIdx]!.entryId,
          startRef: activeNodes[pb.startIdx]!.ref,
          endRef: activeNodes[pb.endIdx]!.ref,
          directEntryIds: pb.directEntryIds,
          directBlockIds: pb.directBlockIds,
          effectiveEntryIds: pb.effectiveEntryIds,
          summary: finalSummary,
          topic: pb.topic,
          compressedTokens: pb.compressedTokens,
          sourceTokens: pb.sourceTokens,
          summaryTokens,
          mediaRefs: pb.mediaRefs,
          mediaImages: pb.mediaImages.length > 0 ? pb.mediaImages : undefined,
          occurredStart: pb.occurredStart,
          occurredEnd: pb.occurredEnd,
          createdAt,
          compressCallId: toolCallId,
        };

        newBlocks.push(record);
        foldedTiers.push(pb.tier);
        if (pb.tier === 1) {
          hasNewT1 = true;
          totalT1FoldedTokens += pb.sourceTokens;
        } else {
          hasNewHighTier = true;
        }
        totalNetSavedTokens += Math.max(0, pb.sourceTokens - summaryTokens);

        deps.cacheLedger.registerFold({
          blockId,
          tier: pb.tier,
          sourceTokensS: pb.sourceTokens,
          summaryTokensSigma: summaryTokens,
          prefixTokensX,
          pricing,
        });
      }

      const rewrites: RewriteRecord[] = [];
      for (const rw of plannedRewrites) {
        rewrites.push(rw.record);
        // V2-H2: only count positive net reduction toward circuit breaker unlock
        totalNetSavedTokens += Math.max(
          0,
          rw.oldSummaryTokens - rw.record.summaryTokens
        );
        const sp = spanByBlockId.get(rw.block.blockId);
        const prefixTokensX = computeOutboundPrefixX(sp ? sp.startIdx : 0);
        deps.cacheLedger.registerRewrite({
          blockId: rw.record.blockId,
          newSummaryTokens: rw.record.summaryTokens,
          prefixTokensX,
          pricing,
        });
      }

      // Single atomic Entry persistence (V2-H2 & M7)
      const entryData: MoltEntryData = {
        v: 1,
        op: "fold",
        blocks: newBlocks,
        ...(rewrites.length > 0 ? { rewrites } : {}),
        compressCallId: toolCallId,
      };
      deps.pi.appendEntry(MOLT_CUSTOM_TYPE, entryData);

      deps.economics.onFoldCommitted({
        hasNewT1,
        hasNewHighTier,
        foldedTiers,
        t1FoldedTokens: totalT1FoldedTokens,
        netSavedTokens: totalNetSavedTokens,
      });
      deps.onStateMutated(ctx);

      // Restrained receipt (#7318): confirm what was done, NEVER nag to compress remaining history!
      const receiptParts: string[] = [];
      for (const b of newBlocks) {
        const rangeLabel =
          b.tier > 1 && b.directBlockIds.length > 0
            ? `${b.directBlockIds[0]}..${b.directBlockIds[b.directBlockIds.length - 1]}`
            : `${b.startRef}..${b.endRef}`;
        receiptParts.push(
          `Folded ${b.blockId} (T${b.tier}, ${rangeLabel}): ${formatTokens(b.sourceTokens)} -> ${formatTokens(b.summaryTokens)} tok`
        );
      }
      for (const rw of plannedRewrites) {
        receiptParts.push(
          `Rewritten ${rw.record.blockId}: ${formatTokens(rw.oldSummaryTokens)} -> ${formatTokens(rw.record.summaryTokens)} tok`
        );
      }

      return {
        content: [
          {
            type: "text",
            text: `[${receiptParts.join("; ")}. Continue the user's current task.]`,
          },
        ],
        details: {
          blocks: newBlocks.map((b) => b.blockId),
          rewrites: rewrites.map((r) => r.blockId),
          netSavedTokens: totalNetSavedTokens,
        },
      };
    },
  };
}
