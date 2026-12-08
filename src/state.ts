import { isHumanUserMessage, parseRefNumber } from "./branch-align.ts";
import { mergeMediaRefs } from "./media.ts";
import {
  buildContentBreakdown,
  estimateMessageTokens,
  extractPlainTextFromContent,
} from "./tokens.ts";
import type {
  AgentMessage,
  BlockRevision,
  BranchMessageNode,
  CandidateRange,
  CircuitBreakerState,
  LiveFoldBlock,
  MoltConfig,
  MoltEntryData,
  ProtectionResult,
  ReplayedBranchState,
  SessionEntry,
  ToolCallContentBlock,
} from "./types.ts";

export const MOLT_CUSTOM_TYPE = "molt";

export function parseBlockNumber(blockId: string): number | null {
  const m = /^b(\d+)$/i.exec(blockId.trim());
  if (!m) return null;
  const n = Number.parseInt(m[1]!, 10);
  return Number.isFinite(n) && n >= 1 ? n : null;
}

export function formatBlockId(num: number): string {
  return `b${num}`;
}

/**
 * Shallow-clone an AgentMessage copying ONLY own enumerable string keys,
 * actively stripping Symbol keys (including omp's hidden `ZYt` contextHistoryIndex)
 * so the returned message receives `perCallContext = true` without mutating the source object.
 */
export function cloneWithoutSymbols<T extends AgentMessage>(msg: T): T {
  const copy: Record<string, unknown> = {};
  for (const key of Object.keys(msg)) {
    copy[key] = (msg as Record<string, unknown>)[key];
  }
  return copy as T;
}

/**
 * Strict whitelist check for a standalone `compress` tool call carrier (regardless of success/failure):
 * returns the compress toolCallId iff `msg` is an `assistant` containing EXACTLY ONE `toolCall`
 * with `name === "compress"`, and ALL other blocks are exclusively `thinking`,
 * `redactedThinking`/`redacted_thinking`, or whitespace-only `text`.
 */
export function getPureCompressCallId(msg: AgentMessage): string | null {
  if (msg.role !== "assistant" || !Array.isArray(msg.content)) return null;
  let matchedCallId: string | null = null;

  for (const block of msg.content) {
    if (!block || typeof block !== "object") return null;
    if (block.type === "toolCall") {
      const tc = block as ToolCallContentBlock;
      if (matchedCallId !== null) return null; // more than 1 toolCall
      if (
        tc.name !== "compress" ||
        typeof tc.id !== "string" ||
        tc.id.length === 0
      ) {
        return null;
      }
      matchedCallId = tc.id;
    } else if (
      block.type === "thinking" ||
      block.type === "redactedThinking" ||
      block.type === "redacted_thinking"
    ) {
      continue;
    } else if (block.type === "text") {
      if (typeof block.text === "string" && block.text.trim().length === 0) {
        continue;
      }
      return null;
    } else {
      // image, anthropicServerTool, fallback, etc. -> NOT a pure carrier!
      return null;
    }
  }

  return matchedCallId;
}

/**
 * Strict whitelist check (M2): returns the compress toolCallId iff `msg` is a pure standalone
 * `compress` carrier whose id is in `consumedCompressCallIds`.
 */
export function getPureCompressCarrierCallId(
  msg: AgentMessage,
  consumedCompressCallIds: ReadonlySet<string>
): string | null {
  const callId = getPureCompressCallId(msg);
  if (!callId || !consumedCompressCallIds.has(callId)) return null;
  return callId;
}

/**
 * Returns the first consumed `compress` toolCallId on an `assistant` message
 * (even if the assistant wasn't pure — used to anchor co-elision of preceding failed retries).
 */
export function getConsumedCompressCallId(
  msg: AgentMessage,
  consumedCompressCallIds: ReadonlySet<string>
): string | null {
  if (msg.role !== "assistant" || !Array.isArray(msg.content)) return null;
  for (const block of msg.content) {
    if (!block || typeof block !== "object" || block.type !== "toolCall") {
      continue;
    }
    const tc = block as ToolCallContentBlock;
    if (
      tc.name === "compress" &&
      typeof tc.id === "string" &&
      consumedCompressCallIds.has(tc.id)
    ) {
      return tc.id;
    }
  }
  return null;
}

function isMoltEntryData(data: unknown): data is MoltEntryData {
  if (!data || typeof data !== "object") return false;
  const d = data as Record<string, unknown>;
  if (d.v !== 1) return false;
  return (
    d.op === "fold" ||
    d.op === "undo" ||
    d.op === "retire" ||
    d.op === "config"
  );
}

/**
 * Replay all `custom("molt")` event-sourcing entries after the last `reset_boundary`.
 * - Maintains revision stacks for multi-step `/molt undo <bN>`
 * - Computes versioned `activeBlocksSig` (`b1@entryId,b2@entryId`)
 * - Collects ALL historical `consumedCompressCallIds` (H1: carriers never resurrect)
 * - Computes deterministic `survivedTurns` (non-error, non-aborted, non-pure-compress assistants after fold)
 */
export function replayBranchState(
  postResetBranch: readonly SessionEntry[],
  activeNodes: readonly BranchMessageNode[],
  config: MoltConfig
): ReplayedBranchState {
  let enabled = config.enabled;
  const blocks = new Map<string, LiveFoldBlock>();
  const consumedCompressCallIds = new Set<string>();
  let maxBlockNum = 0;

  for (let idx = 0; idx < postResetBranch.length; idx++) {
    const entry = postResetBranch[idx]!;
    if (entry.type !== "custom" || entry.customType !== MOLT_CUSTOM_TYPE) {
      continue;
    }
    if (!isMoltEntryData(entry.data)) continue;
    const data = entry.data;

    if (data.op === "fold") {
      if (typeof data.compressCallId === "string" && data.compressCallId.length > 0) {
        consumedCompressCallIds.add(data.compressCallId);
      }

      if (Array.isArray(data.blocks)) {
        for (const rec of data.blocks) {
          const num = parseBlockNumber(rec.blockId);
          if (num !== null && num > maxBlockNum) {
            maxBlockNum = num;
          }
          const initialRevision: BlockRevision = {
            summary: rec.summary,
            topic: rec.topic,
            summaryTokens: rec.summaryTokens,
            mediaRefs: [...(rec.mediaRefs ?? [])],
            revisionEntryId: entry.id,
          };
          const live: LiveFoldBlock = {
            ...rec,
            directEntryIds: [...(rec.directEntryIds ?? [])],
            directBlockIds: [...(rec.directBlockIds ?? [])],
            effectiveEntryIds: [...(rec.effectiveEntryIds ?? [])],
            mediaRefs: [...(rec.mediaRefs ?? [])],
            mediaImages: rec.mediaImages ? [...rec.mediaImages] : undefined,
            foldEntryId: entry.id,
            foldBranchIndex: idx,
            currentRevisionEntryId: entry.id,
            revisions: [initialRevision],
            active: true,
            survivedTurns: 0,
            age: "young",
          };
          blocks.set(rec.blockId, live);

          // Supersede direct child blocks and any active blocks whose effective entries are covered
          const coveredSet = new Set(live.effectiveEntryIds);
          for (const childId of live.directBlockIds) {
            const child = blocks.get(childId);
            if (child && child.active) {
              child.active = false;
              child.supersededBy = live.blockId;
              child.retiredReason = "superseded";
            }
          }
          for (const other of blocks.values()) {
            if (other.blockId === live.blockId || !other.active) continue;
            if (
              other.effectiveEntryIds.length > 0 &&
              other.effectiveEntryIds.every((id) => coveredSet.has(id))
            ) {
              other.active = false;
              other.supersededBy = live.blockId;
              other.retiredReason = "superseded";
            }
          }
        }
      }

      if (Array.isArray(data.rewrites)) {
        for (const rw of data.rewrites) {
          const target = blocks.get(rw.blockId);
          if (!target || !target.active) continue;
          const mergedMedia = mergeMediaRefs(target.mediaRefs, rw.mediaRefs);
          const nextTopic = rw.topic !== undefined ? rw.topic : target.topic;
          const rev: BlockRevision = {
            summary: rw.summary,
            topic: nextTopic,
            summaryTokens: rw.summaryTokens,
            mediaRefs: mergedMedia,
            revisionEntryId: entry.id,
          };
          target.revisions.push(rev);
          target.summary = rev.summary;
          target.topic = rev.topic;
          target.summaryTokens = rev.summaryTokens;
          target.mediaRefs = rev.mediaRefs;
          target.currentRevisionEntryId = entry.id;
        }
      }
    } else if (data.op === "undo") {
      const target = blocks.get(data.blockId);
      if (target && target.active && target.revisions.length > 1) {
        target.revisions.pop();
        const restored = target.revisions[target.revisions.length - 1]!;
        target.summary = restored.summary;
        target.topic = restored.topic;
        target.summaryTokens = restored.summaryTokens;
        target.mediaRefs = [...restored.mediaRefs];
        // V2-C2: undo itself produces a distinct revision signature to prevent baseline mismatch
        target.currentRevisionEntryId = entry.id;
      }
    } else if (data.op === "retire") {
      for (const bid of data.blockIds ?? []) {
        const target = blocks.get(bid);
        if (target && target.active) {
          target.active = false;
          target.retiredReason = data.reason ?? "manual";
        }
      }
    } else if (data.op === "config") {
      enabled = Boolean(data.enabled);
    }
  }

  // Deterministic block aging (V2-H4):
  // Count qualifying assistant turns after each block's creating `op: "fold"` entry
  // (non-error, non-aborted, non-pure-compress carrier).
  const qualifyingAssistantIndices: number[] = [];
  for (let idx = 0; idx < postResetBranch.length; idx++) {
    const entry = postResetBranch[idx]!;
    if (entry.type !== "message" || !entry.message) continue;
    const m = entry.message;
    if (m.role !== "assistant") continue;
    if (m.stopReason === "error" || m.stopReason === "aborted") continue;
    if (m.retryRecovery === true) continue;
    if (getPureCompressCallId(m) !== null) {
      continue;
    }
    qualifyingAssistantIndices.push(idx);
  }

  for (const block of blocks.values()) {
    let survived = 0;
    for (const aIdx of qualifyingAssistantIndices) {
      if (aIdx > block.foldBranchIndex) {
        survived += 1;
      }
    }
    block.survivedTurns = survived;
    block.age = survived >= config.promotionThreshold ? "old" : "young";
  }

  // Build active node index lookup (already respects >= compaction.firstKeptEntryId)
  const activeIndexByEntryId = new Map<string, number>();
  for (let i = 0; i < activeNodes.length; i++) {
    activeIndexByEntryId.set(activeNodes[i]!.entryId, i);
  }

  // Filter active blocks to those whose endpoints remain in the active window (post manual /compact)
  const activeBlocks: LiveFoldBlock[] = [];
  for (const block of blocks.values()) {
    if (!block.active) continue;
    const startIdx = activeIndexByEntryId.get(block.startEntryId);
    const endIdx = activeIndexByEntryId.get(block.endEntryId);
    if (startIdx === undefined || endIdx === undefined || startIdx > endIdx) {
      // Block was superseded by manual /compact outside active window
      block.active = false;
      continue;
    }
    activeBlocks.push(block);
  }

  // Sort active blocks strictly by branch timeline order
  activeBlocks.sort((a, b) => {
    const ia = activeIndexByEntryId.get(a.startEntryId) ?? 0;
    const ib = activeIndexByEntryId.get(b.startEntryId) ?? 0;
    return ia - ib;
  });

  const activeBlocksSig = activeBlocks
    .map((b) => `${b.blockId}@${b.currentRevisionEntryId}`)
    .join(",");

  return {
    enabled,
    blocks,
    activeBlocks,
    activeBlocksSig,
    consumedCompressCallIds,
    nextBlockSeq: maxBlockNum + 1,
    totalAssistantTurns: qualifyingAssistantIndices.length,
  };
}

/**
 * Collect block IDs whose token reduction is currently in effect in the active window:
 * every active block plus any ancestor blocks superseded into an active block.
 * Excludes blocks that were manually `/molt drop`ped, swept outside manual `/compact`, or erased by `/rewind`.
 */
export function collectEffectiveFoldBlockIds(
  branchState: ReplayedBranchState
): Set<string> {
  const effective = new Set<string>();
  for (const b of branchState.activeBlocks) {
    effective.add(b.blockId);
  }
  let changed = true;
  while (changed) {
    changed = false;
    for (const bid of [...effective]) {
      const blk = branchState.blocks.get(bid);
      if (blk) {
        for (const childId of blk.directBlockIds) {
          if (branchState.blocks.has(childId) && !effective.has(childId)) {
            effective.add(childId);
            changed = true;
          }
        }
      }
    }
    for (const blk of branchState.blocks.values()) {
      if (
        !effective.has(blk.blockId) &&
        blk.retiredReason === "superseded" &&
        typeof blk.supersededBy === "string" &&
        effective.has(blk.supersededBy)
      ) {
        effective.add(blk.blockId);
        changed = true;
      }
    }
  }
  return effective;
}

// ============================================================================
// Tool-Pair Mapping & 8-Dimensional Protection Matrix
// ============================================================================

export interface ToolTurnGroup {
  assistantIdx: number;
  resultIndices: number[];
  allIndices: number[];
  toolCalls: ToolCallContentBlock[];
  hasNonWhitespaceText: boolean;
  hasOtherNonThinkingBlocks: boolean;
}

export function buildToolTurnGroups(activeNodes: readonly BranchMessageNode[]): {
  groups: ToolTurnGroup[];
  groupByNodeIndex: Map<number, ToolTurnGroup>;
  assistantByCallId: Map<string, number>;
  resultByCallId: Map<string, number>;
} {
  const groups: ToolTurnGroup[] = [];
  const groupByNodeIndex = new Map<number, ToolTurnGroup>();
  const assistantByCallId = new Map<string, number>();
  const resultByCallId = new Map<string, number>();
  const groupByAssistantIdx = new Map<number, ToolTurnGroup>();

  for (let i = 0; i < activeNodes.length; i++) {
    const m = activeNodes[i]!.message;
    if (m.role === "assistant" && Array.isArray(m.content)) {
      const toolCalls: ToolCallContentBlock[] = [];
      let hasNonWhitespaceText = false;
      let hasOtherNonThinkingBlocks = false;

      for (const b of m.content) {
        if (!b || typeof b !== "object") continue;
        if (b.type === "toolCall") {
          const tc = b as ToolCallContentBlock;
          toolCalls.push(tc);
          if (typeof tc.id === "string" && tc.id.length > 0) {
            assistantByCallId.set(tc.id, i);
          }
        } else if (b.type === "text") {
          if (typeof b.text === "string" && b.text.trim().length > 0) {
            hasNonWhitespaceText = true;
          }
        } else if (
          b.type === "thinking" ||
          b.type === "redactedThinking" ||
          b.type === "redacted_thinking"
        ) {
          // allowed alongside pure toolCall
        } else {
          hasOtherNonThinkingBlocks = true;
        }
      }

      if (toolCalls.length > 0) {
        const group: ToolTurnGroup = {
          assistantIdx: i,
          resultIndices: [],
          allIndices: [i],
          toolCalls,
          hasNonWhitespaceText,
          hasOtherNonThinkingBlocks,
        };
        groups.push(group);
        groupByAssistantIdx.set(i, group);
        groupByNodeIndex.set(i, group);
      }
    } else if (m.role === "toolResult" && typeof m.toolCallId === "string") {
      resultByCallId.set(m.toolCallId, i);
      const aIdx = assistantByCallId.get(m.toolCallId);
      if (aIdx !== undefined) {
        const group = groupByAssistantIdx.get(aIdx);
        if (group) {
          group.resultIndices.push(i);
          group.allIndices.push(i);
          groupByNodeIndex.set(i, group);
        }
      }
    }
  }

  return { groups, groupByNodeIndex, assistantByCallId, resultByCallId };
}

export function buildBlockSpanMap(
  activeNodes: readonly BranchMessageNode[],
  activeBlocks: readonly LiveFoldBlock[]
): {
  spanByBlockId: Map<string, { startIdx: number; endIdx: number; block: LiveFoldBlock }>;
  blockByNodeIndex: Map<number, LiveFoldBlock>;
} {
  const idxByEntryId = new Map<string, number>();
  for (let i = 0; i < activeNodes.length; i++) {
    idxByEntryId.set(activeNodes[i]!.entryId, i);
  }

  const spanByBlockId = new Map<
    string,
    { startIdx: number; endIdx: number; block: LiveFoldBlock }
  >();
  const blockByNodeIndex = new Map<number, LiveFoldBlock>();

  for (const block of activeBlocks) {
    const startIdx = idxByEntryId.get(block.startEntryId);
    const endIdx = idxByEntryId.get(block.endEntryId);
    if (startIdx === undefined || endIdx === undefined || startIdx > endIdx) {
      continue;
    }
    spanByBlockId.set(block.blockId, { startIdx, endIdx, block });
    for (let i = startIdx; i <= endIdx; i++) {
      blockByNodeIndex.set(i, block);
    }
  }

  return { spanByBlockId, blockByNodeIndex };
}

export function getElidedCarrierNodeIndices(
  activeNodes: readonly BranchMessageNode[],
  consumedCompressCallIds: ReadonlySet<string>,
  resultByCallId: ReadonlyMap<string, number>
): Set<number> {
  const elided = new Set<number>();
  for (let i = 0; i < activeNodes.length; i++) {
    const msg = activeNodes[i]!.message;
    const consumedId = getConsumedCompressCallId(msg, consumedCompressCallIds);
    if (!consumedId) continue;
    const resIdx = resultByCallId.get(consumedId);
    if (resIdx === undefined || activeNodes[resIdx]?.message.isError === true) {
      continue;
    }

    // F1: Co-elide immediately preceding failed pure compress attempts `(A_err, TR_err)`
    // in the same retry chain (no non-compress business turn in between).
    let k = i - 1;
    while (k >= 0) {
      if (elided.has(k)) {
        k -= 1;
        continue;
      }
      const trMsg = activeNodes[k]!.message;
      if (
        trMsg.role === "toolResult" &&
        trMsg.isError === true &&
        typeof trMsg.toolCallId === "string" &&
        trMsg.toolCallId.length > 0
      ) {
        let aIdx = k - 1;
        while (aIdx >= 0 && elided.has(aIdx)) {
          aIdx -= 1;
        }
        if (aIdx >= 0) {
          const errCallId = getPureCompressCallId(activeNodes[aIdx]!.message);
          if (errCallId !== null && errCallId === trMsg.toolCallId) {
            elided.add(aIdx);
            elided.add(k);
            k = aIdx - 1;
            continue;
          }
        }
      }
      break;
    }

    const pureCallId = getPureCompressCarrierCallId(msg, consumedCompressCallIds);
    if (pureCallId !== null) {
      elided.add(i);
      elided.add(resIdx);
    }
  }
  return elided;
}

function parseToolCallArguments(
  rawArgs: Record<string, unknown> | string | undefined
): Record<string, unknown> | null {
  if (!rawArgs) return null;
  if (typeof rawArgs === "object") return rawArgs;
  if (typeof rawArgs === "string") {
    try {
      const parsed: unknown = JSON.parse(rawArgs);
      return parsed && typeof parsed === "object"
        ? (parsed as Record<string, unknown>)
        : null;
    } catch {
      return null;
    }
  }
  return null;
}

function collectDescendantBlockIds(
  block: LiveFoldBlock,
  blocksById?: ReadonlyMap<string, LiveFoldBlock>
): Set<string> {
  const ids = new Set<string>();
  const stack: string[] = [...block.directBlockIds];
  while (stack.length > 0) {
    const cid = stack.pop()!;
    const lower = cid.toLowerCase();
    if (ids.has(lower)) continue;
    ids.add(lower);
    if (blocksById) {
      const child = blocksById.get(cid) ?? blocksById.get(lower);
      if (child) {
        for (const grandChild of child.directBlockIds) {
          stack.push(grandChild);
        }
      }
    }
  }
  return ids;
}

function decompressTargetMatchesBlock(
  target: string,
  block: LiveFoldBlock,
  blocksById?: ReadonlyMap<string, LiveFoldBlock>
): boolean {
  const t = target.trim().toLowerCase();
  if (!t) return false;
  if (t === block.blockId.toLowerCase()) return true;
  if (collectDescendantBlockIds(block, blocksById).has(t)) return true;

  const bStart = parseRefNumber(block.startRef);
  const bEnd = parseRefNumber(block.endRef);
  if (bStart === null || bEnd === null) return false;

  const rangeMatch = /^(m\d+)\.\.(m\d+)$/i.exec(t);
  if (rangeMatch) {
    const rS = parseRefNumber(rangeMatch[1]!);
    const rE = parseRefNumber(rangeMatch[2]!);
    if (rS !== null && rE !== null) {
      return !(rE < bStart || rS > bEnd);
    }
  }
  const singleMatch = /^(m\d+)$/i.exec(t);
  if (singleMatch) {
    const seq = parseRefNumber(singleMatch[1]!);
    if (seq !== null) {
      return seq >= bStart && seq <= bEnd;
    }
  }
  return false;
}

/**
 * Find the branch index of the last human `user` message in `postResetBranch` (-1 if none).
 */
export function getLastHumanUserBranchIndex(
  postResetBranch: readonly SessionEntry[]
): number {
  for (let i = postResetBranch.length - 1; i >= 0; i--) {
    const e = postResetBranch[i]!;
    if (e.type === "message" && e.message && isHumanUserMessage(e.message)) {
      return i;
    }
  }
  return -1;
}

/**
 * F1 same-turn repeat-fold / repeat-rewrite guard helper:
 * Inspect entries strictly after `lastHumanUserBranchIdx` to determine whether `block`
 * was created or rewritten in the current human user turn without an intervening
 * non-error `decompress` targeting `block` (or a message ref covered by `block`).
 */
export function getBlockCurrentTurnMutationState(
  block: LiveFoldBlock,
  postResetBranch: readonly SessionEntry[],
  lastHumanUserBranchIdx: number,
  blocksById?: ReadonlyMap<string, LiveFoldBlock>
): { createdSinceDecompress: boolean; rewritesSinceDecompress: number } {
  const toolResultErrorByCallId = new Map<string, boolean>();
  for (let idx = lastHumanUserBranchIdx + 1; idx < postResetBranch.length; idx++) {
    const e = postResetBranch[idx]!;
    if (
      e.type === "message" &&
      e.message?.role === "toolResult" &&
      typeof e.message.toolCallId === "string"
    ) {
      toolResultErrorByCallId.set(
        e.message.toolCallId,
        e.message.isError === true
      );
    }
  }

  let createdSinceDecompress = false;
  let rewritesSinceDecompress = 0;

  for (let idx = lastHumanUserBranchIdx + 1; idx < postResetBranch.length; idx++) {
    const entry = postResetBranch[idx]!;
    if (
      entry.type === "custom" &&
      entry.customType === MOLT_CUSTOM_TYPE &&
      isMoltEntryData(entry.data) &&
      entry.data.op === "fold"
    ) {
      if (
        Array.isArray(entry.data.blocks) &&
        entry.data.blocks.some((b) => b.blockId === block.blockId)
      ) {
        createdSinceDecompress = true;
      }
      if (
        Array.isArray(entry.data.rewrites) &&
        entry.data.rewrites.some((rw) => rw.blockId === block.blockId)
      ) {
        rewritesSinceDecompress += 1;
      }
      continue;
    }

    if (
      entry.type === "message" &&
      entry.message?.role === "assistant" &&
      Array.isArray(entry.message.content)
    ) {
      for (const b of entry.message.content) {
        if (!b || typeof b !== "object" || b.type !== "toolCall") continue;
        const tc = b as ToolCallContentBlock;
        if (tc.name !== "decompress") continue;
        // Require a completed non-error decompress result:
        // aborted (missing toolResult) or in-flight parallel decompress has `undefined`, never unlocks!
        if (toolResultErrorByCallId.get(tc.id) !== false) continue;
        const args = parseToolCallArguments(tc.arguments);
        if (
          typeof args?.target === "string" &&
          decompressTargetMatchesBlock(args.target, block, blocksById)
        ) {
          createdSinceDecompress = false;
          rewritesSinceDecompress = 0;
        }
      }
    }
  }

  return { createdSinceDecompress, rewritesSinceDecompress };
}

/**
 * Shared 8-dimensional protection zone calculator used by economics/nudge, compress, and molt_status.
 * 1. First human user + any leading header messages (`firstUserPinEndIndex`)
 * 2. `protectedUserPatterns` literal match
 * 3. Last human user message ONLY (single message, NEVER everything after it — C3)
 * 4. Trailing active unreplied tool turn (including in-flight `molt_status`/`compress` assistant)
 * 5. `protectedTools` (all history, case-insensitive)
 * 6. `protectedLatestTools` (latest non-error invocation per tool, case-insensitive — v2.1 §2)
 * 7. `preserveRecentMessages` with whole-group `neverPreserveRecentTools` exemption (M6)
 * 8. `preserveRecentTokens` (`min(12_000, 0.15*W)`) + Tool-Pair Closure Diffusion
 */
export function computeProtectionZone(
  activeNodes: readonly BranchMessageNode[],
  branchState: ReplayedBranchState,
  config: MoltConfig,
  effectivePreserveRecentTokens: number
): ProtectionResult {
  const protectedEntryIds = new Set<string>();
  const protectedReasons = new Map<string, string[]>();
  const activeUnrepliedEntryIds = new Set<string>();

  const markProtected = (nodeIdx: number, reason: string): void => {
    const node = activeNodes[nodeIdx];
    if (!node) return;
    protectedEntryIds.add(node.entryId);
    const list = protectedReasons.get(node.entryId) ?? [];
    if (!list.includes(reason)) {
      list.push(reason);
      protectedReasons.set(node.entryId, list);
    }
  };

  const { groups, groupByNodeIndex, resultByCallId } =
    buildToolTurnGroups(activeNodes);
  const { blockByNodeIndex } = buildBlockSpanMap(
    activeNodes,
    branchState.activeBlocks
  );
  const elidedIndices = getElidedCarrierNodeIndices(
    activeNodes,
    branchState.consumedCompressCallIds,
    resultByCallId
  );

  // Dimension 1: First human user + leading nodes pinned
  let firstUserPinEndIndex = -1;
  for (let i = 0; i < activeNodes.length; i++) {
    if (activeNodes[i]!.isHumanUser) {
      firstUserPinEndIndex = i;
      break;
    }
  }
  if (firstUserPinEndIndex >= 0) {
    for (let i = 0; i <= firstUserPinEndIndex; i++) {
      markProtected(i, "first_user_pin");
    }
  }

  // Dimension 2: protectedUserPatterns (literal substring match on human user messages)
  const patterns = config.protectedUserPatterns.filter((p) => p.length > 0);
  if (patterns.length > 0) {
    for (let i = 0; i < activeNodes.length; i++) {
      const node = activeNodes[i]!;
      if (!node.isHumanUser) continue;
      const text = extractPlainTextFromContent(node.message.content);
      if (patterns.some((p) => text.includes(p))) {
        markProtected(i, "protected_user_pattern");
      }
    }
  }

  // Dimension 3: Last human user anchor (SINGLE message ONLY — C3!)
  let lastHumanUserIdx = -1;
  for (let i = activeNodes.length - 1; i >= 0; i--) {
    if (activeNodes[i]!.isHumanUser) {
      lastHumanUserIdx = i;
      break;
    }
  }
  let lastHumanUserEntryId: string | undefined;
  if (lastHumanUserIdx >= 0) {
    markProtected(lastHumanUserIdx, "last_human_user");
    lastHumanUserEntryId = activeNodes[lastHumanUserIdx]!.entryId;
  }

  // Dimension 4: Trailing active unreplied tool turn
  // Find the last non-elided node in activeNodes
  let tailIdx = activeNodes.length - 1;
  while (tailIdx >= 0 && elidedIndices.has(tailIdx)) {
    tailIdx -= 1;
  }
  if (tailIdx >= 0) {
    const tailGroup = groupByNodeIndex.get(tailIdx);
    if (tailGroup) {
      // Either an in-flight assistant(toolCall) with missing toolResult(s),
      // or a trailing toolResult whose assistant has not yet been followed by a reply.
      const isTrailingUnreplied =
        activeNodes[tailIdx]!.message.role === "toolResult" ||
        tailGroup.resultIndices.length < tailGroup.toolCalls.length;
      if (isTrailingUnreplied) {
        for (const idx of tailGroup.allIndices) {
          markProtected(idx, "active_unreplied_tool_turn");
          activeUnrepliedEntryIds.add(activeNodes[idx]!.entryId);
        }
      }
    }
  }

  // Dimension 5: protectedTools (all history, case-insensitive)
  const protectedToolSet = new Set(
    config.protectedTools.map((t) => t.toLowerCase())
  );
  if (protectedToolSet.size > 0) {
    for (const group of groups) {
      if (
        group.toolCalls.some((tc) =>
          protectedToolSet.has(tc.name.toLowerCase())
        )
      ) {
        for (const idx of group.allIndices) {
          markProtected(idx, "protected_tool");
        }
      }
    }
  }

  // Dimension 6: protectedLatestTools (default ["todo_write", "todowrite"], case-insensitive)
  // v2.1 §2: only transfer protection when the newer call has isError !== true!
  const latestToolSet = new Set(
    config.protectedLatestTools.map((t) => t.toLowerCase())
  );
  if (latestToolSet.size > 0) {
    const latestValidGroupByTool = new Map<string, ToolTurnGroup>();
    for (let g = groups.length - 1; g >= 0; g--) {
      const group = groups[g]!;
      for (const tc of group.toolCalls) {
        const lower = tc.name.toLowerCase();
        if (!latestToolSet.has(lower)) continue;
        if (latestValidGroupByTool.has(lower)) continue;
        // Verify this specific toolCall did not fail with isError === true
        const resIdx = resultByCallId.get(tc.id);
        const resMsg = resIdx !== undefined ? activeNodes[resIdx]?.message : undefined;
        if (resMsg?.isError === true) {
          continue; // Failed call cannot revoke protection from earlier valid snapshot!
        }
        // If this call has no toolResult yet (in-flight), keep searching backward for last confirmed
        // snapshot while still protecting the in-flight one via Rule 4.
        if (resIdx === undefined) {
          continue;
        }
        latestValidGroupByTool.set(lower, group);
      }
    }
    for (const group of latestValidGroupByTool.values()) {
      for (const idx of group.allIndices) {
        markProtected(idx, "protected_latest_tool");
      }
    }
  }

  // Dimension 7: preserveRecentMessages (default 4) with whole-group neverPreserveRecentTools exemption (M6)
  const exemptRecentSet = new Set(
    config.neverPreserveRecentTools.map((t) => t.toLowerCase())
  );
  const isWholeGroupExempt = (group: ToolTurnGroup): boolean => {
    if (group.hasNonWhitespaceText || group.hasOtherNonThinkingBlocks) {
      return false;
    }
    return group.toolCalls.every((tc) =>
      exemptRecentSet.has(tc.name.toLowerCase())
    );
  };

  let recentMsgCount = 0;
  for (
    let i = activeNodes.length - 1;
    i >= 0 && recentMsgCount < config.preserveRecentMessages;
    i--
  ) {
    if (elidedIndices.has(i)) continue;
    if (blockByNodeIndex.has(i)) continue; // already folded

    const group = groupByNodeIndex.get(i);
    if (group && isWholeGroupExempt(group)) {
      continue; // whole (assistant + toolResults) group exempt!
    }

    markProtected(i, "recent_messages");
    recentMsgCount += 1;
  }

  // Dimension 8: preserveRecentTokens (`min(12_000, 0.15*W)`)
  if (effectivePreserveRecentTokens > 0) {
    let recentTokens = 0;
    for (
      let i = activeNodes.length - 1;
      i >= 0 && recentTokens < effectivePreserveRecentTokens;
      i--
    ) {
      if (elidedIndices.has(i)) continue;
      if (blockByNodeIndex.has(i)) continue;
      markProtected(i, "recent_tokens");
      recentTokens += estimateMessageTokens(activeNodes[i]!.message);
    }
  }

  // Tool-Pair Closure Diffusion across union of all 8 dimensions
  for (const group of groups) {
    const anyProtected = group.allIndices.some((idx) =>
      protectedEntryIds.has(activeNodes[idx]!.entryId)
    );
    if (anyProtected) {
      for (const idx of group.allIndices) {
        if (!protectedEntryIds.has(activeNodes[idx]!.entryId)) {
          markProtected(idx, "tool_pair_closure");
        }
      }
    }
  }

  return {
    protectedEntryIds,
    protectedReasons,
    firstUserPinEndIndex,
    lastHumanUserEntryId,
    activeUnrepliedEntryIds,
  };
}

// ============================================================================
// Atomic Range Closure & Inward Contraction (M5 + C2-bis Low)
// ============================================================================

export interface RangeValidationResult {
  ok: boolean;
  startIdx: number;
  endIdx: number;
  error?: string;
}

/**
 * Expand `[origStart, origEnd]` to atomic tool-pair and active-block boundaries.
 * If outward expansion pulls in a protected entry that was NOT in the original requested range,
 * contract inward past the entire atomic unit (tool group / active block) and re-verify I3.
 */
export function resolveSafeFoldRange(
  origStart: number,
  origEnd: number,
  activeNodes: readonly BranchMessageNode[],
  branchState: ReplayedBranchState,
  protectedEntryIds: ReadonlySet<string>
): RangeValidationResult {
  if (origStart < 0 || origEnd >= activeNodes.length || origStart > origEnd) {
    return {
      ok: false,
      startIdx: origStart,
      endIdx: origEnd,
      error: "Range is out of bounds or reversed.",
    };
  }

  // Reject immediately if the model explicitly targeted a protected node inside [origStart, origEnd]
  for (let i = origStart; i <= origEnd; i++) {
    const node = activeNodes[i]!;
    if (protectedEntryIds.has(node.entryId)) {
      return {
        ok: false,
        startIdx: origStart,
        endIdx: origEnd,
        error: `Range includes protected message ${node.ref}.`,
      };
    }
  }

  const { groupByNodeIndex } = buildToolTurnGroups(activeNodes);
  const { spanByBlockId, blockByNodeIndex } = buildBlockSpanMap(
    activeNodes,
    branchState.activeBlocks
  );

  // Atomic span of the unit containing index `i` (tool group and/or active fold block)
  const getAtomicSpan = (idx: number): { min: number; max: number } => {
    let min = idx;
    let max = idx;
    let changed = true;
    while (changed) {
      changed = false;
      for (let k = min; k <= max; k++) {
        const g = groupByNodeIndex.get(k);
        if (g) {
          for (const gi of g.allIndices) {
            if (gi < min) {
              min = gi;
              changed = true;
            }
            if (gi > max) {
              max = gi;
              changed = true;
            }
          }
        }
        const b = blockByNodeIndex.get(k);
        if (b) {
          const sp = spanByBlockId.get(b.blockId);
          if (sp) {
            if (sp.startIdx < min) {
              min = sp.startIdx;
              changed = true;
            }
            if (sp.endIdx > max) {
              max = sp.endIdx;
              changed = true;
            }
          }
        }
      }
    }
    return { min, max };
  };

  // Step 1: Outward closure across tool pairs and active fold blocks
  let startIdx = origStart;
  let endIdx = origEnd;
  let expanded = true;
  while (expanded) {
    expanded = false;
    for (let k = startIdx; k <= endIdx; k++) {
      const unit = getAtomicSpan(k);
      if (unit.min < startIdx) {
        startIdx = unit.min;
        expanded = true;
      }
      if (unit.max > endIdx) {
        endIdx = unit.max;
        expanded = true;
      }
    }
  }

  // Step 2: If outward closure crept into protected zone at the edges, contract inward atomically
  while (
    startIdx <= endIdx &&
    protectedEntryIds.has(activeNodes[startIdx]!.entryId)
  ) {
    const unit = getAtomicSpan(startIdx);
    startIdx = unit.max + 1;
  }
  while (
    startIdx <= endIdx &&
    protectedEntryIds.has(activeNodes[endIdx]!.entryId)
  ) {
    const unit = getAtomicSpan(endIdx);
    endIdx = unit.min - 1;
  }

  if (startIdx > endIdx) {
    return {
      ok: false,
      startIdx,
      endIdx,
      error:
        "After respecting tool-pair/block boundaries and protected messages, no foldable messages remain in range.",
    };
  }

  // Step 3: Verify final range has zero protected entries and zero split atomic units
  for (let k = startIdx; k <= endIdx; k++) {
    if (protectedEntryIds.has(activeNodes[k]!.entryId)) {
      return {
        ok: false,
        startIdx,
        endIdx,
        error: `Expanded range crosses protected message ${activeNodes[k]!.ref}.`,
      };
    }
    const unit = getAtomicSpan(k);
    if (unit.min < startIdx || unit.max > endIdx) {
      return {
        ok: false,
        startIdx,
        endIdx,
        error: `Cannot safely close tool-pair or active block boundary around ${activeNodes[k]!.ref} without invading protected messages.`,
      };
    }
  }

  return { ok: true, startIdx, endIdx };
}

// ============================================================================
// Candidate Range Discovery (shared by economics/nudge & molt_status)
// ============================================================================

export function computeT1CandidateRanges(
  activeNodes: readonly BranchMessageNode[],
  branchState: ReplayedBranchState,
  protectedEntryIds: ReadonlySet<string>
): CandidateRange[] {
  const { groupByNodeIndex, resultByCallId } = buildToolTurnGroups(activeNodes);
  const { blockByNodeIndex } = buildBlockSpanMap(
    activeNodes,
    branchState.activeBlocks
  );
  const elidedIndices = getElidedCarrierNodeIndices(
    activeNodes,
    branchState.consumedCompressCallIds,
    resultByCallId
  );

  // Identify raw eligible indices (unfolded, unprotected, non-elided)
  const eligible = new Array<boolean>(activeNodes.length).fill(false);
  for (let i = 0; i < activeNodes.length; i++) {
    const node = activeNodes[i]!;
    if (protectedEntryIds.has(node.entryId)) continue;
    if (blockByNodeIndex.has(i)) continue;
    if (elidedIndices.has(i)) continue;
    eligible[i] = true;
  }

  // Ensure any tool group with a non-eligible member is fully ineligible so runs stay I3-valid
  for (let i = 0; i < activeNodes.length; i++) {
    if (!eligible[i]) continue;
    const g = groupByNodeIndex.get(i);
    if (g && g.allIndices.some((gi) => !eligible[gi])) {
      for (const gi of g.allIndices) {
        eligible[gi] = false;
      }
    }
  }

  const ranges: CandidateRange[] = [];
  let i = 0;
  while (i < activeNodes.length) {
    if (!eligible[i]) {
      i += 1;
      continue;
    }
    const startIdx = i;
    while (i < activeNodes.length && eligible[i]) {
      i += 1;
    }
    const endIdx = i - 1;
    const sliceNodes = activeNodes.slice(startIdx, endIdx + 1);
    const msgs = sliceNodes.map((n) => n.message);
    const breakdown = buildContentBreakdown(msgs);

    let occurredStart = Number.POSITIVE_INFINITY;
    let occurredEnd = 0;
    for (const n of sliceNodes) {
      if (n.timestamp > 0) {
        if (n.timestamp < occurredStart) occurredStart = n.timestamp;
        if (n.timestamp > occurredEnd) occurredEnd = n.timestamp;
      }
    }
    if (!Number.isFinite(occurredStart)) occurredStart = 0;

    ranges.push({
      startRef: sliceNodes[0]!.ref,
      endRef: sliceNodes[sliceNodes.length - 1]!.ref,
      startEntryId: sliceNodes[0]!.entryId,
      endEntryId: sliceNodes[sliceNodes.length - 1]!.entryId,
      startNodeIndex: startIdx,
      endNodeIndex: endIdx,
      messageCount: sliceNodes.length,
      tokens: breakdown.totalTokens,
      breakdown,
      occurredStart,
      occurredEnd,
    });
  }

  return ranges;
}

// ============================================================================
// Three-Strike Circuit Breaker
// ============================================================================

export const CIRCUIT_BREAKER_DECAY_MS = 10 * 60 * 1000; // 10 minutes
export const CIRCUIT_BREAKER_MAX_STRIKES = 3;
export const CIRCUIT_BREAKER_RANGE_MAX_FAILS = 2;
export const CIRCUIT_BREAKER_UNLOCK_NET_SAVINGS = 500;

export function createCircuitBreaker(): CircuitBreakerState {
  return {
    consecutiveFailures: 0,
    trippedAtMs: null,
    emergencyRescueUsed: false,
    rangeFailCounts: new Map(),
  };
}

export function resetCircuitBreaker(cb: CircuitBreakerState): void {
  cb.consecutiveFailures = 0;
  cb.trippedAtMs = null;
  cb.emergencyRescueUsed = false;
  cb.rangeFailCounts.clear();
}

export function recordCompressFailure(
  cb: CircuitBreakerState,
  rangeKeys: readonly string[],
  nowMs = Date.now()
): void {
  cb.consecutiveFailures += 1;
  for (const key of rangeKeys) {
    cb.rangeFailCounts.set(key, (cb.rangeFailCounts.get(key) ?? 0) + 1);
  }
  if (cb.consecutiveFailures >= CIRCUIT_BREAKER_MAX_STRIKES && cb.trippedAtMs === null) {
    cb.trippedAtMs = nowMs;
  }
}

export function recordCompressSuccess(
  cb: CircuitBreakerState,
  netSavedTokens: number
): void {
  if (netSavedTokens >= CIRCUIT_BREAKER_UNLOCK_NET_SAVINGS) {
    resetCircuitBreaker(cb);
  } else {
    // Small/zero net savings doesn't unlock a tripped breaker, but clears consecutive failure streak if untripped
    if (cb.trippedAtMs === null && netSavedTokens > 0) {
      cb.consecutiveFailures = 0;
    }
  }
}

export function isRangeBlockedByFailureGuard(
  cb: CircuitBreakerState,
  rangeKey: string
): boolean {
  return (cb.rangeFailCounts.get(rangeKey) ?? 0) >= CIRCUIT_BREAKER_RANGE_MAX_FAILS;
}

export function isCircuitBreakerBlockingNudge(
  cb: CircuitBreakerState,
  isEmergencyZone: boolean,
  nowMs = Date.now()
): { blocked: boolean; consumeEmergencyRescue: boolean } {
  if (cb.trippedAtMs === null) {
    return { blocked: false, consumeEmergencyRescue: false };
  }
  // 10-minute natural decay
  if (nowMs - cb.trippedAtMs >= CIRCUIT_BREAKER_DECAY_MS) {
    resetCircuitBreaker(cb);
    return { blocked: false, consumeEmergencyRescue: false };
  }
  // Single emergency rescue when >= 95%
  if (isEmergencyZone && !cb.emergencyRescueUsed) {
    return { blocked: false, consumeEmergencyRescue: true };
  }
  return { blocked: true, consumeEmergencyRescue: false };
}
