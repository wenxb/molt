import { isHumanUserMessage } from "./branch-align.ts";
import {
  cloneWithoutSymbols,
  getConsumedCompressCallId,
  getPureCompressCallId,
  getPureCompressCarrierCallId,
} from "./state.ts";
import { stampMessageInPlace } from "./stamping.ts";
import {
  estimateMessageTokens,
  formatOccurredRange,
  formatTokens,
} from "./tokens.ts";
import type {
  AgentMessage,
  AlignmentResult,
  LiveFoldBlock,
  ReplayedBranchState,
  ToolCallContentBlock,
} from "./types.ts";

/**
 * Render deterministic text for an active Fold Block.
 * Purely derived from persisted block fields — never reads live messages or Date.now().
 */
export function renderFoldBlockText(block: LiveFoldBlock): string {
  const occurred = formatOccurredRange(block.occurredStart, block.occurredEnd);
  const topicPart =
    block.topic && block.topic.trim().length > 0
      ? ` | ${block.topic.trim()}`
      : "";
  const header = `[Folded Context ${block.blockId} | Tier ${block.tier} | ${block.startRef}..${block.endRef}${topicPart} | Occurred: ${occurred} | ${formatTokens(block.compressedTokens)} -> ${formatTokens(block.summaryTokens)} tok]`;
  const footer = `[End ${block.blockId} — use search_folded or decompress("${block.blockId}") only if exact historical details are needed.]`;
  return `${header}\n${block.summary}\n${footer}`;
}

/**
 * Mutate `anchor` IN-PLACE into a Fold Block so omp's hidden Symbol
 * `ZYt = Symbol("agent.message.contextHistoryIndex")` is 100% preserved!
 * - Deletes only own enumerable string keys via `Object.keys(anchor)`.
 * - Sets fixed `timestamp = block.createdAt` so WeakMap #B hash stabilizes on Turn +2.
 */
export function mutateIntoFoldBlockInPlace(
  anchor: AgentMessage,
  block: LiveFoldBlock
): AgentMessage {
  for (const key of Object.keys(anchor)) {
    delete (anchor as Record<string, unknown>)[key];
  }
  anchor.role = "user";
  anchor.attribution = "agent";
  anchor.synthetic = true;
  anchor.timestamp = block.createdAt;
  anchor.content = [{ type: "text", text: renderFoldBlockText(block) }];
  return anchor;
}

export interface ToolPairingIssues {
  orphanToolResultIds: Set<string>;
  orphanMissingIdMessages: Set<AgentMessage>;
  unansweredToolCallIds: Set<string>;
  firstReason?: string;
}

/**
 * O(N) scan collecting all toolCall / toolResult pairing anomalies in `messages`.
 */
export function collectToolPairingIssues(
  messages: readonly AgentMessage[]
): ToolPairingIssues {
  const pendingCallIds = new Map<string, number>();
  const seenCallIds = new Set<string>();
  const orphanToolResultIds = new Set<string>();
  const orphanMissingIdMessages = new Set<AgentMessage>();
  let firstReason: string | undefined;

  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]!;
    if (msg.excludeFromContext === true) continue;

    if (msg.role === "assistant" && Array.isArray(msg.content)) {
      for (const b of msg.content) {
        if (b && typeof b === "object" && b.type === "toolCall") {
          const id = (b as ToolCallContentBlock).id;
          if (typeof id === "string" && id.length > 0) {
            pendingCallIds.set(id, i);
            seenCallIds.add(id);
          }
        }
      }
    } else if (msg.role === "toolResult") {
      const id = msg.toolCallId;
      if (typeof id !== "string" || id.length === 0 || !seenCallIds.has(id)) {
        if (typeof id === "string" && id.length > 0) {
          orphanToolResultIds.add(id);
        } else {
          orphanMissingIdMessages.add(msg);
        }
        if (!firstReason) {
          firstReason = `Orphan toolResult at index ${i} (toolCallId=${String(id)})`;
        }
      } else {
        pendingCallIds.delete(id);
      }
    }
  }

  const unansweredToolCallIds = new Set<string>();
  for (const [id, idx] of pendingCallIds) {
    unansweredToolCallIds.add(id);
    if (!firstReason) {
      firstReason = `Unanswered toolCall ${id} at index ${idx}`;
    }
  }

  return {
    orphanToolResultIds,
    orphanMissingIdMessages,
    unansweredToolCallIds,
    firstReason,
  };
}

/**
 * Verify that `messages` contains no NEW toolCall/toolResult pairing issues
 * beyond pre-existing anomalies already present in `baseline` (e.g. an orphan
 * synthetic `toolResult` left behind when omp's `Wp()` skips a `retryRecovery`
 * error assistant).
 */
export function hasNoNewPairingIssues(
  messages: readonly AgentMessage[],
  baseline: ToolPairingIssues
): boolean {
  const issues = collectToolPairingIssues(messages);
  for (const id of issues.orphanToolResultIds) {
    if (!baseline.orphanToolResultIds.has(id)) {
      return false;
    }
  }
  for (const msg of issues.orphanMissingIdMessages) {
    if (!baseline.orphanMissingIdMessages.has(msg)) {
      return false;
    }
  }
  for (const id of issues.unansweredToolCallIds) {
    if (!baseline.unansweredToolCallIds.has(id)) {
      return false;
    }
  }
  return true;
}

/**
 * O(N) safety verification for toolCall / toolResult pairing invariant (I3).
 * Guarantees every toolResult in `messages` pairs with a preceding assistant toolCall,
 * and every assistant toolCall has its matching toolResult ahead.
 */
export function assertValidToolPairing(messages: readonly AgentMessage[]): {
  valid: boolean;
  reason?: string;
} {
  const issues = collectToolPairingIssues(messages);
  if (
    issues.orphanToolResultIds.size > 0 ||
    issues.orphanMissingIdMessages.size > 0 ||
    issues.unansweredToolCallIds.size > 0
  ) {
    return { valid: false, reason: issues.firstReason };
  }
  return { valid: true };
}

export interface FoldViewResult {
  messages: AgentMessage[];
  foldedBlockIds: string[];
  elidedCarrierCallIds: string[];
  retainedCarrierCallIds: string[];
  retainedTailCarrierTokens: number;
  unfoldedPrunedEntryIds: Set<string>;
  pairingFallbackTriggered: boolean;
}

function clonePreservingSymbols<T extends AgentMessage>(msg: T): T {
  const copy = cloneWithoutSymbols(msg);
  for (const sym of Object.getOwnPropertySymbols(msg)) {
    (copy as unknown as Record<symbol, unknown>)[sym] = (
      msg as unknown as Record<symbol, unknown>
    )[sym];
  }
  return copy;
}

function restoreMessageInPlace(
  target: AgentMessage,
  snapshot: AgentMessage
): void {
  for (const key of Object.keys(target)) {
    delete target[key];
  }
  for (const sym of Object.getOwnPropertySymbols(target)) {
    Reflect.deleteProperty(target, sym);
  }
  Object.assign(target, snapshot);
  for (const sym of Object.getOwnPropertySymbols(snapshot)) {
    (target as unknown as Record<symbol, unknown>)[sym] = (
      snapshot as unknown as Record<symbol, unknown>
    )[sym];
  }
}

function stripSymbolsInPlace(target: AgentMessage): void {
  for (const sym of Object.getOwnPropertySymbols(target)) {
    Reflect.deleteProperty(target, sym);
  }
}

/**
 * Construct the outbound message view in-place from `event.messages`:
 * 1. Replace each active Fold Block's covered span by mutating `o[startIdx]` in-place (preserving `ZYt`).
 * 2. Stamp remaining non-folded inbound messages in-place with `[mXXXX] `.
 * 3. Elide whitelisted pure `compress` carrier pairs `(A, TR)` from all historical folds (with trailing assistant guard).
 * 4. Run O(N) `assertValidToolPairing` safety net before returning.
 */
export function buildFoldedView(
  eventMessages: AgentMessage[],
  alignment: AlignmentResult,
  branchState: ReplayedBranchState
): FoldViewResult {
  const msgCount = eventMessages.length;
  // Snapshot any pre-existing pairing anomalies in `eventMessages` BEFORE in-place
  // folding so host-originated orphans (e.g. omp Wp() skipping a `retryRecovery`
  // error assistant while leaving its synthetic toolResult) never cause molt to
  // panic-unfold healthy fold blocks.
  const baselineIssues = collectToolPairingIssues(eventMessages);
  const removed = new Uint8Array(msgCount); // 1 = splice out
  const foldedAnchorIndices = new Set<number>();
  const foldedBlockIds: string[] = [];

  // Map entryId -> msgIndex in eventMessages
  const msgIndexByEntryId = new Map<string, number>();
  for (const slot of alignment.slots) {
    if (slot.kind === "matched" && slot.entryId) {
      msgIndexByEntryId.set(slot.entryId, slot.msgIndex);
    }
  }

  // Step 1: Identify active block spans in eventMessages (resolve all spans before mutating)
  interface BlockPlacement {
    block: LiveFoldBlock;
    startIdx: number;
    endIdx: number;
  }
  const placements: BlockPlacement[] = [];
  for (const block of branchState.activeBlocks) {
    let minIdx = Number.POSITIVE_INFINITY;
    let maxIdx = -1;

    for (const eid of block.effectiveEntryIds) {
      const mIdx = msgIndexByEntryId.get(eid);
      if (mIdx !== undefined) {
        if (mIdx < minIdx) minIdx = mIdx;
        if (mIdx > maxIdx) maxIdx = mIdx;
      }
    }
    // Also check explicit startEntryId / endEntryId
    const sIdx = msgIndexByEntryId.get(block.startEntryId);
    const eIdx = msgIndexByEntryId.get(block.endEntryId);
    if (sIdx !== undefined) {
      if (sIdx < minIdx) minIdx = sIdx;
      if (sIdx > maxIdx) maxIdx = sIdx;
    }
    if (eIdx !== undefined) {
      if (eIdx < minIdx) minIdx = eIdx;
      if (eIdx > maxIdx) maxIdx = eIdx;
    }

    if (minIdx <= maxIdx && Number.isFinite(minIdx)) {
      placements.push({ block, startIdx: minIdx, endIdx: maxIdx });
    }
  }

  // Sort placements by startIdx and guard against any unexpected overlap
  placements.sort((a, b) => a.startIdx - b.startIdx);
  let lastOccupiedEnd = -1;
  const validPlacements: BlockPlacement[] = [];
  for (const p of placements) {
    if (p.startIdx <= lastOccupiedEnd) continue;
    validPlacements.push(p);
    lastOccupiedEnd = p.endIdx;
  }

  // Save pre-fold snapshots of anchor messages (preserving ZYt Symbols) before in-place mutation
  // so Step 5 can fall back cleanly to an unfolded stamped view if a placement ever breaks tool pairing.
  const preFoldAnchors = new Map<number, AgentMessage>();
  for (const p of validPlacements) {
    preFoldAnchors.set(
      p.startIdx,
      clonePreservingSymbols(eventMessages[p.startIdx]!)
    );
  }

  // Apply active blocks in-place on o[startIdx] (preserving ZYt)
  for (const p of validPlacements) {
    mutateIntoFoldBlockInPlace(eventMessages[p.startIdx]!, p.block);
    foldedAnchorIndices.add(p.startIdx);
    foldedBlockIds.push(p.block.blockId);
    for (let k = p.startIdx + 1; k <= p.endIdx; k++) {
      removed[k] = 1;
    }
  }

  // Step 2: Stamp all non-folded, non-removed messages in-place & collect unfolded pruned entry IDs
  const unfoldedPrunedEntryIds = new Set<string>();
  for (const slot of alignment.slots) {
    if (removed[slot.msgIndex] === 1) continue;
    if (foldedAnchorIndices.has(slot.msgIndex)) continue;
    if (slot.kind === "matched" || slot.kind === "unpersisted") {
      if (slot.ref) {
        stampMessageInPlace(eventMessages[slot.msgIndex]!, slot.ref);
      }
      if (
        slot.kind === "matched" &&
        slot.entryId &&
        eventMessages[slot.msgIndex]?.prunedAt !== undefined
      ) {
        unfoldedPrunedEntryIds.add(slot.entryId);
      }
    }
  }

  // Step 3: Elide settled pure `compress` carrier pairs (H1 & M2), co-elide
  // resolved preceding failed compress attempts `(A_err, TR_err)` (F1), and
  // retain active-tail `(A_ok, TR_ok)` for one turn cloned without `ZYt` (F1).
  const elidedCarrierCallIds: string[] = [];
  const retainedCarrierCallIds: string[] = [];
  const retainedOrigIndices = new Set<number>();

  if (branchState.consumedCompressCallIds.size > 0) {
    const survivingIndices: number[] = [];
    for (let i = 0; i < msgCount; i++) {
      if (removed[i] === 0) survivingIndices.push(i);
    }

    // Build toolResult lookup among surviving indices
    const survivingToolResultPos = new Map<string, number>();
    for (let pos = 0; pos < survivingIndices.length; pos++) {
      const m = eventMessages[survivingIndices[pos]!]!;
      if (m.role === "toolResult" && typeof m.toolCallId === "string") {
        survivingToolResultPos.set(m.toolCallId, pos);
      }
    }

    // Check whether a non-compress assistant reply, shell execution, or new human user
    // message exists after `resPos` (meaning the model has already seen `TR_ok`).
    const hasSettlingMessageAfter = (resPos: number): boolean => {
      for (let k = resPos + 1; k < survivingIndices.length; k++) {
        const m = eventMessages[survivingIndices[k]!]!;
        if (m.excludeFromContext === true) continue;
        if (isHumanUserMessage(m)) return true;
        if (m.role === "bashExecution" || m.role === "pythonExecution") {
          return true;
        }
        if (
          m.role === "assistant" &&
          m.stopReason !== "error" &&
          m.stopReason !== "aborted" &&
          getPureCompressCallId(m) === null
        ) {
          return true;
        }
      }
      return false;
    };

    const elidedPos = new Set<number>();
    for (let pos = 0; pos < survivingIndices.length; pos++) {
      const origIdx = survivingIndices[pos]!;
      if (foldedAnchorIndices.has(origIdx)) continue;
      const msg = eventMessages[origIdx]!;

      const consumedCallId = getConsumedCompressCallId(
        msg,
        branchState.consumedCompressCallIds
      );
      if (!consumedCallId) continue;

      const resPos = survivingToolResultPos.get(consumedCallId);
      if (resPos === undefined || resPos <= pos) continue;
      const resOrigIdx = survivingIndices[resPos]!;
      const resMsg = eventMessages[resOrigIdx]!;
      if (resMsg.isError === true) continue;

      // F1 Part 2: Immediately co-elide any failed pure compress attempts `(A_err, TR_err)`
      // sitting directly before this succeeded compress in the same turn retry chain.
      let k = pos - 1;
      while (k >= 0) {
        const kOrigIdx = survivingIndices[k]!;
        if (
          elidedPos.has(k) ||
          eventMessages[kOrigIdx]?.excludeFromContext === true
        ) {
          k -= 1;
          continue;
        }
        if (foldedAnchorIndices.has(kOrigIdx)) break;
        const trMsg = eventMessages[kOrigIdx]!;
        if (
          trMsg.role === "toolResult" &&
          trMsg.isError === true &&
          typeof trMsg.toolCallId === "string" &&
          trMsg.toolCallId.length > 0
        ) {
          let aPos = k - 1;
          while (
            aPos >= 0 &&
            (elidedPos.has(aPos) ||
              eventMessages[survivingIndices[aPos]!]?.excludeFromContext === true)
          ) {
            aPos -= 1;
          }
          if (aPos >= 0 && !foldedAnchorIndices.has(survivingIndices[aPos]!)) {
            const aOrigIdx = survivingIndices[aPos]!;
            const errCallId = getPureCompressCallId(eventMessages[aOrigIdx]!);
            if (errCallId !== null && errCallId === trMsg.toolCallId) {
              elidedPos.add(aPos);
              elidedPos.add(k);
              removed[aOrigIdx] = 1;
              removed[kOrigIdx] = 1;
              elidedCarrierCallIds.push(errCallId);
              k = aPos - 1;
              continue;
            }
          }
        }
        break;
      }

      // Only pure standalone compress carriers may be elided / tail-cloned (M2 whitelist)
      const pureCallId = getPureCompressCarrierCallId(
        msg,
        branchState.consumedCompressCallIds
      );
      if (!pureCallId) continue;

      // F1 Part 1: If no settling message (non-compress assistant or new human user)
      // follows `TR_ok`, retain `(A_ok, TR_ok)` for this single active turn and clone
      // both without `ZYt` so Anthropic places `cache_control` right before `A_ok`.
      if (!hasSettlingMessageAfter(resPos)) {
        retainedOrigIndices.add(origIdx);
        retainedOrigIndices.add(resOrigIdx);
        retainedCarrierCallIds.push(pureCallId);
        continue;
      }

      // M2 tail assistant guard:
      // Check if eliding (pos, resPos) would leave the last surviving non-excluded message as role==="assistant"
      let lastRemainingPos = survivingIndices.length - 1;
      while (
        lastRemainingPos >= 0 &&
        (lastRemainingPos === pos ||
          lastRemainingPos === resPos ||
          elidedPos.has(lastRemainingPos) ||
          eventMessages[survivingIndices[lastRemainingPos]!]?.excludeFromContext === true)
      ) {
        lastRemainingPos -= 1;
      }
      const isAtVeryEnd =
        resPos === survivingIndices.length - 1 ||
        survivingIndices
          .slice(resPos + 1)
          .every(
            (idx, off) =>
              elidedPos.has(resPos + 1 + off) ||
              eventMessages[idx]?.excludeFromContext === true
          );
      if (
        isAtVeryEnd &&
        lastRemainingPos >= 0 &&
        eventMessages[survivingIndices[lastRemainingPos]!]?.role === "assistant"
      ) {
        retainedOrigIndices.add(origIdx);
        retainedOrigIndices.add(resOrigIdx);
        retainedCarrierCallIds.push(pureCallId);
        continue;
      }

      elidedPos.add(pos);
      elidedPos.add(resPos);
      removed[origIdx] = 1;
      removed[resOrigIdx] = 1;
      elidedCarrierCallIds.push(pureCallId);
    }
  }

  // Step 4: Build resulting message array preserving exact object references (and ZYt Symbols)
  // except active-tail retained compress carriers which are cloned without Symbols (perCallContext=true).
  let retainedTailCarrierTokens = 0;
  const result: AgentMessage[] = [];
  for (let i = 0; i < msgCount; i++) {
    if (removed[i] === 0) {
      const m = eventMessages[i]!;
      if (retainedOrigIndices.has(i)) {
        retainedTailCarrierTokens += estimateMessageTokens(m);
        result.push(cloneWithoutSymbols(m));
      } else {
        result.push(m);
      }
    }
  }

  // Step 5: O(N) Tool-Pairing I3 safety assertion (relative to pre-fold baseline)
  if (!hasNoNewPairingIssues(result, baselineIssues)) {
    // Tier-1 fallback: if carrier elision caused an unexpected pairing issue, rebuild keeping fold blocks without carrier elision
    if (elidedCarrierCallIds.length > 0) {
      const noElisionResult: AgentMessage[] = [];
      for (let i = 0; i < msgCount; i++) {
        let insideFoldTail = false;
        for (const p of validPlacements) {
          if (i > p.startIdx && i <= p.endIdx) {
            insideFoldTail = true;
            break;
          }
        }
        if (!insideFoldTail) {
          noElisionResult.push(eventMessages[i]!);
        }
      }
      if (hasNoNewPairingIssues(noElisionResult, baselineIssues)) {
        return {
          messages: noElisionResult,
          foldedBlockIds,
          elidedCarrierCallIds: [],
          retainedCarrierCallIds: [],
          retainedTailCarrierTokens: 0,
          unfoldedPrunedEntryIds,
          pairingFallbackTriggered: true,
        };
      }
    }

    // Tier-1.5 fallback: surgical per-block isolation. Identify ONLY the fold placement(s)
    // that split a valid (toolCall, toolResult) pair across their boundary, unfold only
    // those offending block(s), and keep all other healthy fold blocks intact.
    if (validPlacements.length > 1) {
      const callAssistantIdx = new Map<string, number>();
      const callResultIndices = new Map<string, number[]>();
      for (let i = 0; i < msgCount; i++) {
        const origMsg = preFoldAnchors.get(i) ?? eventMessages[i]!;
        if (origMsg.excludeFromContext === true) continue;
        if (origMsg.role === "assistant" && Array.isArray(origMsg.content)) {
          for (const b of origMsg.content) {
            if (b && typeof b === "object" && b.type === "toolCall") {
              const id = (b as ToolCallContentBlock).id;
              if (typeof id === "string" && id.length > 0) {
                callAssistantIdx.set(id, i);
              }
            }
          }
        } else if (
          origMsg.role === "toolResult" &&
          typeof origMsg.toolCallId === "string" &&
          origMsg.toolCallId.length > 0
        ) {
          const list = callResultIndices.get(origMsg.toolCallId) ?? [];
          list.push(i);
          callResultIndices.set(origMsg.toolCallId, list);
        }
      }

      const offendingBlockIds = new Set<string>();
      for (const p of validPlacements) {
        for (let i = p.startIdx; i <= p.endIdx; i++) {
          const origMsg = preFoldAnchors.get(i) ?? eventMessages[i]!;
          if (origMsg.excludeFromContext === true) continue;
          if (origMsg.role === "assistant" && Array.isArray(origMsg.content)) {
            for (const b of origMsg.content) {
              if (b && typeof b === "object" && b.type === "toolCall") {
                const id = (b as ToolCallContentBlock).id;
                if (typeof id !== "string" || id.length === 0) continue;
                const resList = callResultIndices.get(id);
                if (
                  resList &&
                  resList.some((rIdx) => rIdx < p.startIdx || rIdx > p.endIdx)
                ) {
                  offendingBlockIds.add(p.block.blockId);
                }
              }
            }
          } else if (
            origMsg.role === "toolResult" &&
            typeof origMsg.toolCallId === "string" &&
            origMsg.toolCallId.length > 0
          ) {
            const aIdx = callAssistantIdx.get(origMsg.toolCallId);
            if (aIdx !== undefined && (aIdx < p.startIdx || aIdx > p.endIdx)) {
              offendingBlockIds.add(p.block.blockId);
            }
          }
        }
      }

      if (
        offendingBlockIds.size > 0 &&
        offendingBlockIds.size < validPlacements.length
      ) {
        const survivingPlacements = validPlacements.filter(
          (p) => !offendingBlockIds.has(p.block.blockId)
        );
        const offendingPlacements = validPlacements.filter((p) =>
          offendingBlockIds.has(p.block.blockId)
        );

        // Restore ONLY offending block anchors in-place (preserving ZYt)
        for (const p of offendingPlacements) {
          const snap = preFoldAnchors.get(p.startIdx);
          if (snap) {
            restoreMessageInPlace(eventMessages[p.startIdx]!, snap);
          }
        }

        const isolatedRemoved = new Uint8Array(msgCount);
        const survivingAnchorSet = new Set<number>();
        for (const p of survivingPlacements) {
          survivingAnchorSet.add(p.startIdx);
          for (let k = p.startIdx + 1; k <= p.endIdx; k++) {
            isolatedRemoved[k] = 1;
          }
        }

        const isolatedResult: AgentMessage[] = [];
        for (let i = 0; i < msgCount; i++) {
          if (isolatedRemoved[i] === 0) {
            isolatedResult.push(eventMessages[i]!);
          }
        }

        if (hasNoNewPairingIssues(isolatedResult, baselineIssues)) {
          const isolatedPrunedEntryIds = new Set<string>();
          for (const slot of alignment.slots) {
            if (isolatedRemoved[slot.msgIndex] === 1) continue;
            if (survivingAnchorSet.has(slot.msgIndex)) continue;
            if (slot.kind === "matched" || slot.kind === "unpersisted") {
              if (slot.ref) {
                stampMessageInPlace(eventMessages[slot.msgIndex]!, slot.ref);
              }
              if (
                slot.kind === "matched" &&
                slot.entryId &&
                eventMessages[slot.msgIndex]?.prunedAt !== undefined
              ) {
                isolatedPrunedEntryIds.add(slot.entryId);
              }
            }
          }

          return {
            messages: isolatedResult,
            foldedBlockIds: survivingPlacements.map((p) => p.block.blockId),
            elidedCarrierCallIds: [],
            retainedCarrierCallIds: [],
            retainedTailCarrierTokens: 0,
            unfoldedPrunedEntryIds: isolatedPrunedEntryIds,
            pairingFallbackTriggered: true,
          };
        }
      }
    }

    // Tier-2 fallback: restore all pre-fold anchor messages in-place (preserving ZYt) and return
    // the full unfolded, stamped view so molt never introduces an orphan toolCall / toolResult.
    for (const [anchorIdx, snap] of preFoldAnchors) {
      restoreMessageInPlace(eventMessages[anchorIdx]!, snap);
    }
    const fallbackPrunedEntryIds = new Set<string>();
    for (const slot of alignment.slots) {
      if (slot.kind === "matched" || slot.kind === "unpersisted") {
        if (slot.ref) {
          stampMessageInPlace(eventMessages[slot.msgIndex]!, slot.ref);
        }
        if (
          slot.kind === "matched" &&
          slot.entryId &&
          eventMessages[slot.msgIndex]?.prunedAt !== undefined
        ) {
          fallbackPrunedEntryIds.add(slot.entryId);
        }
      }
    }
    return {
      messages: [...eventMessages],
      foldedBlockIds: [],
      elidedCarrierCallIds: [],
      retainedCarrierCallIds: [],
      retainedTailCarrierTokens: 0,
      unfoldedPrunedEntryIds: fallbackPrunedEntryIds,
      pairingFallbackTriggered: true,
    };
  }

  // Strip ZYt from the discarded `o[i]` slots of active-tail retained carriers so omp's
  // `emitContext` never re-attaches `ZYt` onto `cloneWithoutSymbols(m)` when `result.length === eventMessages.length`.
  for (const idx of retainedOrigIndices) {
    stripSymbolsInPlace(eventMessages[idx]!);
  }

  return {
    messages: result,
    foldedBlockIds,
    elidedCarrierCallIds,
    retainedCarrierCallIds,
    retainedTailCarrierTokens,
    unfoldedPrunedEntryIds,
    pairingFallbackTriggered: false,
  };
}
