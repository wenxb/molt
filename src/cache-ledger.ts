import { fnv1a32 } from "./branch-align.ts";
import { extractPromptTokensFromUsage } from "./economics.ts";
import {
  estimateMessageTokens,
  estimateTextTokens,
  formatTokens,
} from "./tokens.ts";
import type {
  AgentMessage,
  BlockTier,
  CacheHealthAlert,
  CachePrefixDriftInfo,
  CacheTurnRecord,
  ContentBlock,
  FoldEconomicsEntry,
  ImageContentBlock,
  MessageUsage,
  PricingMultipliers,
  ToolCallContentBlock,
} from "./types.ts";

export const MAX_LEDGER_TURNS = 2_000;
export const FOLD_COOLING_WINDOW_TURNS = 4;
export const PREFIX_DRIFT_ALERT_STREAK = 2;
export const CACHE_FROZEN_ALERT_STREAK = 3;
export const UPSTREAM_DROP_ALERT_STREAK = 3;

export interface OutboundSignature {
  messageFingerprints: string[];
  messageTokenWeights: number[];
  messageRoles?: string[];
  messageIndices?: number[];
  messagePrunedFlags?: boolean[];
  segmentTransientFlags?: boolean[];
  systemPromptHash: string;
  overheadTokens?: number;
  transientTailTokens?: number;
  modelKey: string;
  sentAtMs: number;
}

const VOLATILE_BLOCK_KEYS = new Set([
  "partialArgs",
  "partialJson",
  "streamIndex",
  "duration",
  "index",
  "completedAt",
  "contextSnapshot",
  "upstreamProvider",
  "usage",
  "cost",
  "disabledFeatures",
  "toolCallAbortMessages",
  "errorMessage",
]);

function projectWireContentBlock(block: ContentBlock): Record<string, unknown> {
  if (block.type === "text") {
    return {
      type: "text",
      text: typeof block.text === "string" ? block.text : "",
    };
  }
  if (block.type === "thinking") {
    const thinking =
      typeof block.thinking === "string"
        ? block.thinking
        : typeof block.text === "string"
          ? block.text
          : "";
    const sig =
      typeof block.thinkingSignature === "string"
        ? block.thinkingSignature
        : typeof block.signature === "string"
          ? block.signature
          : undefined;
    return sig !== undefined
      ? { type: "thinking", thinking, signature: sig }
      : { type: "thinking", thinking };
  }
  if (block.type === "redactedThinking" || block.type === "redacted_thinking") {
    return {
      type: block.type,
      data: typeof block.data === "string" ? block.data : "",
    };
  }
  if (block.type === "toolCall") {
    const tc = block as ToolCallContentBlock;
    return {
      type: "toolCall",
      id: typeof tc.id === "string" ? tc.id : "",
      name: typeof tc.name === "string" ? tc.name : "",
      arguments: tc.arguments,
    };
  }
  if (block.type === "image") {
    const img = block as ImageContentBlock;
    const rawData =
      typeof img.data === "string"
        ? img.data
        : typeof img.source?.data === "string"
          ? img.source.data
          : undefined;
    return {
      type: "image",
      mimeType: img.mimeType ?? img.mediaType ?? img.source?.media_type,
      url: img.url ?? img.source?.url,
      dataHash: rawData !== undefined ? fnv1a32(rawData) : undefined,
    };
  }

  const out: Record<string, unknown> = { type: block.type };
  for (const key of Object.keys(block)) {
    if (key === "type" || VOLATILE_BLOCK_KEYS.has(key)) continue;
    out[key] = block[key];
  }
  return out;
}

function projectWireMessage(
  m: AgentMessage,
  contentOverride?: string | ContentBlock[]
): Record<string, unknown> {
  const rawContent = contentOverride !== undefined ? contentOverride : m.content;
  let content: unknown;
  if (typeof rawContent === "string") {
    content = rawContent;
  } else if (Array.isArray(rawContent)) {
    const projected: Record<string, unknown>[] = [];
    for (const b of rawContent) {
      if (b && typeof b === "object") {
        projected.push(projectWireContentBlock(b));
      }
    }
    content = projected;
  }

  const out: Record<string, unknown> = { role: m.role };
  if (content !== undefined) out.content = content;
  if (m.toolCallId !== undefined) out.toolCallId = m.toolCallId;
  if (m.toolName !== undefined) out.toolName = m.toolName;
  if (m.isError === true) out.isError = true;
  if (m.command !== undefined) out.command = m.command;
  if (m.output !== undefined) out.output = m.output;
  if (m.summary !== undefined) out.summary = m.summary;
  if (m.customType !== undefined) out.customType = m.customType;
  if (m.files !== undefined) out.files = m.files;
  if (m.prunedAt !== undefined) out.prunedAt = m.prunedAt;
  return out;
}

function isStandaloneTransientNudgeMessage(m: AgentMessage): boolean {
  if (m.role !== "user" || m.synthetic !== true) return false;
  if (typeof m.content === "string") {
    return m.content.trimStart().startsWith("<molt-nudge>");
  }
  if (Array.isArray(m.content) && m.content.length > 0) {
    return m.content.every(
      (b) =>
        b &&
        typeof b === "object" &&
        b.type === "text" &&
        typeof b.text === "string" &&
        b.text.trimStart().startsWith("<molt-nudge>")
    );
  }
  return false;
}

/**
 * F4: Compute pure wire-projected fingerprints immune to omp post-turn runtime metadata
 * (`completedAt`, `contextSnapshot`, `upstreamProvider`, `usage`, `cost`, `disabledFeatures`,
 * `toolCallAbortMessages`, etc.). Also splits an inline trailing `<molt-nudge>` block on a
 * `toolResult` into a separate tail fingerprint segment so LCP tracks the true cached prefix.
 */
export function computeOutboundFingerprints(
  messages: readonly AgentMessage[]
): {
  fingerprints: string[];
  weights: number[];
  roles: string[];
  indices: number[];
  prunedFlags: boolean[];
  transientFlags: boolean[];
} {
  const fingerprints: string[] = [];
  const weights: number[] = [];
  const roles: string[] = [];
  const indices: number[] = [];
  const prunedFlags: boolean[] = [];
  const transientFlags: boolean[] = [];

  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.excludeFromContext === true) continue;
    const isPruned = m.prunedAt !== undefined;

    if (
      m.role === "toolResult" &&
      Array.isArray(m.content) &&
      m.content.length >= 2
    ) {
      const lastBlock = m.content[m.content.length - 1];
      if (
        lastBlock &&
        typeof lastBlock === "object" &&
        lastBlock.type === "text" &&
        typeof lastBlock.text === "string" &&
        lastBlock.text.trimStart().startsWith("<molt-nudge>")
      ) {
        const baseContent = m.content.slice(0, -1);
        fingerprints.push(fnv1a32(JSON.stringify(projectWireMessage(m, baseContent))));
        weights.push(
          Math.max(1, estimateMessageTokens({ ...m, content: baseContent }))
        );
        roles.push(m.role);
        indices.push(i);
        prunedFlags.push(isPruned);
        transientFlags.push(false);

        fingerprints.push(
          fnv1a32(JSON.stringify({ inlineNudge: lastBlock.text }))
        );
        weights.push(Math.max(1, estimateTextTokens(lastBlock.text)));
        roles.push(m.role);
        indices.push(i);
        prunedFlags.push(false);
        transientFlags.push(true);
        continue;
      }
    }

    fingerprints.push(fnv1a32(JSON.stringify(projectWireMessage(m))));
    weights.push(Math.max(1, estimateMessageTokens(m)));
    roles.push(m.role);
    indices.push(i);
    prunedFlags.push(isPruned);
    transientFlags.push(isStandaloneTransientNudgeMessage(m));
  }
  return { fingerprints, weights, roles, indices, prunedFlags, transientFlags };
}

/**
 * Detect unexpected prefix drift between two consecutive outbound snapshots.
 * - Ignores trailing transient `<molt-nudge>` segments.
 * - Ignores intentional host pruning where `prunedAt` transitions `false -> true`.
 * - Reports exact first diverging message index & role (or `system_prompt`).
 */
export function detectOutboundPrefixDrift(
  prev: OutboundSignature | null,
  curr: OutboundSignature
): CachePrefixDriftInfo | null {
  if (!prev) return null;

  const overhead = Math.max(0, curr.overheadTokens ?? prev.overheadTokens ?? 0);
  const prevTransientFlags = prev.segmentTransientFlags;
  let prevStableLen = prev.messageFingerprints.length;
  while (prevStableLen > 0 && prevTransientFlags?.[prevStableLen - 1] === true) {
    prevStableLen -= 1;
  }

  let prevStableMessageTokens = 0;
  for (let i = 0; i < prevStableLen; i++) {
    prevStableMessageTokens += prev.messageTokenWeights[i] ?? 0;
  }

  if (prev.systemPromptHash !== curr.systemPromptHash) {
    return {
      kind: "system_prompt",
      matchedTokensBeforeDiff: 0,
      invalidatedStableTokens: overhead + prevStableMessageTokens,
    };
  }

  const minLen = Math.min(prevStableLen, curr.messageFingerprints.length);
  let matchedTokensBeforeDiff = overhead;

  for (let i = 0; i < minLen; i++) {
    if (prev.messageFingerprints[i] === curr.messageFingerprints[i]) {
      matchedTokensBeforeDiff += prev.messageTokenWeights[i] ?? 0;
      continue;
    }

    // Intentional omp host prune (`supersedeReads` / `dropUseless`): `prunedAt` flips false -> true
    if (
      prev.messagePrunedFlags?.[i] === false &&
      curr.messagePrunedFlags?.[i] === true
    ) {
      return null;
    }

    let invalidatedStableTokens = 0;
    for (let k = i; k < prevStableLen; k++) {
      invalidatedStableTokens += prev.messageTokenWeights[k] ?? 0;
    }
    return {
      kind: "message",
      messageIndex: curr.messageIndices?.[i] ?? prev.messageIndices?.[i] ?? i,
      messageRole: curr.messageRoles?.[i] ?? prev.messageRoles?.[i] ?? "unknown",
      matchedTokensBeforeDiff,
      invalidatedStableTokens,
    };
  }

  // Entire curr is strictly shorter than prev's stable non-transient prefix
  if (curr.messageFingerprints.length < prevStableLen) {
    let invalidatedStableTokens = 0;
    for (let k = minLen; k < prevStableLen; k++) {
      invalidatedStableTokens += prev.messageTokenWeights[k] ?? 0;
    }
    return {
      kind: "message",
      messageIndex: prev.messageIndices?.[minLen] ?? minLen,
      messageRole: prev.messageRoles?.[minLen] ?? "unknown",
      matchedTokensBeforeDiff,
      invalidatedStableTokens,
    };
  }

  return null;
}

export function computeWeightedLcpRatio(
  prev: OutboundSignature | null,
  curr: OutboundSignature
): number {
  if (!prev) return 0;
  if (prev.systemPromptHash !== curr.systemPromptHash) return 0;

  const overhead = Math.max(0, curr.overheadTokens ?? 0);
  if (curr.messageFingerprints.length === 0) return 1;

  const minLen = Math.min(
    prev.messageFingerprints.length,
    curr.messageFingerprints.length
  );
  let matchedWeight = overhead;
  for (let i = 0; i < minLen; i++) {
    if (prev.messageFingerprints[i] === curr.messageFingerprints[i]) {
      matchedWeight += curr.messageTokenWeights[i]!;
    } else {
      break;
    }
  }
  const totalWeight =
    overhead + curr.messageTokenWeights.reduce((a, b) => a + b, 0);
  if (totalWeight <= 0) return 1;
  return Math.min(1, Math.max(0, matchedWeight / totalWeight));
}

interface RewriteCoolingEntry {
  blockId: string;
  mutatedTurnSeq: number;
  coolingTurnsRemaining: number;
  seenPostMutationTurn: boolean;
}

export class CacheLedger {
  private turns: CacheTurnRecord[] = [];
  private folds: FoldEconomicsEntry[] = [];
  private rewriteCoolings: RewriteCoolingEntry[] = [];
  private lastMutationTurnByBlock = new Map<string, number>();
  private prevOutbound: OutboundSignature | null = null;
  private pendingOutbound: OutboundSignature | null = null;
  private branchTransitionPending = false;
  private turnCounter = 0;
  private lastSystemPromptHash = "";
  private lastSystemPromptTokens = 0;
  private seenCacheReadModels = new Set<string>();
  private consecutiveDriftTurns = 0;
  private driftSinceTurnSeq = 0;
  private consecutiveFrozenTurns = 0;
  private frozenSinceTurnSeq = 0;
  private consecutiveDropTurns = 0;
  private dropSinceTurnSeq = 0;
  private activeHealthAlert: CacheHealthAlert | null = null;
  private notifiedAlertKey: string | null = null;

  private clearHealthStreaks(): void {
    this.consecutiveDriftTurns = 0;
    this.driftSinceTurnSeq = 0;
    this.consecutiveFrozenTurns = 0;
    this.frozenSinceTurnSeq = 0;
    this.consecutiveDropTurns = 0;
    this.dropSinceTurnSeq = 0;
    this.activeHealthAlert = null;
    this.notifiedAlertKey = null;
  }

  public reset(): void {
    this.turns = [];
    this.folds = [];
    this.rewriteCoolings = [];
    this.lastMutationTurnByBlock.clear();
    this.prevOutbound = null;
    this.pendingOutbound = null;
    this.branchTransitionPending = false;
    this.turnCounter = 0;
    this.seenCacheReadModels.clear();
    this.clearHealthStreaks();
  }

  /**
   * Discard uncommitted outbound signature when a turn aborts or fails with an upstream error.
   */
  public clearPendingOutbound(): void {
    this.pendingOutbound = null;
  }

  /**
   * Re-anchor outbound LCP & cooling state across `/rewind` (`session_tree`), `/fork` (`session_branch`),
   * or manual `/compact` (`session_compact`) so pre-jump prompt sizes and abandoned cooling windows
   * never misattribute post-jump misses to dead folds or fake Upstream TTL alerts.
   */
  public onBranchTransition(): void {
    this.prevOutbound = null;
    this.pendingOutbound = null;
    this.branchTransitionPending = true;
    this.clearHealthStreaks();
    for (const f of this.folds) {
      f.coolingTurnsRemaining = 0;
    }
    for (const rc of this.rewriteCoolings) {
      rc.coolingTurnsRemaining = 0;
    }
  }

  public setSystemPromptHash(systemPrompt: string | string[] | undefined): void {
    const text = Array.isArray(systemPrompt)
      ? systemPrompt.join("\n---\n")
      : typeof systemPrompt === "string"
        ? systemPrompt
        : "";
    this.lastSystemPromptHash = fnv1a32(text);
    this.lastSystemPromptTokens = estimateTextTokens(text);
  }

  public getSystemPromptHash(): string {
    return this.lastSystemPromptHash;
  }

  public getEstimatedSystemPromptTokens(): number {
    return this.lastSystemPromptTokens;
  }

  /**
   * Called from `context` hook with the exact outbound rendered messages.
   */
  public recordOutboundContext(
    messages: readonly AgentMessage[],
    modelKey: string,
    nowMs = Date.now(),
    opts?: {
      transientTailTokens?: number;
      overheadTokens?: number;
    }
  ): { fingerprints: string[]; systemPromptHash: string } {
    const {
      fingerprints,
      weights,
      roles,
      indices,
      prunedFlags,
      transientFlags,
    } = computeOutboundFingerprints(messages);
    const overheadTokens = Math.max(
      0,
      Math.round(opts?.overheadTokens ?? this.lastSystemPromptTokens)
    );
    const transientTailTokens = Math.max(
      0,
      Math.round(opts?.transientTailTokens ?? 0)
    );
    this.pendingOutbound = {
      messageFingerprints: fingerprints,
      messageTokenWeights: weights,
      messageRoles: roles,
      messageIndices: indices,
      messagePrunedFlags: prunedFlags,
      segmentTransientFlags: transientFlags,
      systemPromptHash: this.lastSystemPromptHash,
      overheadTokens,
      transientTailTokens,
      modelKey,
      sentAtMs: nowMs,
    };
    return {
      fingerprints,
      systemPromptHash: this.lastSystemPromptHash,
    };
  }

  /**
   * Register newly created fold block(s) for post-hoc 4-turn cooling attribution & payback tracking.
   */
  public registerFold(params: {
    blockId: string;
    tier: BlockTier;
    sourceTokensS: number;
    summaryTokensSigma: number;
    prefixTokensX: number;
    pricing: PricingMultipliers;
  }): void {
    const {
      blockId,
      tier,
      sourceTokensS,
      summaryTokensSigma,
      prefixTokensX,
      pricing,
    } = params;
    const perTurnSavings = pricing.r * Math.max(0, sourceTokensS - summaryTokensSigma);
    const initialCost =
      pricing.r * Math.max(0, prefixTokensX) +
      pricing.q * Math.max(0, summaryTokensSigma);
    const initialBreakeven =
      perTurnSavings > 0 ? initialCost / perTurnSavings : Number.POSITIVE_INFINITY;

    this.lastMutationTurnByBlock.set(blockId, this.turnCounter + 1);
    this.folds.push({
      blockId,
      tier,
      foldTurnSeq: this.turnCounter + 1, // turn in which compress executed; payback starts on subsequent turns
      sourceTokensS,
      summaryTokensSigma,
      prefixTokensX,
      pricing,
      measuredRepayT: 0,
      turnsSinceFold: 0,
      coolingTurnsRemaining: FOLD_COOLING_WINDOW_TURNS,
      actualCostC1: initialCost,
      perTurnSavings,
      actualBreakevenTurns: initialBreakeven,
      netSavedTokens: 0,
      status: "REPAYING",
    });
  }

  /**
   * Register an in-place block rewrite so its post-rewrite prefix re-pay is attributed
   * to `foldRepay` instead of `ttlOrExternal`.
   */
  public registerRewrite(params: {
    blockId: string;
    newSummaryTokens: number;
    prefixTokensX: number;
    pricing: PricingMultipliers;
  }): void {
    const mutatedTurnSeq = this.turnCounter + 1;
    const existing = this.folds.find((f) => f.blockId === params.blockId);
    if (existing) {
      existing.summaryTokensSigma = params.newSummaryTokens;
      existing.prefixTokensX = params.prefixTokensX;
      existing.pricing = params.pricing;
      existing.coolingTurnsRemaining = FOLD_COOLING_WINDOW_TURNS;
      this.lastMutationTurnByBlock.set(params.blockId, mutatedTurnSeq);
    } else {
      this.rewriteCoolings.push({
        blockId: params.blockId,
        mutatedTurnSeq,
        coolingTurnsRemaining: FOLD_COOLING_WINDOW_TURNS,
        seenPostMutationTurn: false,
      });
    }
  }

  /**
   * Register a manual `/molt undo` (restoring `newSummaryTokens`), `/molt drop`, or `/molt toggle`
   * executed between turns (when `this.turnCounter` is already the last completed turn `T`)
   * so the immediate next turn (`T + 1`) attributes its prefix re-pay to `foldRepay` instead of `ttlOrExternal`.
   */
  public registerManualMutation(params: {
    blockId: string;
    newSummaryTokens?: number;
  }): void {
    const mutatedTurnSeq = this.turnCounter;
    const existing = this.folds.find((f) => f.blockId === params.blockId);
    if (params.newSummaryTokens !== undefined && existing) {
      existing.summaryTokensSigma = params.newSummaryTokens;
      existing.coolingTurnsRemaining = FOLD_COOLING_WINDOW_TURNS;
      this.lastMutationTurnByBlock.set(params.blockId, mutatedTurnSeq);
      return;
    }
    if (existing) {
      existing.coolingTurnsRemaining = 0;
    }
    this.rewriteCoolings.push({
      blockId: params.blockId,
      mutatedTurnSeq,
      coolingTurnsRemaining: FOLD_COOLING_WINDOW_TURNS,
      seenPostMutationTurn: false,
    });
  }

  /**
   * Reconcile real upstream usage at `turn_end`.
   * Strict conservation identity (v2.1 §3):
   *   cacheRead + newContent + foldRepay + modelSwitch + ttlOrExternal === prompt_t
   */
  public recordTurnUsage(params: {
    usage: MessageUsage | undefined;
    modelKey: string;
    effectiveFoldIds?: ReadonlySet<string>;
    nowMs?: number;
  }): CacheTurnRecord | null {
    const { usage, modelKey, effectiveFoldIds, nowMs = Date.now() } = params;
    const promptTokens = extractPromptTokensFromUsage(usage);
    if (promptTokens <= 0) return null;

    const wasBranchTransition = this.branchTransitionPending;
    this.branchTransitionPending = false;

    this.turnCounter += 1;
    const turnSeq = this.turnCounter;

    const currOutbound = this.pendingOutbound;
    const lcpRatio = currOutbound
      ? computeWeightedLcpRatio(this.prevOutbound, currOutbound)
      : 0;
    const prevTurn =
      this.turns.length > 0 ? this.turns[this.turns.length - 1]! : null;
    const idleMinutes =
      prevTurn !== null ? Math.max(0, (nowMs - prevTurn.timestamp) / 60_000) : 0;

    const cacheRead = Math.min(
      promptTokens,
      Math.max(0, Math.round(usage?.cacheRead ?? 0))
    );
    if (cacheRead > 0) {
      this.seenCacheReadModels.add(modelKey);
    }
    const cacheWrite = Math.max(0, Math.round(usage?.cacheWrite ?? 0));
    const uncachedInput = Math.max(0, Math.round(usage?.input ?? 0));
    const outputTokens = Math.max(0, Math.round(usage?.output ?? 0));
    const missed = Math.max(0, promptTokens - cacheRead);

    const hitRate = promptTokens > 0 ? cacheRead / promptTokens : 0;

    let newContent = 0;
    let foldRepay = 0;
    let modelSwitch = 0;
    let ttlOrExternal = 0;

    const isFoldEffective = (f: FoldEconomicsEntry): boolean =>
      effectiveFoldIds === undefined || effectiveFoldIds.has(f.blockId);

    // Active cooling folds & rewrites created BEFORE this turn (post-mutation turns)
    const activeCoolingFolds = this.folds.filter((f) => {
      if (!isFoldEffective(f)) return false;
      const lastMut = this.lastMutationTurnByBlock.get(f.blockId) ?? f.foldTurnSeq;
      return f.foldTurnSeq < turnSeq && lastMut < turnSeq && f.coolingTurnsRemaining > 0;
    });
    const activeRewriteCoolings = this.rewriteCoolings.filter(
      (rc) => rc.mutatedTurnSeq < turnSeq && rc.coolingTurnsRemaining > 0
    );

    const isImmediatePostMutation =
      activeCoolingFolds.some((f) => {
        const lastMut = this.lastMutationTurnByBlock.get(f.blockId) ?? f.foldTurnSeq;
        return f.turnsSinceFold === 0 || lastMut === turnSeq - 1;
      }) || activeRewriteCoolings.some((rc) => !rc.seenPostMutationTurn);

    // Mid-prefix shift check using measured outbound LCP ratio:
    // If prefix did not shift (lcpRatio >= 0.90) on a non-immediate turn, cache drop is upstream TTL/external.
    const prefixShifted =
      lcpRatio < 0.9 || (isImmediatePostMutation && lcpRatio < 1.0);

    const prevTransientTailTokens = this.prevOutbound?.transientTailTokens ?? 0;
    const prevStablePrompt =
      prevTurn !== null
        ? Math.max(0, prevTurn.promptTokens - prevTransientTailTokens)
        : 0;

    if (prevTurn === null || prevTurn.modelKey !== modelKey) {
      modelSwitch = missed;
    } else if (wasBranchTransition) {
      newContent = missed;
    } else {
      // F3 Part 3: Deduct previous turn's transient tail tokens (nudge / active-tail compress carrier)
      // from prevTurn.promptTokens so their removal is not misattributed to Upstream TTL.
      newContent = Math.min(
        missed,
        Math.max(0, promptTokens - prevStablePrompt)
      );
      const rem = missed - newContent;

      // v2.1 §3: only attribute remainder to foldRepay inside active cooling window when prefix shifted
      if (
        rem > 0 &&
        (activeCoolingFolds.length > 0 || activeRewriteCoolings.length > 0) &&
        prefixShifted
      ) {
        foldRepay = rem;
      } else {
        ttlOrExternal = rem;
      }
    }

    // Update all folds created prior to this turn whose token reduction remains in effect on this branch
    const postFolds = this.folds.filter(
      (f) => f.foldTurnSeq < turnSeq && isFoldEffective(f)
    );
    for (const f of this.folds) {
      if (f.foldTurnSeq < turnSeq && !isFoldEffective(f)) {
        f.coolingTurnsRemaining = 0;
      }
    }
    if (activeCoolingFolds.length > 0 && foldRepay > 0) {
      const totalSourceWeight = activeCoolingFolds.reduce(
        (acc, f) => acc + Math.max(1, f.sourceTokensS),
        0
      );
      let allocated = 0;
      for (let i = 0; i < activeCoolingFolds.length; i++) {
        const f = activeCoolingFolds[i]!;
        const share =
          i === activeCoolingFolds.length - 1
            ? foldRepay - allocated
            : Math.round((foldRepay * Math.max(1, f.sourceTokensS)) / totalSourceWeight);
        f.measuredRepayT += share;
        allocated += share;
      }
    }

    // F6: Retire cooling window early using prefix warm rate (cacheRead / min(prompt, prevStable))
    // so reading a large new file on Turn +2 doesn't dilute hitRate below 85% and keep cooling open.
    // Guard `prevStablePrompt > 0` so an overestimated transient tail never degenerates the denominator to 1.
    const prefixWarmRate =
      prevTurn !== null &&
      prevTurn.modelKey === modelKey &&
      prevStablePrompt > 0
        ? cacheRead / Math.max(1, Math.min(promptTokens, prevStablePrompt))
        : hitRate;
    const isPrefixWarmed = hitRate >= 0.85 || prefixWarmRate >= 0.85;

    for (const f of postFolds) {
      const lastMut = this.lastMutationTurnByBlock.get(f.blockId) ?? f.foldTurnSeq;
      if (lastMut < turnSeq && f.coolingTurnsRemaining > 0) {
        if (isPrefixWarmed) {
          f.coolingTurnsRemaining = 0;
        } else {
          f.coolingTurnsRemaining -= 1;
        }
      }
      f.turnsSinceFold += 1;
      // v2.1 §3: T_measured already includes summary write sigma, so DO NOT add w*sigma again!
      // ΔC1_actual = r * X + w * T_measured + q * sigma
      f.actualCostC1 =
        f.pricing.r * Math.max(0, f.prefixTokensX) +
        f.pricing.w * f.measuredRepayT +
        f.pricing.q * Math.max(0, f.summaryTokensSigma);
      f.perTurnSavings =
        f.pricing.r * Math.max(0, f.sourceTokensS - f.summaryTokensSigma);
      f.actualBreakevenTurns =
        f.perTurnSavings > 0
          ? f.actualCostC1 / f.perTurnSavings
          : Number.POSITIVE_INFINITY;

      const grossSaved =
        f.turnsSinceFold * Math.max(0, f.sourceTokensS - f.summaryTokensSigma);
      const costInCachedTokenEquiv =
        f.pricing.r > 0 ? f.actualCostC1 / f.pricing.r : Number.POSITIVE_INFINITY;
      f.netSavedTokens = Math.round(grossSaved - costInCachedTokenEquiv);
      f.status =
        Number.isFinite(f.actualBreakevenTurns) &&
        f.turnsSinceFold >= f.actualBreakevenTurns
          ? "PAID BACK"
          : "REPAYING";
    }

    for (const rc of activeRewriteCoolings) {
      rc.seenPostMutationTurn = true;
      if (isPrefixWarmed) {
        rc.coolingTurnsRemaining = 0;
      } else {
        rc.coolingTurnsRemaining -= 1;
      }
    }

    // Active cache-health & prefix-drift guard:
    // Only evaluate on steady-state same-model turns outside fold/rewrite/branch cooling windows.
    const inExpectedMutationWindow =
      prevTurn === null ||
      prevTurn.modelKey !== modelKey ||
      wasBranchTransition ||
      activeCoolingFolds.length > 0 ||
      activeRewriteCoolings.length > 0;

    let driftInfo: CachePrefixDriftInfo | undefined;
    if (inExpectedMutationWindow) {
      this.clearHealthStreaks();
    } else {
      const detectedDrift =
        currOutbound && this.prevOutbound?.modelKey === modelKey
          ? detectOutboundPrefixDrift(this.prevOutbound, currOutbound)
          : null;

      if (detectedDrift !== null) {
        driftInfo = detectedDrift;
        if (this.consecutiveDriftTurns === 0) {
          this.driftSinceTurnSeq = turnSeq;
        }
        this.consecutiveDriftTurns += 1;
      } else {
        this.consecutiveDriftTurns = 0;
        this.driftSinceTurnSeq = 0;
      }

      const modelSupportsCache = this.seenCacheReadModels.has(modelKey);
      const isCacheFrozenTurn =
        modelSupportsCache &&
        idleMinutes < 2 &&
        cacheRead > 0 &&
        cacheRead === prevTurn.cacheRead &&
        cacheRead < prevStablePrompt - 1_024 &&
        promptTokens > prevTurn.promptTokens + 256;
      if (isCacheFrozenTurn) {
        if (this.consecutiveFrozenTurns === 0) {
          this.frozenSinceTurnSeq = turnSeq;
        }
        this.consecutiveFrozenTurns += 1;
      } else {
        this.consecutiveFrozenTurns = 0;
        this.frozenSinceTurnSeq = 0;
      }

      const isSustainedDropTurn =
        modelSupportsCache &&
        idleMinutes < 2 &&
        prevStablePrompt >= 16_000 &&
        prefixWarmRate < 0.8 &&
        ttlOrExternal >= Math.max(4_000, prevStablePrompt * 0.15);
      if (isSustainedDropTurn) {
        if (this.consecutiveDropTurns === 0) {
          this.dropSinceTurnSeq = turnSeq;
        }
        this.consecutiveDropTurns += 1;
      } else {
        this.consecutiveDropTurns = 0;
        this.dropSinceTurnSeq = 0;
      }

      if (this.consecutiveDriftTurns >= PREFIX_DRIFT_ALERT_STREAK && driftInfo) {
        this.activeHealthAlert = {
          kind: "prefix_drift",
          consecutiveTurns: this.consecutiveDriftTurns,
          hitRate,
          prefixWarmRate,
          cacheRead,
          promptTokens,
          missedExternalTokens: ttlOrExternal,
          drift: driftInfo,
          sinceTurnSeq: this.driftSinceTurnSeq,
          lastTurnSeq: turnSeq,
        };
      } else if (this.consecutiveFrozenTurns >= CACHE_FROZEN_ALERT_STREAK) {
        this.activeHealthAlert = {
          kind: "cache_frozen",
          consecutiveTurns: this.consecutiveFrozenTurns,
          hitRate,
          prefixWarmRate,
          cacheRead,
          promptTokens,
          missedExternalTokens: ttlOrExternal,
          sinceTurnSeq: this.frozenSinceTurnSeq,
          lastTurnSeq: turnSeq,
        };
      } else if (this.consecutiveDropTurns >= UPSTREAM_DROP_ALERT_STREAK) {
        this.activeHealthAlert = {
          kind: "upstream_cache_drop",
          consecutiveTurns: this.consecutiveDropTurns,
          hitRate,
          prefixWarmRate,
          cacheRead,
          promptTokens,
          missedExternalTokens: ttlOrExternal,
          sinceTurnSeq: this.dropSinceTurnSeq,
          lastTurnSeq: turnSeq,
        };
      } else {
        this.activeHealthAlert = null;
        this.notifiedAlertKey = null;
      }
    }

    // F5: Only flag genuine cache anomalies (ignore normal large file reads with tiny 30-250 tok
    // block-alignment remainders; require ttlOrExternal >= max(1500, missed * 0.25) for TTL).
    let anomalyReason: string | undefined;
    if (hitRate < 0.85 && missed >= 5_000) {
      const nonNewMissed = foldRepay + ttlOrExternal + modelSwitch;
      if (nonNewMissed < Math.max(2_000, missed * 0.25)) {
        anomalyReason = undefined;
      } else if (modelSwitch > 0) {
        anomalyReason =
          prevTurn === null
            ? "Cold Start"
            : `Model Switch (${prevTurn.modelKey} -> ${modelKey})`;
      } else if (
        foldRepay >= Math.max(1_500, missed * 0.25) ||
        (foldRepay > 0 && foldRepay >= ttlOrExternal)
      ) {
        anomalyReason = `Fold Re-pay (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      } else if (driftInfo !== undefined && ttlOrExternal >= Math.max(1_500, missed * 0.25)) {
        const loc =
          driftInfo.kind === "system_prompt"
            ? "systemPrompt"
            : `msg#${driftInfo.messageIndex} (${driftInfo.messageRole})`;
        anomalyReason = `Prefix Drift @${loc} (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      } else if (ttlOrExternal >= Math.max(1_500, missed * 0.25)) {
        anomalyReason =
          idleMinutes >= 1
            ? `Upstream TTL / Host Prune (idle ${idleMinutes.toFixed(1)}m)`
            : `Upstream TTL / Host Prune (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      }
    } else if (
      this.activeHealthAlert?.kind === "prefix_drift" &&
      driftInfo !== undefined
    ) {
      const loc =
        driftInfo.kind === "system_prompt"
          ? "systemPrompt"
          : `msg#${driftInfo.messageIndex} (${driftInfo.messageRole})`;
      anomalyReason = `Prefix Drift @${loc} (${this.consecutiveDriftTurns}t)`;
    } else if (this.activeHealthAlert?.kind === "cache_frozen") {
      anomalyReason = `Cache Frozen at ${formatTokens(cacheRead)} (${this.consecutiveFrozenTurns}t)`;
    }

    const record: CacheTurnRecord = {
      turnSeq,
      timestamp: nowMs,
      modelKey,
      promptTokens,
      cacheRead,
      cacheWrite,
      uncachedInput,
      outputTokens,
      hitRate,
      lcpRatio,
      idleMinutes,
      attribution: {
        newContent,
        foldRepay,
        modelSwitch,
        ttlOrExternal,
      },
      anomalyReason,
      ...(driftInfo !== undefined ? { driftInfo } : {}),
    };

    this.turns.push(record);
    if (this.turns.length > MAX_LEDGER_TURNS) {
      this.turns.shift();
    }

    if (currOutbound) {
      this.prevOutbound = currOutbound;
      this.pendingOutbound = null;
    }

    return record;
  }

  public getHealthAlert(): CacheHealthAlert | null {
    return this.activeHealthAlert;
  }

  /**
   * Compact status-bar suffix shown when an active cache anomaly alert is present.
   */
  public formatHealthAlertBadge(): string | null {
    const alert = this.activeHealthAlert;
    if (!alert) return null;
    const hitPct = (alert.hitRate * 100).toFixed(0);
    if (alert.kind === "prefix_drift") {
      const loc =
        alert.drift?.kind === "system_prompt"
          ? "sys"
          : `msg#${alert.drift?.messageIndex ?? "?"}`;
      return `⚠ cache drift @${loc} (${hitPct}%)`;
    }
    if (alert.kind === "cache_frozen") {
      return `⚠ cache frozen ${formatTokens(alert.cacheRead)} (${alert.consecutiveTurns}t)`;
    }
    return `⚠ cache drop ${hitPct}% (${alert.consecutiveTurns}t)`;
  }

  /**
   * Format a human-readable single-line description of the active health alert.
   */
  public formatHealthAlertMessage(alert: CacheHealthAlert): string {
    const hitPct = (alert.hitRate * 100).toFixed(1);
    if (alert.kind === "prefix_drift") {
      const loc =
        alert.drift?.kind === "system_prompt"
          ? "systemPrompt"
          : `msg #${alert.drift?.messageIndex ?? "?"} (${alert.drift?.messageRole ?? "unknown"})`;
      return `molt warning: outbound prompt prefix drifted on ${alert.consecutiveTurns} consecutive turns at ${loc} without a fold (cache hit ${hitPct}%). Run /molt cache to inspect.`;
    }
    if (alert.kind === "cache_frozen") {
      return `molt warning: prompt cacheRead stayed frozen at ${formatTokens(alert.cacheRead)} for ${alert.consecutiveTurns} consecutive turns while prompt grew to ${formatTokens(alert.promptTokens)} (${hitPct}% hit, outbound prefix unchanged). Run /molt cache to inspect.`;
    }
    return `molt warning: prompt cache hit dropped to ${hitPct}% (${formatTokens(alert.cacheRead)} / ${formatTokens(alert.promptTokens)}) for ${alert.consecutiveTurns} consecutive turns without a fold (outbound prefix unchanged). Run /molt cache to inspect.`;
  }

  /**
   * Returns a one-shot warning notification string when a new cache-health alert activates.
   * Subsequent turns in the same incident return `null` until the alert clears and re-triggers.
   */
  public consumePendingNotification(): string | null {
    const alert = this.activeHealthAlert;
    if (!alert) return null;
    const key =
      alert.kind === "prefix_drift"
        ? `prefix_drift:${alert.sinceTurnSeq}:${alert.drift?.kind}:${alert.drift?.messageIndex ?? -1}`
        : `${alert.kind}:${alert.sinceTurnSeq}`;
    if (this.notifiedAlertKey === key) return null;
    this.notifiedAlertKey = key;
    return this.formatHealthAlertMessage(alert);
  }

  public getTurns(): readonly CacheTurnRecord[] {
    return this.turns;
  }

  public getFolds(): readonly FoldEconomicsEntry[] {
    return this.folds;
  }

  /**
   * Format the 4-section `/molt cache [full]` ledger report.
   */
  public formatReport(full = false): string {
    const lines: string[] = [];

    // ------------------------------------------------------------------------
    // 1. GRAND LEDGER
    // ------------------------------------------------------------------------
    let totalPrompt = 0;
    let totalCacheRead = 0;
    let totalNewContent = 0;
    let totalFoldRepay = 0;
    let totalModelSwitch = 0;
    let totalTtlOrExternal = 0;

    for (const t of this.turns) {
      totalPrompt += t.promptTokens;
      totalCacheRead += t.cacheRead;
      totalNewContent += t.attribution.newContent;
      totalFoldRepay += t.attribution.foldRepay;
      totalModelSwitch += t.attribution.modelSwitch;
      totalTtlOrExternal += t.attribution.ttlOrExternal;
    }

    const overallHitPct = totalPrompt > 0 ? (totalCacheRead / totalPrompt) * 100 : 0;
    const totalMissed = Math.max(0, totalPrompt - totalCacheRead);
    const rating =
      this.turns.length === 0
        ? "NO DATA"
        : overallHitPct >= 90
          ? "HEALTHY"
          : overallHitPct >= 60
            ? "WARMING"
            : "DEGRADED";

    lines.push("=== GRAND LEDGER ===");
    lines.push(
      `Turns: ${this.turns.length} | Prompt: ${formatTokens(totalPrompt)} | Cache Read: ${formatTokens(totalCacheRead)} | Hit Rate: ${overallHitPct.toFixed(1)}% [${rating}]`
    );
    lines.push(
      `Missed (${formatTokens(totalMissed)}): New Content ${formatTokens(totalNewContent)} | Fold Re-pay ${formatTokens(totalFoldRepay)} | Model Switch ${formatTokens(totalModelSwitch)} | Upstream TTL / Host Prune ${formatTokens(totalTtlOrExternal)}`
    );
    if (this.activeHealthAlert) {
      lines.push(`ALERT: ${this.formatHealthAlertMessage(this.activeHealthAlert)}`);
    }

    // ------------------------------------------------------------------------
    // 2. FOLD ECONOMICS
    // ------------------------------------------------------------------------
    lines.push("");
    lines.push("=== FOLD ECONOMICS ===");
    if (this.folds.length === 0) {
      lines.push("(No folds recorded in this session yet.)");
    } else {
      for (const f of this.folds) {
        const nStarStr = Number.isFinite(f.actualBreakevenTurns)
          ? f.actualBreakevenTurns.toFixed(1)
          : "inf";
        const statusStr =
          f.status === "PAID BACK"
            ? `PAID BACK (+${formatTokens(Math.max(0, f.netSavedTokens))} net)`
            : `REPAYING (${f.turnsSinceFold}/${nStarStr})`;
        lines.push(
          `${f.blockId} [T${f.tier}] S=${formatTokens(f.sourceTokensS)} sigma=${formatTokens(f.summaryTokensSigma)} T_repay=${formatTokens(f.measuredRepayT)} n*=${nStarStr} | ${statusStr}`
        );
      }
    }

    // ------------------------------------------------------------------------
    // 3. ANOMALY LINE ITEMS
    // ------------------------------------------------------------------------
    lines.push("");
    lines.push("=== ANOMALY LINE ITEMS ===");
    const anomalies = this.turns.filter((t) => t.anomalyReason !== undefined);
    if (anomalies.length === 0) {
      lines.push("(None — all turns maintained >= 85% cache hit rate or < 5K missed.)");
    } else {
      for (const a of anomalies) {
        const missed = a.promptTokens - a.cacheRead;
        lines.push(
          `#${a.turnSeq} [${a.modelKey}] hit=${(a.hitRate * 100).toFixed(1)}% missed=${formatTokens(missed)} | ${a.anomalyReason}`
        );
      }
    }

    // ------------------------------------------------------------------------
    // 4. FULL TURN-BY-TURN LINE ITEMS (only when `full === true`)
    // ------------------------------------------------------------------------
    if (full) {
      lines.push("");
      lines.push("=== ALL TURN LINE ITEMS ===");
      if (this.turns.length === 0) {
        lines.push("(No turns recorded yet.)");
      } else {
        for (const t of this.turns) {
          lines.push(
            `#${t.turnSeq} [${t.modelKey}] prompt=${formatTokens(t.promptTokens)} read=${formatTokens(t.cacheRead)} (${(t.hitRate * 100).toFixed(1)}%) lcp=${(t.lcpRatio * 100).toFixed(0)}% | new=${formatTokens(t.attribution.newContent)} repay=${formatTokens(t.attribution.foldRepay)} switch=${formatTokens(t.attribution.modelSwitch)} ttl=${formatTokens(t.attribution.ttlOrExternal)}`
          );
        }
      }
    }

    return lines.join("\n");
  }
}
