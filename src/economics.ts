import { isHumanUserMessage } from "./branch-align.ts";
import { computeEffectiveThresholds } from "./config.ts";
import {
  buildBlockSpanMap,
  buildToolTurnGroups,
  computeProtectionZone,
  computeT1CandidateRanges,
  createCircuitBreaker,
  getElidedCarrierNodeIndices,
  getPureCompressCallId,
  isCircuitBreakerBlockingNudge,
  isRangeBlockedByFailureGuard,
  recordCompressFailure,
  recordCompressSuccess,
  resetCircuitBreaker,
} from "./state.ts";
import {
  buildContentBreakdown,
  estimateMessageTokens,
  estimateMessagesTokens,
} from "./tokens.ts";
import type {
  AbortReanchorState,
  AgentMessage,
  AlignmentResult,
  BillingBaseline,
  BlockTier,
  BranchMessageNode,
  CandidateRange,
  CircuitBreakerState,
  DistillationCandidate,
  LiveFoldBlock,
  MessageUsage,
  ModelInfo,
  MoltConfig,
  NudgeDecision,
  PendingNudgeSnapshot,
  PricingMultipliers,
  RecommendedRange,
  ReplayedBranchState,
  SentContextSnapshot,
} from "./types.ts";

/**
 * Zero-safe pricing multiplier extraction (M3).
 * Prevents `cacheRead === 0` from causing division by zero / `n* = Infinity`.
 */
export function extractPricingMultipliers(model?: ModelInfo): PricingMultipliers {
  const cost = model?.cost;
  const hasInput =
    typeof cost?.input === "number" && Number.isFinite(cost.input) && cost.input > 0;

  const r =
    hasInput &&
    typeof cost?.cacheRead === "number" &&
    Number.isFinite(cost.cacheRead) &&
    cost.cacheRead > 0
      ? Math.min(1.0, Math.max(0.01, cost.cacheRead / cost.input!))
      : 0.1;

  const defaultW = model?.api === "anthropic-messages" ? 1.25 : 1.0;
  const w =
    hasInput &&
    typeof cost?.cacheWrite === "number" &&
    Number.isFinite(cost.cacheWrite) &&
    cost.cacheWrite > 0
      ? Math.max(r, cost.cacheWrite / cost.input!)
      : Math.max(r, defaultW);

  const q =
    hasInput &&
    typeof cost?.output === "number" &&
    Number.isFinite(cost.output) &&
    cost.output > 0
      ? cost.output / cost.input!
      : 4.0;

  return { r, w, q, hasExplicitCost: hasInput };
}

export const MID_TOOL_LOOP_NORMAL_MIN_ROUNDS = 6;

/**
 * F2: Apply `config.breakevenFloorR` (default 0.08) to online Nudge admission gating so
 * ultra-cheap cacheRead pricing (e.g. DeepSeek r=0.02, w/r=50) does not deadlock normal T1
 * and standalone T2/T3 folds. CacheLedger post-hoc billing still uses raw `pricing.r`.
 */
export function toGatePricing(
  pricing: PricingMultipliers,
  config: MoltConfig
): PricingMultipliers {
  const rGate = Math.min(1.0, Math.max(pricing.r, config.breakevenFloorR));
  return {
    ...pricing,
    r: rGate,
    w: Math.max(pricing.w, rGate),
  };
}

/**
 * F3 Part 1: Count non-compress tool-call assistant rounds since the last human `user` message
 * when the current outbound view ends on a `toolResult` (mid-tool-loop).
 */
export function countToolRoundsSinceLastHumanUser(
  messages: readonly AgentMessage[]
): { endsWithToolResult: boolean; toolRounds: number } {
  let lastNonExcludedIdx = -1;
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i]!.excludeFromContext !== true) {
      lastNonExcludedIdx = i;
      break;
    }
  }
  if (
    lastNonExcludedIdx < 0 ||
    messages[lastNonExcludedIdx]!.role !== "toolResult"
  ) {
    return { endsWithToolResult: false, toolRounds: 0 };
  }

  let lastHumanIdx = -1;
  for (let i = lastNonExcludedIdx - 1; i >= 0; i--) {
    const m = messages[i]!;
    if (m.excludeFromContext === true) continue;
    if (isHumanUserMessage(m)) {
      lastHumanIdx = i;
      break;
    }
  }

  let toolRounds = 0;
  for (let i = lastHumanIdx + 1; i <= lastNonExcludedIdx; i++) {
    const m = messages[i]!;
    if (m.excludeFromContext === true) continue;
    if (m.role === "assistant" && Array.isArray(m.content)) {
      const hasToolCall = m.content.some(
        (b) => b && typeof b === "object" && b.type === "toolCall"
      );
      if (hasToolCall && getPureCompressCallId(m) === null) {
        toolRounds += 1;
      }
    }
  }

  return { endsWithToolResult: true, toolRounds };
}

/**
 * Exact standalone-turn Break-even formula (H2):
 *   n* = (r * X + w * T_tail + (q + w) * sigma) / (r * (S - sigma))
 */
export function computeBreakevenTurns(params: {
  prefixTokensX: number;
  sourceTokensS: number;
  tailTokensT: number;
  summaryTokensSigma: number;
  pricing: PricingMultipliers;
}): number {
  const {
    prefixTokensX: X,
    sourceTokensS: S,
    tailTokensT: T,
    summaryTokensSigma: sigma,
    pricing: { r, w, q },
  } = params;

  const netSavings = S - sigma;
  if (netSavings <= 0 || r <= 0) {
    return Number.POSITIVE_INFINITY;
  }
  const oneTimeCost = r * Math.max(0, X) + w * Math.max(0, T) + (q + w) * Math.max(0, sigma);
  const perTurnSavings = r * netSavings;
  return oneTimeCost / perTurnSavings;
}

export function estimateSummaryTokensForTier(
  sourceTokensS: number,
  targetTier: BlockTier,
  sourceBlockCount = 1
): number {
  if (sourceTokensS <= 0) return 0;
  if (targetTier === 1) {
    return Math.min(
      Math.max(1, Math.round(sourceTokensS * 0.35)),
      Math.max(200, Math.min(2_500, Math.round(sourceTokensS * 0.025 + 300)))
    );
  }
  if (targetTier === 2) {
    return Math.min(
      Math.max(1, Math.round(sourceTokensS * 0.5)),
      Math.max(150, sourceBlockCount * 100)
    );
  }
  return Math.min(
    Math.max(1, Math.round(sourceTokensS * 0.5)),
    Math.max(100, sourceBlockCount * 45)
  );
}

/**
 * Measure prefix X and surviving tail T_tail for a set of T1 candidate ranges
 * over the active nodes + active blocks view.
 */
function measureT1PrefixAndTail(
  activeNodes: readonly BranchMessageNode[],
  branchState: ReplayedBranchState,
  candidates: readonly CandidateRange[],
  overheadTokens: number
): { prefixTokensX: number; tailTokensT: number } {
  if (candidates.length === 0) {
    return { prefixTokensX: overheadTokens, tailTokensT: 0 };
  }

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

  const firstStart = candidates[0]!.startNodeIndex;
  const covered = new Set<number>();
  for (const c of candidates) {
    for (let i = c.startNodeIndex; i <= c.endNodeIndex; i++) {
      covered.add(i);
    }
  }

  let prefixTokensX = Math.max(0, overheadTokens);
  let tailTokensT = 0;

  let i = 0;
  while (i < activeNodes.length) {
    if (elidedIndices.has(i)) {
      i += 1;
      continue;
    }
    const block = blockByNodeIndex.get(i);
    if (block) {
      const sp = spanByBlockId.get(block.blockId);
      const endIdx = sp ? sp.endIdx : i;
      if (i < firstStart) {
        prefixTokensX += block.summaryTokens;
      } else if (!covered.has(i)) {
        tailTokensT += block.summaryTokens;
      }
      i = endIdx + 1;
      continue;
    }

    const tok = estimateMessageTokens(activeNodes[i]!.message);
    if (i < firstStart) {
      prefixTokensX += tok;
    } else if (!covered.has(i)) {
      tailTokensT += tok;
    }
    i += 1;
  }

  return { prefixTokensX, tailTokensT };
}

/**
 * Discover contiguous active block runs eligible for Tier 2 or Tier 3 distillation.
 * Strictly contiguous on timeline (never skipping an internal higher-tier block — V2-H1).
 */
export function discoverDistillationCandidates(params: {
  targetTier: 2 | 3;
  activeNodes: readonly BranchMessageNode[];
  branchState: ReplayedBranchState;
  config: MoltConfig;
  pricing: PricingMultipliers;
  overheadTokens: number;
  requireOld: boolean;
  relaxedTrigger: boolean;
  protectedEntryIds?: ReadonlySet<string>;
}): DistillationCandidate[] {
  const {
    targetTier,
    activeNodes,
    branchState,
    config,
    pricing,
    overheadTokens,
    requireOld,
    relaxedTrigger,
    protectedEntryIds,
  } = params;

  const sourceTier: BlockTier = targetTier === 2 ? 1 : 2;
  const triggerBlocks =
    targetTier === 2 ? config.tier2TriggerBlocks : config.tier3TriggerBlocks;
  const minSummary =
    targetTier === 2 ? config.tier2MinSummaryTokens : config.tier3MinSummaryTokens;
  const triggerTokens =
    targetTier === 2 ? config.tier2TriggerTokens : config.tier3TriggerTokens;

  const { spanByBlockId, blockByNodeIndex } = buildBlockSpanMap(
    activeNodes,
    branchState.activeBlocks
  );
  const { groupByNodeIndex, resultByCallId } = buildToolTurnGroups(activeNodes);
  const elidedIndices = getElidedCarrierNodeIndices(
    activeNodes,
    branchState.consumedCompressCallIds,
    resultByCallId
  );

  // Build contiguous runs of active blocks matching sourceTier (and age === "old" if requireOld).
  // Two active blocks are contiguous on the timeline iff no higher-tier block sits between them
  // AND no protected unfolded message (or tool group leaking outside the span) sits in the gap between them.
  const runs: LiveFoldBlock[][] = [];
  let current: LiveFoldBlock[] = [];

  for (const block of branchState.activeBlocks) {
    const matches =
      block.tier === sourceTier && (!requireOld || block.age === "old");
    if (matches) {
      if (current.length > 0) {
        const prevBlock = current[current.length - 1]!;
        const prevSpan = spanByBlockId.get(prevBlock.blockId);
        const nextSpan = spanByBlockId.get(block.blockId);
        let gapBlocked = false;
        if (!prevSpan || !nextSpan || prevSpan.endIdx >= nextSpan.startIdx) {
          gapBlocked = true;
        } else {
          for (let k = prevSpan.endIdx + 1; k < nextSpan.startIdx; k++) {
            if (elidedIndices.has(k)) continue;
            const gapNode = activeNodes[k]!;
            if (protectedEntryIds?.has(gapNode.entryId)) {
              gapBlocked = true;
              break;
            }
            const g = groupByNodeIndex.get(k);
            if (
              g &&
              g.allIndices.some(
                (gi) =>
                  gi < prevSpan.startIdx ||
                  gi > nextSpan.endIdx ||
                  Boolean(protectedEntryIds?.has(activeNodes[gi]!.entryId))
              )
            ) {
              gapBlocked = true;
              break;
            }
          }
        }
        if (gapBlocked) {
          if (current.length >= 2) runs.push(current);
          current = [];
        }
      }
      current.push(block);
    } else {
      if (current.length >= 2) runs.push(current);
      current = [];
    }
  }
  if (current.length >= 2) runs.push(current);

  const results: DistillationCandidate[] = [];

  for (const run of runs) {
    const firstBlock = run[0]!;
    const lastBlock = run[run.length - 1]!;
    const firstSpan = spanByBlockId.get(firstBlock.blockId);
    const lastSpan = spanByBlockId.get(lastBlock.blockId);
    if (!firstSpan || !lastSpan) continue;

    const blockSummaryTokens = run.reduce((acc, b) => acc + b.summaryTokens, 0);
    let gapTokens = 0;
    for (let k = firstSpan.startIdx; k <= lastSpan.endIdx; k++) {
      if (elidedIndices.has(k)) continue;
      if (blockByNodeIndex.has(k)) continue;
      gapTokens += estimateMessageTokens(activeNodes[k]!.message);
    }
    const sourceTokens = blockSummaryTokens + gapTokens;
    const meetsTrigger = relaxedTrigger
      ? blockSummaryTokens >= minSummary
      : (run.length >= triggerBlocks && blockSummaryTokens >= minSummary) ||
        blockSummaryTokens >= triggerTokens;

    if (!meetsTrigger) continue;

    // Measure X (before firstSpan.startIdx) and T_tail (strictly after lastSpan.endIdx;
    // unprotected gap messages inside [firstSpan.startIdx, lastSpan.endIdx] are absorbed into sourceTokens)
    const runBlockIds = new Set(run.map((b) => b.blockId));
    let prefixTokensX = Math.max(0, overheadTokens);
    let tailTokensT = 0;

    let i = 0;
    while (i < activeNodes.length) {
      if (elidedIndices.has(i)) {
        i += 1;
        continue;
      }
      const b = blockByNodeIndex.get(i);
      if (b) {
        const sp = spanByBlockId.get(b.blockId);
        const endIdx = sp ? sp.endIdx : i;
        if (i < firstSpan.startIdx) {
          prefixTokensX += b.summaryTokens;
        } else if (!runBlockIds.has(b.blockId)) {
          tailTokensT += b.summaryTokens;
        }
        i = endIdx + 1;
        continue;
      }
      const tok = estimateMessageTokens(activeNodes[i]!.message);
      if (i < firstSpan.startIdx) {
        prefixTokensX += tok;
      } else if (i > lastSpan.endIdx) {
        tailTokensT += tok;
      }
      i += 1;
    }

    const estimatedSummaryTokens = estimateSummaryTokensForTier(
      sourceTokens,
      targetTier,
      run.length
    );
    const breakevenTurns = computeBreakevenTurns({
      prefixTokensX,
      sourceTokensS: sourceTokens,
      tailTokensT,
      summaryTokensSigma: estimatedSummaryTokens,
      pricing,
    });

    results.push({
      targetTier,
      startBlockId: firstBlock.blockId,
      endBlockId: lastBlock.blockId,
      blocks: run,
      sourceTokens,
      estimatedSummaryTokens,
      prefixTokensX,
      tailTokensT,
      breakevenTurns,
    });
  }

  return results;
}

export function extractPromptTokensFromUsage(
  usage: MessageUsage | undefined
): number {
  if (!usage) return 0;
  if (
    typeof usage.contextTokens === "number" &&
    Number.isFinite(usage.contextTokens) &&
    usage.contextTokens > 0
  ) {
    return usage.contextTokens;
  }
  const input = typeof usage.input === "number" ? Math.max(0, usage.input) : 0;
  const cacheRead =
    typeof usage.cacheRead === "number" ? Math.max(0, usage.cacheRead) : 0;
  const cacheWrite =
    typeof usage.cacheWrite === "number" ? Math.max(0, usage.cacheWrite) : 0;
  return input + cacheRead + cacheWrite;
}

export class EconomicsEngine {
  public billingBaseline: BillingBaseline | null = null;
  public lastSentSnapshot: SentContextSnapshot | null = null;
  public lastTransientNudgeTokens = 0;

  public awaitingPostFoldUsage = false;
  public postFoldReanchorState: {
    modelKey: string;
    stableRenderedEstimate: number;
    maxPossibleStablePrompt: number;
  } | null = null;
  public lastNudgeRefTokens = 0;
  public pendingFoldedTiers = new Set<BlockTier>();

  public lastShownByTier: Record<BlockTier, number> = { 1: -Infinity, 2: -Infinity, 3: -Infinity };
  public lastShownTurnByTier: Record<BlockTier, number> = { 1: -1, 2: -1, 3: -1 };
  public lastPressureNudgeTokens = -Infinity;
  public lastPressureNudgeTurn = -1;

  public estimateHoldRounds = 0;
  public nudgeHoldUntilSuccess = false;
  public pendingNudgeSnapshot: PendingNudgeSnapshot | null = null;

  public abortReanchor: AbortReanchorState | null = null;
  public absorbedDebt = 0;
  public absorbCount = 0;

  public lastT1FirePending: number | null = null;
  public t1HarvestStall = false;
  public ignoredT1NudgeCount = 0;

  public nudgeCreditExpiresAtTurn = -1;
  public lastRecommendedRanges: RecommendedRange[] = [];

  public currentTurnSeq = 0;
  public lastKnownPromptTokens = 0;
  public circuitBreaker: CircuitBreakerState = createCircuitBreaker();

  /**
   * Reset all ephemeral billing / nudge tracking state on session switch, branch, tree nav, clear, or manual /compact.
   */
  public resetForBranchTransition(): void {
    this.billingBaseline = null;
    this.lastSentSnapshot = null;
    this.lastTransientNudgeTokens = 0;
    this.awaitingPostFoldUsage = false;
    this.postFoldReanchorState = null;
    this.lastNudgeRefTokens = 0;
    this.pendingFoldedTiers.clear();
    this.lastShownByTier = { 1: -Infinity, 2: -Infinity, 3: -Infinity };
    this.lastShownTurnByTier = { 1: -1, 2: -1, 3: -1 };
    this.lastPressureNudgeTokens = -Infinity;
    this.lastPressureNudgeTurn = -1;
    this.estimateHoldRounds = 0;
    this.nudgeHoldUntilSuccess = false;
    this.pendingNudgeSnapshot = null;
    this.abortReanchor = null;
    this.absorbedDebt = 0;
    this.absorbCount = 0;
    this.lastT1FirePending = null;
    this.t1HarvestStall = false;
    this.ignoredT1NudgeCount = 0;
    this.nudgeCreditExpiresAtTurn = -1;
    this.lastRecommendedRanges = [];
    this.lastKnownPromptTokens = 0;
    resetCircuitBreaker(this.circuitBreaker);
  }

  /**
   * Reset baseline when `/molt drop`, `/molt undo`, or `/molt toggle` manually alters active blocks.
   */
  public onManualBlockMutation(): void {
    this.billingBaseline = null;
    this.lastSentSnapshot = null;
    this.lastTransientNudgeTokens = 0;
    this.awaitingPostFoldUsage = false;
    this.postFoldReanchorState = null;
    this.estimateHoldRounds = 0;
    this.pendingFoldedTiers.clear();
    this.lastShownByTier = { 1: -Infinity, 2: -Infinity, 3: -Infinity };
    this.lastShownTurnByTier = { 1: -1, 2: -1, 3: -1 };
    this.lastPressureNudgeTokens = -Infinity;
    this.lastPressureNudgeTurn = -1;
    this.ignoredT1NudgeCount = 0;
  }

  /**
   * Estimate current prompt token watermark with overhead-compensated supersedeReads calibration (V2-H3)
   * and post-fold adjustment (C2 / C2-bis / V2-C2).
   */
  public estimatePromptWatermark(params: {
    renderedMessages: readonly AgentMessage[];
    retainedCarrierTokens?: number;
    unfoldedPrunedIds: ReadonlySet<string>;
    branchState: ReplayedBranchState;
    modelKey: string;
  }): {
    effectivePromptTokens: number;
    renderedEstimate: number;
    overhead: number;
    tokenCountSource: "usage" | "estimate";
  } {
    const {
      renderedMessages,
      retainedCarrierTokens = 0,
      unfoldedPrunedIds,
      branchState,
      modelKey,
    } = params;
    // Exclude active-tail retained compress carrier so renderedEstimate aligns dimensionally
    // with `billingBaseline.renderedEstimate` (stableRenderedEstimate) and avoids double-counting.
    const renderedEstimate = Math.max(
      0,
      estimateMessagesTokens(renderedMessages) -
        Math.max(0, retainedCarrierTokens)
    );

    const baseline = this.billingBaseline;
    if (!baseline || baseline.modelKey !== modelKey) {
      return {
        effectivePromptTokens: renderedEstimate,
        renderedEstimate,
        overhead: 0,
        tokenCountSource: "estimate",
      };
    }

    const overhead = baseline.overhead;

    // If active blocks signature changed since baseline (new fold / rewrite / undo),
    // avoid stale high watermark by computing renderedEstimate + overhead (C2 / V2-C2)
    if (baseline.activeBlocksSig !== branchState.activeBlocksSig) {
      const postFoldEstimate = renderedEstimate + overhead;
      return {
        effectivePromptTokens: Math.max(renderedEstimate, postFoldEstimate),
        renderedEstimate,
        overhead,
        tokenCountSource: "estimate",
      };
    }

    // Same activeBlocksSig: start from real billed watermark + positive rendered delta
    const prevTransientDeduction =
      (baseline.hadTransientNudge ? baseline.transientNudgeTokens : 0) +
      (baseline.retainedCarrierTokens ?? 0);
    const deltaRendered = Math.max(0, renderedEstimate - baseline.renderedEstimate);
    let baselineAdjusted = Math.max(
      0,
      baseline.promptTokens - prevTransientDeduction + deltaRendered
    );

    // V2-H3: check if omp supersedeReads/dropUseless newly pruned any unfolded entryId
    let hasNewPrunedId = false;
    for (const id of unfoldedPrunedIds) {
      if (!baseline.unfoldedPrunedIds.has(id)) {
        hasNewPrunedId = true;
        break;
      }
    }
    if (hasNewPrunedId) {
      baselineAdjusted = Math.min(baselineAdjusted, renderedEstimate + overhead);
    }

    return {
      effectivePromptTokens: Math.max(renderedEstimate, baselineAdjusted),
      renderedEstimate,
      overhead,
      tokenCountSource: "usage",
    };
  }

  /**
   * Settle deferred Abort growth debt at the start of the next `context` hook (M4).
   */
  public settleAbortReanchorIfNeeded(effectivePromptTokens: number): void {
    if (!this.abortReanchor) return;
    if (effectivePromptTokens > this.abortReanchor.anchor) {
      this.absorbedDebt += Math.max(
        0,
        this.abortReanchor.anchor - this.lastNudgeRefTokens
      );
      this.lastNudgeRefTokens = Math.max(
        this.lastNudgeRefTokens,
        effectivePromptTokens
      );
      this.absorbCount += 1;
      this.abortReanchor = null;
      this.postFoldReanchorState = null;
      this.lastShownByTier = { 1: -Infinity, 2: -Infinity, 3: -Infinity };
      this.lastShownTurnByTier = { 1: -1, 2: -1, 3: -1 };
      this.lastPressureNudgeTokens = -Infinity;
      this.lastPressureNudgeTurn = -1;
    }
  }

  /**
   * Full 3-tier Nudge admission & scheduling decision (V2-C1, V2-C3, V2-H4, C2, M3, M4).
   */
  public evaluateNudge(params: {
    alignment: AlignmentResult;
    renderedMessages: readonly AgentMessage[];
    retainedCarrierTokens?: number;
    unfoldedPrunedIds: ReadonlySet<string>;
    branchState: ReplayedBranchState;
    config: MoltConfig;
    model?: ModelInfo;
    modelKey: string;
    nowMs?: number;
    dryRun?: boolean;
  }): NudgeDecision {
    const {
      alignment,
      renderedMessages,
      retainedCarrierTokens = 0,
      unfoldedPrunedIds,
      branchState,
      config,
      model,
      modelKey,
      nowMs = Date.now(),
      dryRun = false,
    } = params;

    const thresholds = computeEffectiveThresholds(config, model?.contextWindow);
    const rawPricing = extractPricingMultipliers(model);
    const gatePricing = toGatePricing(rawPricing, config);
    const {
      effectivePromptTokens,
      overhead,
      tokenCountSource,
    } = this.estimatePromptWatermark({
      renderedMessages,
      retainedCarrierTokens,
      unfoldedPrunedIds,
      branchState,
      modelKey,
    });

    // Settle any pending abort reanchor before evaluating growth (skip mutation in dryRun)
    if (!dryRun) {
      this.settleAbortReanchorIfNeeded(effectivePromptTokens);
      this.lastKnownPromptTokens = effectivePromptTokens;
    }

    const usagePct = effectivePromptTokens / thresholds.contextWindow;
    const payableAbortDebt = this.absorbCount >= 2 ? this.absorbedDebt : 0;
    const growthSinceRef =
      Math.max(0, effectivePromptTokens - this.lastNudgeRefTokens) +
      payableAbortDebt;
    const breakdown = buildContentBreakdown(renderedMessages);

    const makeNoNudge = (
      reason: string,
      t1Candidates: CandidateRange[] = [],
      t1TotalTokens = 0,
      t1Breakeven?: number,
      extra?: { deferredNudgeCount?: number; nextCooldownPromptTokens?: number }
    ): NudgeDecision => ({
      shouldNudge: false,
      reason,
      t1Candidates,
      t1TotalTokens,
      t1Breakeven,
      distillationCandidates: [],
      piggybackDistillation: [],
      effectivePromptTokens,
      contextWindow: thresholds.contextWindow,
      usagePct,
      growthSinceRef,
      breakdown,
      tokenCountSource,
      ...(extra?.deferredNudgeCount !== undefined
        ? { deferredNudgeCount: extra.deferredNudgeCount }
        : {}),
      ...(extra?.nextCooldownPromptTokens !== undefined
        ? { nextCooldownPromptTokens: extra.nextCooldownPromptTokens }
        : {}),
    });

    if (!branchState.enabled) {
      return makeNoNudge("disabled");
    }
    if (this.awaitingPostFoldUsage) {
      return makeNoNudge("awaiting_post_fold_usage");
    }
    if (this.nudgeHoldUntilSuccess) {
      return makeNoNudge("hold_until_success");
    }

    const isEmergency = usagePct >= config.emergencyThresholdPct;
    const isPressure = usagePct >= config.maxContextLimitPct;
    const isEscalation =
      usagePct >= config.escalationBandStartPct &&
      usagePct < config.maxContextLimitPct;

    const cbStatus = dryRun
      ? isCircuitBreakerBlockingNudge(
          {
            ...this.circuitBreaker,
            rangeFailCounts: new Map(this.circuitBreaker.rangeFailCounts),
          },
          isEmergency,
          nowMs
        )
      : isCircuitBreakerBlockingNudge(this.circuitBreaker, isEmergency, nowMs);
    if (cbStatus.blocked) {
      return makeNoNudge("circuit_breaker_tripped");
    }

    // Compute protection zone & T1 candidates
    const protection = computeProtectionZone(
      alignment.activeNodes,
      branchState,
      config,
      thresholds.effectivePreserveRecentTokens
    );
    const rawT1Candidates = computeT1CandidateRanges(
      alignment.activeNodes,
      branchState,
      protection.protectedEntryIds
    );
    const t1Candidates = rawT1Candidates.filter(
      (c) => !isRangeBlockedByFailureGuard(this.circuitBreaker, `${c.startRef}..${c.endRef}`)
    );
    const t1TotalTokens = t1Candidates.reduce((acc, c) => acc + c.tokens, 0);

    let t1Breakeven: number | undefined;
    if (t1TotalTokens > 0) {
      const { prefixTokensX, tailTokensT } = measureT1PrefixAndTail(
        alignment.activeNodes,
        branchState,
        t1Candidates,
        overhead
      );
      const sigma = estimateSummaryTokensForTier(t1TotalTokens, 1);
      t1Breakeven = computeBreakevenTurns({
        prefixTokensX,
        sourceTokensS: t1TotalTokens,
        tailTokensT,
        summaryTokensSigma: sigma,
        pricing: gatePricing,
      });
    }

    const filterGuardedDistill = (
      list: DistillationCandidate[]
    ): DistillationCandidate[] =>
      list.filter(
        (d) =>
          !isRangeBlockedByFailureGuard(
            this.circuitBreaker,
            `${d.startBlockId}..${d.endBlockId}`
          )
      );

    // Discover strict (old blocks meeting full trigger) and fallback (space-preservation) distillation candidates
    const strictT3 = filterGuardedDistill(
      discoverDistillationCandidates({
        targetTier: 3,
        activeNodes: alignment.activeNodes,
        branchState,
        config,
        pricing: gatePricing,
        overheadTokens: overhead,
        requireOld: true,
        relaxedTrigger: false,
        protectedEntryIds: protection.protectedEntryIds,
      })
    );
    const strictT2 = filterGuardedDistill(
      discoverDistillationCandidates({
        targetTier: 2,
        activeNodes: alignment.activeNodes,
        branchState,
        config,
        pricing: gatePricing,
        overheadTokens: overhead,
        requireOld: true,
        relaxedTrigger: false,
        protectedEntryIds: protection.protectedEntryIds,
      })
    );
    const fallbackT3 = filterGuardedDistill(
      discoverDistillationCandidates({
        targetTier: 3,
        activeNodes: alignment.activeNodes,
        branchState,
        config,
        pricing: gatePricing,
        overheadTokens: overhead,
        requireOld: false,
        relaxedTrigger: true,
        protectedEntryIds: protection.protectedEntryIds,
      })
    );
    const fallbackT2 = filterGuardedDistill(
      discoverDistillationCandidates({
        targetTier: 2,
        activeNodes: alignment.activeNodes,
        branchState,
        config,
        pricing: gatePricing,
        overheadTokens: overhead,
        requireOld: false,
        relaxedTrigger: true,
        protectedEntryIds: protection.protectedEntryIds,
      })
    );

    const hasLargeDeferredBacklog =
      this.ignoredT1NudgeCount >= 2 &&
      (t1TotalTokens >= 2 * thresholds.effectiveT1Threshold ||
        usagePct >= config.minContextLimitPct);
    const normalT1CooldownGrowth = hasLargeDeferredBacklog
      ? Math.max(1, Math.round(thresholds.growthFloor * 0.5))
      : thresholds.growthFloor;

    const normalTierCooldownOk = (tier: BlockTier): boolean => {
      if (this.lastShownTurnByTier[tier] < 0) return true;
      const requiredGrowth =
        tier === 1 ? normalT1CooldownGrowth : thresholds.growthFloor;
      return effectivePromptTokens - this.lastShownByTier[tier] >= requiredGrowth;
    };

    const escalationTierCooldownOk = (tier: BlockTier): boolean =>
      this.lastShownTurnByTier[tier] < 0 ||
      effectivePromptTokens - this.lastShownByTier[tier] >=
        thresholds.escalationCooldownGrowth ||
      this.currentTurnSeq - this.lastShownTurnByTier[tier] >= 3;

    const pressureCooldownOk = (minTurns: number): boolean =>
      this.lastPressureNudgeTurn < 0 ||
      effectivePromptTokens - this.lastPressureNudgeTokens >=
        thresholds.pressureCooldownGrowth ||
      this.currentTurnSeq - this.lastPressureNudgeTurn >= minTurns;

    const readyPiggyback = (): DistillationCandidate[] => {
      const out: DistillationCandidate[] = [];
      if (strictT3.length > 0 && normalTierCooldownOk(3)) {
        out.push(...strictT3);
      }
      if (strictT2.length > 0 && normalTierCooldownOk(2)) {
        out.push(...strictT2);
      }
      return out;
    };

    const buildDecision = (opts: {
      mode: NudgeDecision["mode"];
      primaryTier: BlockTier;
      reason: string;
      distillationCandidates?: DistillationCandidate[];
      piggybackDistillation?: DistillationCandidate[];
    }): NudgeDecision => ({
      shouldNudge: true,
      reason: opts.reason,
      mode: opts.mode,
      primaryTier: opts.primaryTier,
      t1Candidates: opts.primaryTier === 1 ? t1Candidates : [],
      t1TotalTokens,
      t1Breakeven,
      distillationCandidates: opts.distillationCandidates ?? [],
      piggybackDistillation: opts.piggybackDistillation ?? [],
      effectivePromptTokens,
      contextWindow: thresholds.contextWindow,
      usagePct,
      growthSinceRef,
      breakdown,
      tokenCountSource,
      ...(opts.primaryTier === 1 && this.ignoredT1NudgeCount > 0
        ? { deferredNudgeCount: this.ignoredT1NudgeCount }
        : {}),
    });

    // ------------------------------------------------------------------------
    // Priority 1: Emergency Zone (>= 95%)
    // ------------------------------------------------------------------------
    if (isEmergency) {
      if (
        config.requireUsageSampleForPressure &&
        tokenCountSource === "estimate" &&
        this.estimateHoldRounds < config.maxEstimateHoldRounds
      ) {
        if (!dryRun) this.estimateHoldRounds += 1;
        return makeNoNudge(
          "estimate_hold_for_emergency",
          t1Candidates,
          t1TotalTokens,
          t1Breakeven
        );
      }
      if (!pressureCooldownOk(2)) {
        return makeNoNudge(
          "emergency_cooldown",
          t1Candidates,
          t1TotalTokens,
          t1Breakeven
        );
      }
      if (t1TotalTokens >= thresholds.effectiveMinPressureBenefit) {
        return buildDecision({
          mode: "emergency",
          primaryTier: 1,
          reason: "emergency_t1",
          piggybackDistillation: readyPiggyback(),
        });
      }
      const emergT3 = strictT3.length > 0 ? strictT3 : fallbackT3;
      if (emergT3.length > 0) {
        return buildDecision({
          mode: "emergency",
          primaryTier: 3,
          reason: "emergency_t3_fallback",
          distillationCandidates: emergT3,
        });
      }
      const emergT2 = strictT2.length > 0 ? strictT2 : fallbackT2;
      if (emergT2.length > 0) {
        return buildDecision({
          mode: "emergency",
          primaryTier: 2,
          reason: "emergency_t2_fallback",
          distillationCandidates: emergT2,
        });
      }
      if (t1TotalTokens >= 500) {
        return buildDecision({
          mode: "emergency",
          primaryTier: 1,
          reason: "emergency_t1_last_resort",
        });
      }
      return makeNoNudge(
        "emergency_no_candidates",
        t1Candidates,
        t1TotalTokens,
        t1Breakeven
      );
    }

    // ------------------------------------------------------------------------
    // Priority 2: Pressure Zone (85% <= usagePct < 95%)
    // ------------------------------------------------------------------------
    if (isPressure) {
      if (
        config.requireUsageSampleForPressure &&
        tokenCountSource === "estimate" &&
        this.estimateHoldRounds < config.maxEstimateHoldRounds
      ) {
        if (!dryRun) this.estimateHoldRounds += 1;
        return makeNoNudge(
          "estimate_hold_for_pressure",
          t1Candidates,
          t1TotalTokens,
          t1Breakeven
        );
      }
      if (!pressureCooldownOk(3)) {
        return makeNoNudge(
          "pressure_cooldown",
          t1Candidates,
          t1TotalTokens,
          t1Breakeven
        );
      }

      if (
        t1TotalTokens >= thresholds.effectiveMinPressureBenefit &&
        t1Breakeven !== undefined &&
        t1Breakeven <= config.maxBreakevenTurnsPressure
      ) {
        return buildDecision({
          mode: "pressure",
          primaryTier: 1,
          reason: "pressure_t1",
          piggybackDistillation: readyPiggyback(),
        });
      }

      // V2-C1 space-preservation fallback for T3/T2 (exempt from T1's 100k minPressureBenefit & harsh n*)
      const presT3 = strictT3.length > 0 ? strictT3 : fallbackT3;
      if (presT3.length > 0 && escalationTierCooldownOk(3)) {
        return buildDecision({
          mode: "pressure",
          primaryTier: 3,
          reason: "pressure_t3_fallback",
          distillationCandidates: presT3,
        });
      }
      const presT2 = strictT2.length > 0 ? strictT2 : fallbackT2;
      if (presT2.length > 0 && escalationTierCooldownOk(2)) {
        return buildDecision({
          mode: "pressure",
          primaryTier: 2,
          reason: "pressure_t2_fallback",
          distillationCandidates: presT2,
        });
      }

      return makeNoNudge(
        t1TotalTokens < thresholds.effectiveMinPressureBenefit
          ? "pressure_below_min_benefit"
          : "pressure_breakeven_blocked",
        t1Candidates,
        t1TotalTokens,
        t1Breakeven
      );
    }

    // F3 Part 1: In normal zone (not escalation/pressure/emergency), defer mid-tool-loop nudges
    // until either the human turn boundary or >= 6 consecutive tool rounds in a single prompt.
    const toolLoopInfo = countToolRoundsSinceLastHumanUser(renderedMessages);
    const deferNormalMidToolLoop =
      !isEscalation &&
      toolLoopInfo.endsWithToolResult &&
      toolLoopInfo.toolRounds < MID_TOOL_LOOP_NORMAL_MIN_ROUNDS;

    // ------------------------------------------------------------------------
    // Priority 3: t1HarvestStall automatic upgrade to T3 / T2 (V2-C1, V2-H4)
    // ------------------------------------------------------------------------
    if (this.t1HarvestStall) {
      const stallT3 = strictT3.length > 0 ? strictT3 : fallbackT3;
      if (stallT3.length > 0 && escalationTierCooldownOk(3)) {
        if (deferNormalMidToolLoop) {
          return makeNoNudge(
            "mid_tool_loop_deferred",
            t1Candidates,
            t1TotalTokens,
            t1Breakeven
          );
        }
        return buildDecision({
          mode: "stall",
          primaryTier: 3,
          reason: "t1_harvest_stall_t3",
          distillationCandidates: stallT3,
        });
      }
      const stallT2 = strictT2.length > 0 ? strictT2 : fallbackT2;
      if (stallT2.length > 0 && escalationTierCooldownOk(2)) {
        if (deferNormalMidToolLoop) {
          return makeNoNudge(
            "mid_tool_loop_deferred",
            t1Candidates,
            t1TotalTokens,
            t1Breakeven
          );
        }
        return buildDecision({
          mode: "stall",
          primaryTier: 2,
          reason: "t1_harvest_stall_t2",
          distillationCandidates: stallT2,
        });
      }
    }

    // ------------------------------------------------------------------------
    // Priority 4: Normal Zone T1 + Zero-Extra-Cache-Break Piggyback Distillation
    // ------------------------------------------------------------------------
    const growthReady = growthSinceRef >= thresholds.growthFloor;
    const backlogDrainReady =
      usagePct >= config.minContextLimitPct &&
      t1TotalTokens >= thresholds.backlogDrainThreshold;
    const canFireNormalT1 = growthReady || backlogDrainReady;

    if (
      canFireNormalT1 &&
      t1TotalTokens >= thresholds.effectiveT1Threshold &&
      t1Breakeven !== undefined &&
      t1Breakeven <= config.maxBreakevenTurnsNormal &&
      normalTierCooldownOk(1)
    ) {
      if (deferNormalMidToolLoop) {
        return makeNoNudge(
          "mid_tool_loop_deferred",
          t1Candidates,
          t1TotalTokens,
          t1Breakeven
        );
      }
      return buildDecision({
        mode: "normal",
        primaryTier: 1,
        reason: "normal_t1",
        piggybackDistillation: readyPiggyback(),
      });
    }

    // ------------------------------------------------------------------------
    // Priority 5: Normal Zone Standalone T3 / T2 (V2-C1 relaxed high-tier gate)
    // ------------------------------------------------------------------------
    if (growthReady) {
      const highTierAcceptable = (cand: DistillationCandidate): boolean =>
        cand.breakevenTurns <= config.maxBreakevenTurnsHighTier &&
        (cand.tailTokensT <= 25_000 ||
          cand.sourceTokens / Math.max(1, effectivePromptTokens) >= 0.15);

      const eligibleT3 = strictT3.filter(highTierAcceptable);
      if (eligibleT3.length > 0 && normalTierCooldownOk(3)) {
        if (deferNormalMidToolLoop) {
          return makeNoNudge(
            "mid_tool_loop_deferred",
            t1Candidates,
            t1TotalTokens,
            t1Breakeven
          );
        }
        return buildDecision({
          mode: "normal",
          primaryTier: 3,
          reason: "normal_standalone_t3",
          distillationCandidates: eligibleT3,
        });
      }
      const eligibleT2 = strictT2.filter(highTierAcceptable);
      if (eligibleT2.length > 0 && normalTierCooldownOk(2)) {
        if (deferNormalMidToolLoop) {
          return makeNoNudge(
            "mid_tool_loop_deferred",
            t1Candidates,
            t1TotalTokens,
            t1Breakeven
          );
        }
        return buildDecision({
          mode: "normal",
          primaryTier: 2,
          reason: "normal_standalone_t2",
          distillationCandidates: eligibleT2,
        });
      }
    }

    // ------------------------------------------------------------------------
    // Priority 6: Escalation Band (80% <= usagePct < 85%, V2-C1 + V2-C3 cooldown)
    // ------------------------------------------------------------------------
    if (isEscalation) {
      const escT3 = strictT3.length > 0 ? strictT3 : fallbackT3;
      if (escT3.length > 0 && escalationTierCooldownOk(3)) {
        return buildDecision({
          mode: "escalation",
          primaryTier: 3,
          reason: "escalation_band_t3",
          distillationCandidates: escT3,
        });
      }
      const escT2 = strictT2.length > 0 ? strictT2 : fallbackT2;
      if (escT2.length > 0 && escalationTierCooldownOk(2)) {
        return buildDecision({
          mode: "escalation",
          primaryTier: 2,
          reason: "escalation_band_t2",
          distillationCandidates: escT2,
        });
      }
    }

    // Provide accurate diagnostic reason
    if (
      canFireNormalT1 &&
      t1TotalTokens >= thresholds.effectiveT1Threshold &&
      t1Breakeven !== undefined &&
      t1Breakeven > config.maxBreakevenTurnsNormal
    ) {
      return makeNoNudge(
        "breakeven_blocked",
        t1Candidates,
        t1TotalTokens,
        t1Breakeven
      );
    }

    if (
      canFireNormalT1 &&
      t1TotalTokens >= thresholds.effectiveT1Threshold &&
      t1Breakeven !== undefined &&
      t1Breakeven <= config.maxBreakevenTurnsNormal &&
      !normalTierCooldownOk(1)
    ) {
      return makeNoNudge(
        "normal_cooldown",
        t1Candidates,
        t1TotalTokens,
        t1Breakeven,
        {
          deferredNudgeCount: this.ignoredT1NudgeCount,
          nextCooldownPromptTokens: Math.round(
            this.lastShownByTier[1] + normalT1CooldownGrowth
          ),
        }
      );
    }

    return makeNoNudge(
      "below_threshold",
      t1Candidates,
      t1TotalTokens,
      t1Breakeven
    );
  }

  /**
   * Commit nudge state changes when `<molt-nudge>` is appended to the outbound view.
   * Captures a one-shot `pendingNudgeSnapshot` for rollback on HTTP 4xx/5xx or turn error (M4).
   */
  public commitNudge(
    decision: NudgeDecision,
    config: MoltConfig,
    nudgeEstimatedTokens: number
  ): void {
    this.pendingNudgeSnapshot = {
      prevLastShownByTier: { ...this.lastShownByTier },
      prevLastShownTurnByTier: { ...this.lastShownTurnByTier },
      prevLastPressureNudgeTokens: this.lastPressureNudgeTokens,
      prevLastPressureNudgeTurn: this.lastPressureNudgeTurn,
      prevT1HarvestStall: this.t1HarvestStall,
      prevLastT1FirePending: this.lastT1FirePending,
      prevIgnoredT1NudgeCount: this.ignoredT1NudgeCount,
      prevNudgeCreditExpiresAtTurn: this.nudgeCreditExpiresAtTurn,
      prevLastRecommendedRanges: [...this.lastRecommendedRanges],
    };

    this.lastTransientNudgeTokens = nudgeEstimatedTokens;

    if (decision.primaryTier !== undefined) {
      this.lastShownByTier[decision.primaryTier] = decision.effectivePromptTokens;
      this.lastShownTurnByTier[decision.primaryTier] = this.currentTurnSeq;
    }
    for (const d of decision.piggybackDistillation) {
      this.lastShownByTier[d.targetTier] = decision.effectivePromptTokens;
      this.lastShownTurnByTier[d.targetTier] = this.currentTurnSeq;
    }

    if (decision.mode === "pressure" || decision.mode === "emergency") {
      this.lastPressureNudgeTokens = decision.effectivePromptTokens;
      this.lastPressureNudgeTurn = this.currentTurnSeq;
      if (
        decision.mode === "emergency" &&
        this.circuitBreaker.trippedAtMs !== null
      ) {
        this.circuitBreaker.emergencyRescueUsed = true;
      }
    }

    if (decision.mode === "stall") {
      // V2-H4: stall nudge shown once -> reset stall flag
      this.t1HarvestStall = false;
    }

    if (decision.primaryTier === 1) {
      this.lastT1FirePending = decision.t1TotalTokens;
      this.ignoredT1NudgeCount += 1;
    }

    this.nudgeCreditExpiresAtTurn =
      this.currentTurnSeq + config.nudgeCreditWindowTurns;

    const recs: RecommendedRange[] = [];
    for (const c of decision.t1Candidates) {
      recs.push({ startRef: c.startRef, endRef: c.endRef, kind: "t1" });
    }
    for (const d of [
      ...decision.distillationCandidates,
      ...decision.piggybackDistillation,
    ]) {
      recs.push({
        startRef: d.startBlockId,
        endRef: d.endBlockId,
        kind: "distill",
      });
    }
    this.lastRecommendedRanges = recs;
  }

  /**
   * Snapshot what was actually sent in `context` (C2-bis, V2-C2, V2-H3).
   */
  public recordSentContext(snapshot: SentContextSnapshot): void {
    this.lastSentSnapshot = snapshot;
    if (!snapshot.hadTransientNudge) {
      this.lastTransientNudgeTokens = 0;
    }
  }

  /**
   * Called when `compress` successfully commits a fold/rewrite entry.
   */
  public onFoldCommitted(params: {
    hasNewT1: boolean;
    hasNewHighTier: boolean;
    foldedTiers?: readonly BlockTier[];
    t1FoldedTokens: number;
    netSavedTokens: number;
  }): void {
    const { hasNewT1, hasNewHighTier, foldedTiers, t1FoldedTokens, netSavedTokens } = params;
    this.awaitingPostFoldUsage = true;
    this.postFoldReanchorState = null;
    this.abortReanchor = null;
    this.absorbedDebt = 0;
    this.absorbCount = 0;
    this.estimateHoldRounds = 0;
    this.ignoredT1NudgeCount = 0;

    if (foldedTiers && foldedTiers.length > 0) {
      for (const t of foldedTiers) {
        this.pendingFoldedTiers.add(t);
      }
    } else {
      if (hasNewT1) this.pendingFoldedTiers.add(1);
      if (hasNewHighTier) {
        this.pendingFoldedTiers.add(2);
        this.pendingFoldedTiers.add(3);
      }
    }

    recordCompressSuccess(this.circuitBreaker, netSavedTokens);

    // V2-H4: t1HarvestStall update & reset rules
    if (hasNewHighTier) {
      this.t1HarvestStall = false;
      this.lastT1FirePending = null;
    } else if (hasNewT1 && this.lastT1FirePending !== null && this.lastT1FirePending > 0) {
      if (t1FoldedTokens >= 0.5 * this.lastT1FirePending) {
        this.t1HarvestStall = false;
      } else {
        this.t1HarvestStall = true;
      }
      this.lastT1FirePending = null;
    }
  }

  public onCompressRejected(rangeKeys: readonly string[], nowMs = Date.now()): void {
    recordCompressFailure(this.circuitBreaker, rangeKeys, nowMs);
  }

  /**
   * One-shot idempotent error rollback on HTTP >= 400 or turn_end(stopReason === "error") (M4).
   */
  public onProviderError(): void {
    if (this.pendingNudgeSnapshot !== null) {
      const snap = this.pendingNudgeSnapshot;
      this.lastShownByTier = { ...snap.prevLastShownByTier };
      this.lastShownTurnByTier = { ...snap.prevLastShownTurnByTier };
      this.lastPressureNudgeTokens = snap.prevLastPressureNudgeTokens;
      this.lastPressureNudgeTurn = snap.prevLastPressureNudgeTurn;
      this.t1HarvestStall = snap.prevT1HarvestStall;
      this.lastT1FirePending = snap.prevLastT1FirePending;
      this.ignoredT1NudgeCount = snap.prevIgnoredT1NudgeCount;
      this.nudgeCreditExpiresAtTurn = snap.prevNudgeCreditExpiresAtTurn;
      this.lastRecommendedRanges = [...snap.prevLastRecommendedRanges];
      this.pendingNudgeSnapshot = null;
    }
    this.nudgeHoldUntilSuccess = true;
  }

  /**
   * Process `turn_end` with strict timing alignment (C2-bis, V2-C2, V2-H3, M4).
   */
  public onTurnEnd(params: {
    message: AgentMessage | undefined;
    currentBranchState: ReplayedBranchState;
    currentLeafId: string | null;
    currentModelKey: string;
  }): void {
    const { message, currentBranchState, currentLeafId, currentModelKey } = params;
    this.currentTurnSeq += 1;

    const stopReason = message?.stopReason;
    if (stopReason === "aborted") {
      // M4: defer debt settlement until next context turn
      this.abortReanchor = { anchor: this.lastKnownPromptTokens };
      // Roll back nudge cooldowns if the aborted turn carried a nudge
      if (this.pendingNudgeSnapshot !== null) {
        const snap = this.pendingNudgeSnapshot;
        this.lastShownByTier = { ...snap.prevLastShownByTier };
        this.lastShownTurnByTier = { ...snap.prevLastShownTurnByTier };
        this.lastPressureNudgeTokens = snap.prevLastPressureNudgeTokens;
        this.lastPressureNudgeTurn = snap.prevLastPressureNudgeTurn;
        this.t1HarvestStall = snap.prevT1HarvestStall;
        this.lastT1FirePending = snap.prevLastT1FirePending;
        this.ignoredT1NudgeCount = snap.prevIgnoredT1NudgeCount;
        this.nudgeCreditExpiresAtTurn = snap.prevNudgeCreditExpiresAtTurn;
        this.lastRecommendedRanges = [...snap.prevLastRecommendedRanges];
        this.pendingNudgeSnapshot = null;
      }
      return;
    }

    if (stopReason === "error") {
      this.onProviderError();
      return;
    }

    // Normal turn succeeded -> release error hold & discard rollback snapshot (M4)
    this.nudgeHoldUntilSuccess = false;
    this.pendingNudgeSnapshot = null;
    this.abortReanchor = null;

    const promptTokens = extractPromptTokensFromUsage(message?.usage);
    const sent = this.lastSentSnapshot;

    if (promptTokens > 0) {
      this.lastKnownPromptTokens = promptTokens;
      this.estimateHoldRounds = 0;

      const sentSig = sent?.activeBlocksSig ?? currentBranchState.activeBlocksSig;
      const renderedEst = sent?.renderedEstimate ?? 0;
      const transientNudgeTokens = sent?.hadTransientNudge
        ? sent.transientNudgeTokens
        : 0;
      const retainedCarrierTokens = sent?.retainedCarrierTokens ?? 0;
      const overhead = Math.max(
        0,
        promptTokens - renderedEst - transientNudgeTokens - retainedCarrierTokens
      );

      this.billingBaseline = {
        promptTokens,
        activeBlocksSig: sentSig,
        leafId: currentLeafId,
        modelKey: sent?.modelKey ?? currentModelKey,
        hadTransientNudge: sent?.hadTransientNudge ?? false,
        transientNudgeTokens,
        retainedCarrierTokens,
        renderedEstimate: renderedEst,
        overhead,
        unfoldedPrunedIds: new Set(sent?.unfoldedPrunedIds ?? []),
      };

      // C2-bis & V2-C2: ONLY release awaitingPostFoldUsage when the billed turn
      // actually carried the latest activeBlocksSig (post-fold / post-rewrite)!
      const billedModelKey = sent?.modelKey ?? currentModelKey;
      if (sent !== null && sent.activeBlocksSig === currentBranchState.activeBlocksSig) {
        if (this.awaitingPostFoldUsage) {
          const maxPossibleStablePrompt = Math.max(
            0,
            promptTokens - transientNudgeTokens
          );
          this.releasePostFoldCooldown(
            Math.max(0, maxPossibleStablePrompt - retainedCarrierTokens)
          );
          this.postFoldReanchorState =
            retainedCarrierTokens > 0
              ? {
                  modelKey: billedModelKey,
                  stableRenderedEstimate: renderedEst,
                  maxPossibleStablePrompt,
                }
              : null;
        } else if (this.postFoldReanchorState !== null) {
          if (billedModelKey !== this.postFoldReanchorState.modelKey) {
            this.postFoldReanchorState = null;
          } else if (retainedCarrierTokens === 0) {
            // Bidirectional post-elision watermark calibration:
            // corrects both underestimation (ASCII/code) and overestimation (e.g. CJK 1.2 tok/char)
            // of the elided `(A_ok, TR_ok)` carrier without swallowing genuine growth added on Turn +2.
            // Upper-bounded by `maxPossibleStablePrompt` (Turn +1 prompt minus nudge) since realCarrier >= 0.
            const state = this.postFoldReanchorState;
            this.postFoldReanchorState = null;
            const growthBetweenTurns = Math.max(
              0,
              renderedEst - state.stableRenderedEstimate
            );
            const refined = Math.min(
              state.maxPossibleStablePrompt,
              Math.max(0, promptTokens - transientNudgeTokens - growthBetweenTurns)
            );
            this.lastNudgeRefTokens = refined;
            for (const tier of [1, 2, 3] as const) {
              if (this.lastShownByTier[tier] > refined) {
                this.lastShownByTier[tier] = refined;
              }
            }
            if (this.lastPressureNudgeTokens > refined) {
              this.lastPressureNudgeTokens = refined;
            }
          }
        }
      } else if (!this.awaitingPostFoldUsage && this.postFoldReanchorState !== null) {
        this.postFoldReanchorState = null;
      }
    } else if (
      sent !== null &&
      sent.activeBlocksSig === currentBranchState.activeBlocksSig &&
      this.awaitingPostFoldUsage
    ) {
      // Mock / provider without usage reporting: still release cooldown once post-fold turn completes
      this.releasePostFoldCooldown(sent.renderedEstimate);
      this.postFoldReanchorState = null;
    }
  }

  private releasePostFoldCooldown(newWatermark: number): void {
    this.awaitingPostFoldUsage = false;
    this.lastNudgeRefTokens = newWatermark;

    for (const tier of this.pendingFoldedTiers) {
      this.lastShownByTier[tier] = -Infinity;
      this.lastShownTurnByTier[tier] = -1;
    }
    this.pendingFoldedTiers.clear();

    for (const tier of [1, 2, 3] as const) {
      if (this.lastShownByTier[tier] > newWatermark) {
        this.lastShownByTier[tier] = newWatermark;
      }
    }
    if (this.lastPressureNudgeTokens > newWatermark) {
      this.lastPressureNudgeTokens = newWatermark;
    }
  }

  public hasActiveNudgeCredit(): boolean {
    return this.currentTurnSeq <= this.nudgeCreditExpiresAtTurn;
  }
}
