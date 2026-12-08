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

export interface OutboundSignature {
  messageFingerprints: string[];
  messageTokenWeights: number[];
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

/**
 * F4: Compute pure wire-projected fingerprints immune to omp post-turn runtime metadata
 * (`completedAt`, `contextSnapshot`, `upstreamProvider`, `usage`, `cost`, `disabledFeatures`,
 * `toolCallAbortMessages`, etc.). Also splits an inline trailing `<molt-nudge>` block on a
 * `toolResult` into a separate tail fingerprint segment so LCP tracks the true cached prefix.
 */
export function computeOutboundFingerprints(
  messages: readonly AgentMessage[]
): { fingerprints: string[]; weights: number[] } {
  const fingerprints: string[] = [];
  const weights: number[] = [];
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.excludeFromContext === true) continue;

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
        fingerprints.push(
          fnv1a32(JSON.stringify({ inlineNudge: lastBlock.text }))
        );
        weights.push(Math.max(1, estimateTextTokens(lastBlock.text)));
        continue;
      }
    }

    fingerprints.push(fnv1a32(JSON.stringify(projectWireMessage(m))));
    weights.push(Math.max(1, estimateMessageTokens(m)));
  }
  return { fingerprints, weights };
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

  public reset(): void {
    this.turns = [];
    this.folds = [];
    this.rewriteCoolings = [];
    this.lastMutationTurnByBlock.clear();
    this.prevOutbound = null;
    this.pendingOutbound = null;
    this.branchTransitionPending = false;
    this.turnCounter = 0;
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
    const { fingerprints, weights } = computeOutboundFingerprints(messages);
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
      } else if (ttlOrExternal >= Math.max(1_500, missed * 0.25)) {
        anomalyReason =
          idleMinutes >= 1
            ? `Upstream TTL / Host Prune (idle ${idleMinutes.toFixed(1)}m)`
            : `Upstream TTL / Host Prune (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      }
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
