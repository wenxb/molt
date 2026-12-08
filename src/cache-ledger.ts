import { fnv1a32 } from "./branch-align.ts";
import { extractPromptTokensFromUsage } from "./economics.ts";
import { estimateMessageTokens, formatTokens } from "./tokens.ts";
import type {
  AgentMessage,
  BlockTier,
  CacheTurnRecord,
  FoldEconomicsEntry,
  MessageUsage,
  PricingMultipliers,
} from "./types.ts";

export const MAX_LEDGER_TURNS = 2_000;
export const FOLD_COOLING_WINDOW_TURNS = 4;

interface OutboundSignature {
  messageFingerprints: string[];
  messageTokenWeights: number[];
  systemPromptHash: string;
  modelKey: string;
  sentAtMs: number;
}

export function computeOutboundFingerprints(
  messages: readonly AgentMessage[]
): { fingerprints: string[]; weights: number[] } {
  const fingerprints: string[] = new Array(messages.length);
  const weights: number[] = new Array(messages.length);
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    fingerprints[i] = fnv1a32(JSON.stringify(m));
    weights[i] = Math.max(1, estimateMessageTokens(m));
  }
  return { fingerprints, weights };
}

export function computeWeightedLcpRatio(
  prev: OutboundSignature | null,
  curr: OutboundSignature
): number {
  if (!prev) return 0;
  if (prev.systemPromptHash !== curr.systemPromptHash) return 0;
  if (curr.messageFingerprints.length === 0) return 1;

  const minLen = Math.min(
    prev.messageFingerprints.length,
    curr.messageFingerprints.length
  );
  let matchedWeight = 0;
  for (let i = 0; i < minLen; i++) {
    if (prev.messageFingerprints[i] === curr.messageFingerprints[i]) {
      matchedWeight += curr.messageTokenWeights[i]!;
    } else {
      break;
    }
  }
  const totalWeight = curr.messageTokenWeights.reduce((a, b) => a + b, 0);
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
  private turnCounter = 0;
  private lastSystemPromptHash = "";

  public reset(): void {
    this.turns = [];
    this.folds = [];
    this.rewriteCoolings = [];
    this.lastMutationTurnByBlock.clear();
    this.prevOutbound = null;
    this.pendingOutbound = null;
    this.turnCounter = 0;
  }

  public setSystemPromptHash(systemPrompt: string | string[] | undefined): void {
    const text = Array.isArray(systemPrompt)
      ? systemPrompt.join("\n---\n")
      : typeof systemPrompt === "string"
        ? systemPrompt
        : "";
    this.lastSystemPromptHash = fnv1a32(text);
  }

  public getSystemPromptHash(): string {
    return this.lastSystemPromptHash;
  }

  /**
   * Called from `context` hook with the exact outbound rendered messages.
   */
  public recordOutboundContext(
    messages: readonly AgentMessage[],
    modelKey: string,
    nowMs = Date.now()
  ): { fingerprints: string[]; systemPromptHash: string } {
    const { fingerprints, weights } = computeOutboundFingerprints(messages);
    this.pendingOutbound = {
      messageFingerprints: fingerprints,
      messageTokenWeights: weights,
      systemPromptHash: this.lastSystemPromptHash,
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
   * Reconcile real upstream usage at `turn_end`.
   * Strict conservation identity (v2.1 §3):
   *   cacheRead + newContent + foldRepay + modelSwitch + ttlOrExternal === prompt_t
   */
  public recordTurnUsage(params: {
    usage: MessageUsage | undefined;
    modelKey: string;
    nowMs?: number;
  }): CacheTurnRecord | null {
    const { usage, modelKey, nowMs = Date.now() } = params;
    const promptTokens = extractPromptTokensFromUsage(usage);
    if (promptTokens <= 0) return null;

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

    // Active cooling folds & rewrites created BEFORE this turn (post-mutation turns)
    const activeCoolingFolds = this.folds.filter((f) => {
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

    if (prevTurn === null || prevTurn.modelKey !== modelKey) {
      modelSwitch = missed;
    } else {
      newContent = Math.min(
        missed,
        Math.max(0, promptTokens - prevTurn.promptTokens)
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

    // Update all folds created prior to this turn
    const postFolds = this.folds.filter((f) => f.foldTurnSeq < turnSeq);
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

    for (const f of postFolds) {
      const lastMut = this.lastMutationTurnByBlock.get(f.blockId) ?? f.foldTurnSeq;
      if (lastMut < turnSeq && f.coolingTurnsRemaining > 0) {
        // Retire cooling window early once post-fold/post-rewrite prefix has warmed back up (hitRate >= 85%)
        if (hitRate >= 0.85) {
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
      if (hitRate >= 0.85) {
        rc.coolingTurnsRemaining = 0;
      } else {
        rc.coolingTurnsRemaining -= 1;
      }
    }

    let anomalyReason: string | undefined;
    if (hitRate < 0.85 && missed >= 5_000) {
      if (modelSwitch > 0) {
        anomalyReason = prevTurn === null ? "Cold Start" : `Model Switch (${prevTurn.modelKey} -> ${modelKey})`;
      } else if (foldRepay > 0) {
        anomalyReason = `Fold Re-pay (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      } else if (ttlOrExternal > 0) {
        anomalyReason =
          idleMinutes >= 1
            ? `Upstream TTL / Host Prune (idle ${idleMinutes.toFixed(1)}m)`
            : `Upstream TTL / Host Prune (LCP ${(lcpRatio * 100).toFixed(0)}%)`;
      } else {
        anomalyReason = "Large New Content";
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
