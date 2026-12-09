import { describe, expect, test } from "bun:test";
import { alignMessagesWithBranch } from "../../src/branch-align.ts";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { formatStatusBarText } from "../../src/commands.ts";
import { mergeConfigForModel } from "../../src/config.ts";
import {
  EconomicsEngine,
  computeBreakevenTurns,
  extractPricingMultipliers,
} from "../../src/economics.ts";
import { renderNudgeText } from "../../src/nudge.ts";
import { MOLT_CUSTOM_TYPE, replayBranchState } from "../../src/state.ts";
import { estimateMessagesTokens } from "../../src/tokens.ts";
import type {
  AgentMessage,
  FoldBlockRecord,
  MoltEntryData,
  SessionEntry,
} from "../../src/types.ts";

function mkMsg(id: string, parentId: string | null, message: AgentMessage): SessionEntry {
  return { id, parentId, type: "message", timestamp: message.timestamp ?? 1000, message };
}

function mkMolt(id: string, parentId: string | null, data: MoltEntryData): SessionEntry {
  return { id, parentId, type: "custom", customType: MOLT_CUSTOM_TYPE, timestamp: 5000, data };
}

describe("economics, nudge, cache-ledger", () => {
  test("extractPricingMultipliers is zero-safe and never yields Infinity when cacheRead=0", () => {
    const zeroCost = extractPricingMultipliers({
      provider: "mock-openai",
      id: "mock-gpt-text",
      api: "openai-completions",
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    });
    expect(zeroCost.r).toBe(0.1);
    expect(zeroCost.w).toBe(1.0);
    expect(zeroCost.q).toBe(4.0);

    const missingCacheRead = extractPricingMultipliers({
      provider: "custom",
      id: "m1",
      api: "anthropic-messages",
      cost: { input: 3, output: 15, cacheRead: 0, cacheWrite: 0 },
    });
    expect(missingCacheRead.r).toBe(0.1);
    expect(missingCacheRead.w).toBe(1.25);
    expect(missingCacheRead.q).toBe(5.0);

    const claude = extractPricingMultipliers({
      provider: "mock-anthropic",
      id: "mock-claude",
      api: "anthropic-messages",
      cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
    });
    expect(claude.r).toBeCloseTo(0.1, 6);
    expect(claude.w).toBeCloseTo(1.25, 6);
    expect(claude.q).toBeCloseTo(5.0, 6);
  });

  test("computeBreakevenTurns matches exact standalone formula (H2)", () => {
    const openai = { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true };
    // Example 1 from review-design.md: X=1k, S=140k, T=15k, sigma=2.5k -> n* = 2.01
    const n1 = computeBreakevenTurns({
      prefixTokensX: 1_000,
      sourceTokensS: 140_000,
      tailTokensT: 15_000,
      summaryTokensSigma: 2_500,
      pricing: openai,
    });
    expect(n1).toBeCloseTo(2.007, 2);

    // Example 2 from review-design.md: X=100k, S=40k, T=10k, sigma=1.4k -> n* = 7.00
    const n2 = computeBreakevenTurns({
      prefixTokensX: 100_000,
      sourceTokensS: 40_000,
      tailTokensT: 10_000,
      summaryTokensSigma: 1_400,
      pricing: openai,
    });
    expect(n2).toBeCloseTo(6.995, 2);
  });

  test("C2-bis & V2-C2: awaitingPostFoldUsage stays armed during fold/rewrite turn_end and clears only on post-fold turn_end", () => {
    const engine = new EconomicsEngine();
    const emptyBranchState = replayBranchState([], [], mergeConfigForModel({}));

    // Turn 15 context sends sig ""
    engine.recordSentContext({
      activeBlocksSig: "",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 160_000,
      hadTransientNudge: true,
      transientNudgeTokens: 400,
      modelKey: "p/m",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 1000,
    });

    // During Turn 15, compress commits b1@f1 -> awaitingPostFoldUsage = true
    engine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      t1FoldedTokens: 130_000,
      netSavedTokens: 128_000,
    });
    expect(engine.awaitingPostFoldUsage).toBe(true);

    // Turn 15 turn_end arrives with pre-fold usage (175k), while current branchState already has b1@f1!
    const postFoldState = { ...emptyBranchState, activeBlocksSig: "b1@f1" };
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "toolUse",
        usage: { input: 15_000, cacheRead: 160_000, cacheWrite: 0, output: 500, totalTokens: 175_500 },
      },
      currentBranchState: postFoldState,
      currentLeafId: "leaf15",
      currentModelKey: "p/m",
    });

    // MUST stay true (Turn 15 was pre-fold!) and billingBaseline must record sentSig ""!
    expect(engine.awaitingPostFoldUsage).toBe(true);
    expect(engine.billingBaseline?.activeBlocksSig).toBe("");

    // Turn 16 context sends post-fold view with sig "b1@f1"
    engine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 22_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      modelKey: "p/m",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 2000,
    });

    // Turn 16 turn_end arrives -> sentSig === currentSig ("b1@f1") -> NOW release cooldown!
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 37_000, cacheRead: 0, cacheWrite: 0, output: 200, totalTokens: 37_200 },
      },
      currentBranchState: postFoldState,
      currentLeafId: "leaf16",
      currentModelKey: "p/m",
    });
    expect(engine.awaitingPostFoldUsage).toBe(false);
    expect(engine.lastNudgeRefTokens).toBe(37_000);

    // Same for REWRITE (b1@f1 -> b1@f2): Turn 20 turn_end MUST NOT clear cooldown!
    engine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 40_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      modelKey: "p/m",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 3000,
    });
    engine.onFoldCommitted({
      hasNewT1: false,
      hasNewHighTier: false,
      t1FoldedTokens: 0,
      netSavedTokens: 100,
    });
    const postRewriteState = { ...emptyBranchState, activeBlocksSig: "b1@f2" };
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "toolUse",
        usage: { input: 45_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 45_100 },
      },
      currentBranchState: postRewriteState,
      currentLeafId: "leaf20",
      currentModelKey: "p/m",
    });
    expect(engine.awaitingPostFoldUsage).toBe(true);
    expect(engine.billingBaseline?.activeBlocksSig).toBe("b1@f1");
  });

  test("V2-H3: supersedeReads watermark calibration preserves System+Tools overhead (no 15k-25k cliff drop)", () => {
    const engine = new EconomicsEngine();
    const state = replayBranchState([], [], mergeConfigForModel({}));
    engine.billingBaseline = {
      promptTokens: 50_000,
      activeBlocksSig: "",
      leafId: "l1",
      modelKey: "p/m",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      renderedEstimate: 30_000,
      overhead: 20_000, // System prompt + tools!
      unfoldedPrunedIds: new Set(["old_pruned"]),
    };

    // New pruned entry e_new shrinks rendered messages from 30k to 29.8k (-200 tok)
    const msgs: AgentMessage[] = [
      { role: "user", content: "a".repeat(29_800 * 4) },
    ];
    const wm = engine.estimatePromptWatermark({
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(["old_pruned", "e_new"]),
      branchState: state,
      modelKey: "p/m",
    });

    // Must drop smoothly by ~200 tok (to ~49.8k), NOT cliff-drop to 29.8k!
    expect(wm.effectivePromptTokens).toBeGreaterThan(49_500);
    expect(wm.effectivePromptTokens).toBeLessThanOrEqual(50_000);
  });

  test("M4: Abort deferred debt (1st absorbed, 2nd released) & one-shot error rollback + success reset", () => {
    const engine = new EconomicsEngine();
    const state = replayBranchState([], [], mergeConfigForModel({}));

    engine.lastNudgeRefTokens = 10_000;
    engine.lastKnownPromptTokens = 50_000;

    // 1st Abort -> sets abortReanchor (does NOT immediately compute debt)
    engine.onTurnEnd({
      message: { role: "assistant", stopReason: "aborted", content: [] },
      currentBranchState: state,
      currentLeafId: "l1",
      currentModelKey: "p/m",
    });
    expect(engine.abortReanchor).toEqual({ anchor: 50_000 });
    expect(engine.absorbCount).toBe(0);

    // Next context at 55k settles 1st abort -> absorbCount = 1 (still withheld)
    engine.settleAbortReanchorIfNeeded(55_000);
    expect(engine.absorbCount).toBe(1);
    expect(engine.absorbedDebt).toBe(40_000);
    expect(engine.lastNudgeRefTokens).toBe(55_000);

    // 2nd Abort at 70k -> next context at 75k -> absorbCount = 2 (debt now payable!)
    engine.lastKnownPromptTokens = 70_000;
    engine.onTurnEnd({
      message: { role: "assistant", stopReason: "aborted", content: [] },
      currentBranchState: state,
      currentLeafId: "l2",
      currentModelKey: "p/m",
    });
    engine.settleAbortReanchorIfNeeded(75_000);
    expect(engine.absorbCount).toBe(2);
    expect(engine.absorbedDebt).toBe(55_000);

    // One-shot error rollback test
    engine.lastShownTurnByTier[1] = 3;
    const cfg = mergeConfigForModel({});
    engine.commitNudge(
      {
        shouldNudge: true,
        reason: "normal_t1",
        mode: "normal",
        primaryTier: 1,
        t1Candidates: [],
        t1TotalTokens: 100_000,
        distillationCandidates: [],
        piggybackDistillation: [],
        effectivePromptTokens: 110_000,
        contextWindow: 200_000,
        usagePct: 0.55,
        growthSinceRef: 100_000,
        breakdown: { toolTokens: 0, codeTokens: 0, summaryTokens: 0, textTokens: 0, totalTokens: 0, toolPct: 0, codePct: 0, textPct: 0 },
        tokenCountSource: "usage",
      },
      cfg,
      400
    );
    expect(engine.lastShownTurnByTier[1]).toBe(engine.currentTurnSeq);

    // HTTP 500 -> rolls back snapshot once & sets nudgeHoldUntilSuccess
    engine.onProviderError();
    expect(engine.lastShownTurnByTier[1]).toBe(3);
    expect(engine.nudgeHoldUntilSuccess).toBe(true);

    // Subsequent turn_end(error) -> idempotent, NO double rollback!
    engine.lastShownTurnByTier[1] = 99;
    engine.onTurnEnd({
      message: { role: "assistant", stopReason: "error", content: [] },
      currentBranchState: state,
      currentLeafId: "l3",
      currentModelKey: "p/m",
    });
    expect(engine.lastShownTurnByTier[1]).toBe(99);
    expect(engine.nudgeHoldUntilSuccess).toBe(true);

    // Normal turn_end clears nudgeHoldUntilSuccess
    engine.onTurnEnd({
      message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "ok" }] },
      currentBranchState: state,
      currentLeafId: "l4",
      currentModelKey: "p/m",
    });
    expect(engine.nudgeHoldUntilSuccess).toBe(false);
  });

  test("V2-C1 & V2-C3: T1 piggyback distillation, escalationBand cooldown preventing spam, and nudge hides window %", () => {
    // Build a branch with 5 old T1 blocks (each 1k summary = 5k >= tier2MinSummaryTokens 4k) + fresh foldable messages
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const addMsg = (id: string, msg: AgentMessage) => {
      branch.push(mkMsg(id, prev, msg));
      liveMsgs.push(structuredClone(msg));
      prev = id;
    };

    addMsg("u0", { role: "user", content: "root goal", timestamp: 1000 });
    const oldBlocks: FoldBlockRecord[] = [];
    for (let b = 1; b <= 5; b++) {
      const aId = `ea${b}`;
      const rId = `er${b}`;
      addMsg(aId, { role: "assistant", content: [{ type: "text", text: `block ${b} raw` }], timestamp: 1000 + b * 10 });
      addMsg(rId, { role: "user", content: `block ${b} detail`, timestamp: 1005 + b * 10 });
      oldBlocks.push({
        blockId: `b${b}`,
        tier: 1,
        startEntryId: aId,
        endEntryId: rId,
        startRef: `m${String(b * 2).padStart(4, "0")}`,
        endRef: `m${String(b * 2 + 1).padStart(4, "0")}`,
        directEntryIds: [aId, rId],
        directBlockIds: [],
        effectiveEntryIds: [aId, rId],
        summary: "S".repeat(4000), // 1000 tok each -> 5000 tok total!
        compressedTokens: 20_000,
        sourceTokens: 20_000,
        summaryTokens: 1_000,
        mediaRefs: [],
        occurredStart: 1000,
        occurredEnd: 1100,
        createdAt: 2000,
        compressCallId: "cc_old",
      });
    }
    branch.push(mkMolt("f_old", prev, { v: 1, op: "fold", blocks: oldBlocks, compressCallId: "cc_old" }));
    prev = "f_old";

    // Add 6 qualifying assistant turns so b1..b5 age to "old" (>= 5) + big raw tool outputs
    for (let t = 1; t <= 6; t++) {
      addMsg(`at${t}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `tr_${t}`, name: "read", arguments: { path: `p${t}.ts` } }],
        timestamp: 3000 + t * 10,
      });
      addMsg(`rt${t}`, {
        role: "toolResult",
        toolCallId: `tr_${t}`,
        toolName: "read",
        content: [{ type: "text", text: "Z".repeat(40_000) }], // 10k tok each
        timestamp: 3005 + t * 10,
      });
    }

    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 20_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 2_000,
    });
    const aligned = alignMessagesWithBranch(liveMsgs, branch);
    const state = replayBranchState(aligned.postResetBranch, aligned.activeNodes, cfg);
    expect(state.activeBlocks.every((b) => b.age === "old")).toBe(true);

    // 1. Piggyback distillation fires alongside Normal T1!
    const engine = new EconomicsEngine();
    const model = {
      provider: "mock-openai",
      id: "mock-gpt-vision",
      api: "openai-completions",
      contextWindow: 200_000,
      cost: { input: 2.5, output: 10, cacheRead: 0.25, cacheWrite: 2.5 },
    };
    const dec = engine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: cfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });

    expect(dec.shouldNudge).toBe(true);
    expect(dec.primaryTier).toBe(1);
    expect(dec.piggybackDistillation.length).toBe(1);
    expect(dec.piggybackDistillation[0]!.startBlockId).toBe("b1");
    expect(dec.piggybackDistillation[0]!.endBlockId).toBe("b5");

    // Verify rendered nudge has NO window % and DOES have candidate breakdown & piggyback section
    const nudgeText = renderNudgeText(dec, cfg);
    expect(nudgeText).toContain("[FOLDABLE RANGES (Tier 1)]");
    expect(nudgeText).toContain("[DISTILLATION TARGETS — piggyback");
    expect(nudgeText).toContain("b1..b5 -> Tier 2");
    expect(nudgeText).not.toMatch(/\d+%\s*(of|full|used|window|context|limit)/i);

    // 2. Escalation band (82%) cooldown prevents consecutive-turn spam after refusal (V2-C3)
    const escEngine = new EconomicsEngine();
    const escCfg = mergeConfigForModel({
      nudgeGrowthTokens: 150_000, // T1 won't fire in normal zone
      preserveRecentMessages: 1,
      preserveRecentTokens: 2_000,
    });
    escEngine.billingBaseline = {
      promptTokens: 164_000, // 82% of 200k -> escalationBand!
      activeBlocksSig: state.activeBlocksSig,
      leafId: prev,
      modelKey: "mock-openai/mock-gpt-vision",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      renderedEstimate: 60_000,
      overhead: 104_000,
      unfoldedPrunedIds: new Set(),
    };
    escEngine.lastNudgeRefTokens = 160_000;
    escEngine.currentTurnSeq = 10;

    const escDec1 = escEngine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: escCfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(escDec1.shouldNudge).toBe(true);
    expect(escDec1.mode).toBe("escalation");
    expect(escDec1.primaryTier).toBe(2);

    // Commit nudge, model refuses -> Turn 11 (1 turn later, small growth) MUST NOT spam!
    escEngine.commitNudge(escDec1, escCfg, 300);
    escEngine.currentTurnSeq = 11;
    const escDec2 = escEngine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: escCfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(escDec2.shouldNudge).toBe(false);

    // Turn 13 (3 turns later) -> cooldown expires, allowed again!
    escEngine.currentTurnSeq = 13;
    const escDec3 = escEngine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: escCfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(escDec3.shouldNudge).toBe(true);
  });

  test("CacheLedger maintains strict conservation identity and accurate post-hoc FOLD ECONOMICS without double-counting w*sigma", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["system prompt"]);

    // Turn 1: Cold start (10k prompt, 0 cacheRead) -> attributed to modelSwitch
    ledger.recordOutboundContext([{ role: "user", content: "hi" }], "openai/gpt", 1_000);
    const t1 = ledger.recordTurnUsage({
      usage: { input: 10_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 10_100 },
      modelKey: "openai/gpt",
      nowMs: 1_000,
    })!;
    expect(
      t1.cacheRead +
        t1.attribution.newContent +
        t1.attribution.foldRepay +
        t1.attribution.modelSwitch +
        t1.attribution.ttlOrExternal
    ).toBe(t1.promptTokens);
    expect(t1.attribution.modelSwitch).toBe(10_000);

    // Turn 2: Steady growth (12k prompt, 10k cacheRead, 2k newContent)
    ledger.recordOutboundContext(
      [
        { role: "user", content: "hi" },
        { role: "user", content: "more" },
      ],
      "openai/gpt",
      2_000
    );
    const t2 = ledger.recordTurnUsage({
      usage: { input: 2_000, cacheRead: 10_000, cacheWrite: 0, output: 100, totalTokens: 12_100 },
      modelKey: "openai/gpt",
      nowMs: 2_000,
    })!;
    expect(t2.attribution.newContent).toBe(2_000);
    expect(t2.attribution.foldRepay).toBe(0);

    // Register fold b1 (S=50k, sigma=1k, X=1k, OpenAI r=0.1, w=1.0, q=4.0)
    ledger.registerFold({
      blockId: "b1",
      tier: 1,
      sourceTokensS: 50_000,
      summaryTokensSigma: 1_000,
      prefixTokensX: 1_000,
      pricing: { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true },
    });

    // Turn 3 (the compress turn itself, foldTurnSeq === 3): fold hasn't taken effect yet!
    ledger.recordOutboundContext(
      [
        { role: "user", content: "hi" },
        { role: "user", content: "more" },
      ],
      "openai/gpt",
      3_000
    );
    ledger.recordTurnUsage({
      usage: { input: 1_000, cacheRead: 12_000, cacheWrite: 0, output: 200, totalTokens: 13_200 },
      modelKey: "openai/gpt",
      nowMs: 3_000,
    });

    // Turn 4 (first post-fold turn inside 4-turn cooling window): prompt dropped to 10k, cacheRead=2k, missed=8k -> foldRepay=8k!
    ledger.recordOutboundContext([{ role: "user", content: "[Folded b1]" }], "openai/gpt", 4_000);
    const t4 = ledger.recordTurnUsage({
      usage: { input: 8_000, cacheRead: 2_000, cacheWrite: 0, output: 100, totalTokens: 10_100 },
      modelKey: "openai/gpt",
      nowMs: 4_000,
    })!;
    expect(t4.attribution.foldRepay).toBe(8_000);
    expect(
      t4.cacheRead +
        t4.attribution.newContent +
        t4.attribution.foldRepay +
        t4.attribution.modelSwitch +
        t4.attribution.ttlOrExternal
    ).toBe(t4.promptTokens);

    // Verify post-hoc ΔC1_actual = r*X + w*T_measured + q*sigma (NO extra w*sigma!)
    // = 0.1*1000 + 1.0*8000 + 4.0*1000 = 100 + 8000 + 4000 = 12_100
    // perTurnSavings = 0.1*(50000 - 1000) = 4900 -> n* = 12100 / 4900 = 2.469
    const f1 = ledger.getFolds()[0]!;
    expect(f1.measuredRepayT).toBe(8_000);
    expect(f1.actualCostC1).toBeCloseTo(12_100, 4);
    expect(f1.actualBreakevenTurns).toBeCloseTo(12_100 / 4_900, 3);
    expect(f1.status).toBe("REPAYING");

    // 2 more turns -> turnsSinceFold = 3 >= 2.47 -> PAID BACK!
    for (let k = 0; k < 2; k++) {
      ledger.recordOutboundContext([{ role: "user", content: "[Folded b1]" }], "openai/gpt", 5_000 + k * 1000);
      ledger.recordTurnUsage({
        usage: { input: 200, cacheRead: 10_000, cacheWrite: 0, output: 50, totalTokens: 10_250 },
        modelKey: "openai/gpt",
        nowMs: 5_000 + k * 1000,
      });
    }
    expect(f1.status).toBe("PAID BACK");

    const reportFull = ledger.formatReport(true);
    expect(reportFull).toContain("=== GRAND LEDGER ===");
    expect(reportFull).toContain("=== FOLD ECONOMICS ===");
    expect(reportFull).toContain("PAID BACK");
    expect(reportFull).toContain("=== ANOMALY LINE ITEMS ===");
    expect(reportFull).toContain("=== ALL TURN LINE ITEMS ===");
  });

  test("CacheLedger active cache-health guard: detects prefix_drift (2t), cache_frozen (3t), upstream_cache_drop (3t), ignores transient nudges / host prunes / idle TTL, and auto-recovers", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash("SYS_STATIC");
    const model = "linuxdo/deepseek-v4.1-flash";

    const fakeBranchState = {
      enabled: true,
      blocks: new Map(),
      activeBlocks: [],
      activeBlocksSig: "",
      consumedCompressCallIds: new Set<string>(),
      nextBlockSeq: 1,
      totalAssistantTurns: 0,
    };
    const fakeCtx = {
      sessionManager: { getBranch: () => [], getLeafId: () => null },
      ui: {
        theme: {
          fg: (color: string, text: string) => `<${color}>${text}</${color}>`,
        },
      },
    } as never;

    // --- Part A: Outbound prefix_drift fires after 2 consecutive mutated turns ---
    const u1: AgentMessage = { role: "user", content: "[m0001] start", timestamp: 1000 };
    const a1: AgentMessage = { role: "assistant", content: [{ type: "text", text: "ok" }], timestamp: 1001 };

    // Turn 1: baseline
    ledger.recordOutboundContext(
      [u1, a1, { role: "developer", content: "[m0108] retry", timestamp: 1002 }],
      model,
      10_000
    );
    ledger.recordTurnUsage({
      usage: { input: 200, cacheRead: 58_240, cacheWrite: 0, output: 20, totalTokens: 58_460 },
      modelKey: model,
      nowMs: 10_000,
    });
    expect(ledger.getHealthAlert()).toBeNull();
    expect(formatStatusBarText(fakeBranchState, fakeCtx, ledger)).toBe("<muted>molt: ready</muted>");

    // Turn 2: 1st interior mutation at msg#2 (developer) -> streak=1, no alert yet
    ledger.recordOutboundContext(
      [
        u1,
        a1,
        { role: "developer", content: "[m0110] retry", timestamp: 1002 },
        { role: "assistant", content: [{ type: "text", text: "step 2" }], timestamp: 1003 },
      ],
      model,
      20_000
    );
    ledger.recordTurnUsage({
      usage: { input: 1_000, cacheRead: 58_240, cacheWrite: 0, output: 20, totalTokens: 59_260 },
      modelKey: model,
      nowMs: 20_000,
    });
    expect(ledger.getHealthAlert()).toBeNull();

    // Turn 3: 2nd consecutive interior mutation at msg#2 -> prefix_drift alert fires!
    ledger.recordOutboundContext(
      [
        u1,
        a1,
        { role: "developer", content: "[m0112] retry", timestamp: 1002 },
        { role: "assistant", content: [{ type: "text", text: "step 2" }], timestamp: 1003 },
        { role: "assistant", content: [{ type: "text", text: "step 3" }], timestamp: 1004 },
      ],
      model,
      30_000
    );
    ledger.recordTurnUsage({
      usage: { input: 2_000, cacheRead: 58_240, cacheWrite: 0, output: 20, totalTokens: 60_260 },
      modelKey: model,
      nowMs: 30_000,
    });
    const driftAlert = ledger.getHealthAlert();
    expect(driftAlert?.kind).toBe("prefix_drift");
    expect(driftAlert?.consecutiveTurns).toBe(2);
    expect(driftAlert?.drift?.messageIndex).toBe(2);
    expect(driftAlert?.drift?.messageRole).toBe("developer");

    const firstToast = ledger.consumePendingNotification();
    expect(firstToast).toContain("msg #2 (developer)");
    expect(firstToast).toContain("/molt cache");
    // Same incident must NOT spam notification a second time (even if drift messageIndex shifts!)
    expect(ledger.consumePendingNotification()).toBeNull();
    ledger.recordOutboundContext(
      [
        u1,
        a1,
        { role: "developer", content: "[m0112] retry", timestamp: 1002 },
        { role: "assistant", content: [{ type: "text", text: "step 2 mutated" }], timestamp: 1003 },
        { role: "assistant", content: [{ type: "text", text: "step 3" }], timestamp: 1004 },
        { role: "assistant", content: [{ type: "text", text: "step 3b" }], timestamp: 10045 },
      ],
      model,
      35_000
    );
    ledger.recordTurnUsage({
      usage: { input: 2_200, cacheRead: 58_240, cacheWrite: 0, output: 20, totalTokens: 60_460 },
      modelKey: model,
      nowMs: 35_000,
    });
    expect(ledger.getHealthAlert()?.consecutiveTurns).toBe(3);
    expect(ledger.getHealthAlert()?.drift?.messageIndex).toBe(3);
    expect(ledger.consumePendingNotification()).toBeNull();

    // Status bar turns warning color with drift badge & /molt cache includes ALERT line
    const barDrift = formatStatusBarText(fakeBranchState, fakeCtx, ledger);
    expect(barDrift).toContain("<warning>");
    expect(barDrift).toContain("cache drift @msg#3");
    expect(ledger.formatReport(false)).toContain("ALERT:");

    // Turn 4: prefix stabilizes -> alert clears automatically!
    const stablePrefix: AgentMessage[] = [
      u1,
      a1,
      { role: "developer", content: "[m0112] retry", timestamp: 1002 },
      { role: "assistant", content: [{ type: "text", text: "step 2 mutated" }], timestamp: 1003 },
      { role: "assistant", content: [{ type: "text", text: "step 3" }], timestamp: 1004 },
      { role: "assistant", content: [{ type: "text", text: "step 3b" }], timestamp: 10045 },
      { role: "assistant", content: [{ type: "text", text: "step 4" }], timestamp: 1005 },
    ];
    ledger.recordOutboundContext(stablePrefix, model, 40_000);
    ledger.recordTurnUsage({
      usage: { input: 500, cacheRead: 60_500, cacheWrite: 0, output: 20, totalTokens: 61_020 },
      modelKey: model,
      nowMs: 40_000,
    });
    expect(ledger.getHealthAlert()).toBeNull();
    expect(formatStatusBarText(fakeBranchState, fakeCtx, ledger)).toBe("<muted>molt: ready</muted>");

    // --- Part B: Transient <molt-nudge> removal & host prunedAt NEVER trigger false drift ---
    const trBase: AgentMessage = {
      role: "toolResult",
      toolCallId: "tc1",
      toolName: "read",
      content: [
        { type: "text", text: "[m0005] file body" },
        { type: "text", text: "<molt-nudge>compress now</molt-nudge>" },
      ],
      timestamp: 1006,
    };
    ledger.recordOutboundContext([...stablePrefix, trBase], model, 50_000, {
      transientTailTokens: 200,
    });
    ledger.recordTurnUsage({
      usage: { input: 600, cacheRead: 61_000, cacheWrite: 0, output: 20, totalTokens: 61_620 },
      modelKey: model,
      nowMs: 50_000,
    });
    // Next turn: inline <molt-nudge> removed AND omp sets prunedAt on trBase -> ZERO drift!
    const trPruned: AgentMessage = {
      role: "toolResult",
      toolCallId: "tc1",
      toolName: "read",
      content: [{ type: "text", text: "[m0005] [superseded]" }],
      prunedAt: 55_000,
      timestamp: 1006,
    };
    ledger.recordOutboundContext([...stablePrefix, trPruned], model, 60_000);
    ledger.recordTurnUsage({
      usage: { input: 500, cacheRead: 61_000, cacheWrite: 0, output: 20, totalTokens: 61_520 },
      modelKey: model,
      nowMs: 60_000,
    });
    expect(ledger.getHealthAlert()).toBeNull();

    // --- Part C: Prefix unchanged, yet cacheRead freezes at 58,240 for 3 fast turns -> cache_frozen alert ---
    const frozenMsgs = [...stablePrefix, trPruned];
    for (let k = 0; k < 4; k++) {
      frozenMsgs.push({
        role: "assistant",
        content: [{ type: "text", text: `frozen turn ${k}` }],
        timestamp: 2000 + k,
      });
      ledger.recordOutboundContext(frozenMsgs, model, 70_000 + k * 10_000);
      ledger.recordTurnUsage({
        usage: {
          input: 4_000 + k * 2_000,
          cacheRead: 58_240,
          cacheWrite: 0,
          output: 50,
          totalTokens: 62_290 + k * 2_000,
        },
        modelKey: model,
        nowMs: 70_000 + k * 10_000,
      });
      // k=0 establishes baseline cacheRead=58_240; k=1 (streak 1), k=2 (streak 2), k=3 (streak 3 -> alert!)
      if (k < 3) {
        expect(ledger.getHealthAlert()).toBeNull();
      }
    }
    const frozenAlert = ledger.getHealthAlert();
    expect(frozenAlert?.kind).toBe("cache_frozen");
    expect(frozenAlert?.consecutiveTurns).toBe(3);
    expect(ledger.consumePendingNotification()).toContain("frozen at 58.2K");
    expect(ledger.formatHealthAlertBadge()).toContain("cache frozen 58.2K");

    // --- Part D: Idle TTL gap (>2m) resets frozen streak & never falsely alerts ---
    frozenMsgs.push({ role: "assistant", content: [{ type: "text", text: "after idle" }], timestamp: 2010 });
    ledger.recordOutboundContext(frozenMsgs, model, 70_000 + 3 * 10_000 + 5 * 60_000);
    ledger.recordTurnUsage({
      usage: { input: 60_000, cacheRead: 10_000, cacheWrite: 0, output: 50, totalTokens: 70_050 },
      modelKey: model,
      nowMs: 70_000 + 3 * 10_000 + 5 * 60_000,
    });
    expect(ledger.getHealthAlert()).toBeNull();

    // --- Part E: Non-caching model (cacheRead === 0 every turn) NEVER triggers frozen/drop alert ---
    const noCacheLedger = new CacheLedger();
    noCacheLedger.setSystemPromptHash("SYS");
    const ncMsgs: AgentMessage[] = [{ role: "user", content: "hi", timestamp: 1 }];
    for (let k = 0; k < 5; k++) {
      ncMsgs.push({ role: "assistant", content: [{ type: "text", text: `r${k}` }], timestamp: 2 + k });
      noCacheLedger.recordOutboundContext(ncMsgs, "nocache/model", 1000 + k * 5000);
      noCacheLedger.recordTurnUsage({
        usage: { input: 20_000 + k * 2_000, cacheRead: 0, cacheWrite: 0, output: 50, totalTokens: 20_050 + k * 2_000 },
        modelKey: "nocache/model",
        nowMs: 1000 + k * 5000,
      });
      expect(noCacheLedger.getHealthAlert()).toBeNull();
    }
  });

  test("normal_cooldown diagnostic, deferred-nudge tightening after 2 ignored nudges, and clean rollback/reset", () => {
    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 10_000,
      growthFloorTokens: 4_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 100,
      maxBreakevenTurnsNormal: 20.0,
    });
    const model = {
      provider: "linuxdo",
      id: "deepseek-v4.1-flash",
      api: "openai-completions",
      contextWindow: 200_000,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    };

    // Build branch with > 20K foldable tokens (>= 2 * effectiveT1Threshold = 20K)
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "text", text: "A".repeat(90_000) }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "assistant",
        content: [{ type: "text", text: "B".repeat(2_000) }],
        timestamp: 1002,
      }),
      mkMsg("e4", "e3", { role: "user", content: "latest prompt", timestamp: 1003 }),
    ];
    const msgs = branch.map((e) => e.message!);
    const alignment = alignMessagesWithBranch(msgs, branch);
    const branchState = replayBranchState(alignment.postResetBranch, alignment.activeNodes, cfg);

    const econ = new EconomicsEngine();
    const actualRenderedEst = estimateMessagesTokens(msgs);
    const setPrompt = (promptTokens: number) => {
      econ.billingBaseline = {
        promptTokens,
        activeBlocksSig: branchState.activeBlocksSig,
        leafId: "e4",
        modelKey: "linuxdo/deepseek-v4.1-flash",
        hadTransientNudge: false,
        transientNudgeTokens: 0,
        renderedEstimate: actualRenderedEst,
        overhead: Math.max(0, promptTokens - actualRenderedEst),
        unfoldedPrunedIds: new Set(),
      };
    };

    // 1st nudge at 30K
    setPrompt(30_000);
    const d1 = econ.evaluateNudge({
      alignment,
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(),
      branchState,
      config: cfg,
      model,
      modelKey: "linuxdo/deepseek-v4.1-flash",
    });
    expect(d1.shouldNudge).toBe(true);
    expect(d1.deferredNudgeCount).toBeUndefined();
    econ.commitNudge(d1, cfg, 300);
    expect(econ.ignoredT1NudgeCount).toBe(1);

    // 2K growth later (32K < 30K + 4K): MUST report `normal_cooldown` (NOT `below_threshold`!)
    setPrompt(32_000);
    const dCool1 = econ.evaluateNudge({
      alignment,
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(),
      branchState,
      config: cfg,
      model,
      modelKey: "linuxdo/deepseek-v4.1-flash",
      dryRun: true,
    });
    expect(dCool1.shouldNudge).toBe(false);
    expect(dCool1.reason).toBe("normal_cooldown");
    expect(dCool1.nextCooldownPromptTokens).toBe(34_000);
    expect(dCool1.deferredNudgeCount).toBe(1);

    // 2nd nudge at 34K (+4K full growthFloor)
    setPrompt(34_000);
    const d2 = econ.evaluateNudge({
      alignment,
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(),
      branchState,
      config: cfg,
      model,
      modelKey: "linuxdo/deepseek-v4.1-flash",
    });
    expect(d2.shouldNudge).toBe(true);
    expect(d2.deferredNudgeCount).toBe(1);
    econ.commitNudge(d2, cfg, 300);
    expect(econ.ignoredT1NudgeCount).toBe(2);

    // Now ignoredT1NudgeCount === 2 AND t1TotalTokens >= 20K (2 * effectiveT1Threshold):
    // cooldown halves from 4K -> 2K! So at 35K it reports next at 36K, and at 36K it fires with firmer Note (zero %)!
    setPrompt(35_000);
    const dCool2 = econ.evaluateNudge({
      alignment,
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(),
      branchState,
      config: cfg,
      model,
      modelKey: "linuxdo/deepseek-v4.1-flash",
      dryRun: true,
    });
    expect(dCool2.shouldNudge).toBe(false);
    expect(dCool2.reason).toBe("normal_cooldown");
    expect(dCool2.nextCooldownPromptTokens).toBe(36_000);
    expect(dCool2.deferredNudgeCount).toBe(2);

    setPrompt(36_000);
    const d3 = econ.evaluateNudge({
      alignment,
      renderedMessages: msgs,
      unfoldedPrunedIds: new Set(),
      branchState,
      config: cfg,
      model,
      modelKey: "linuxdo/deepseek-v4.1-flash",
    });
    expect(d3.shouldNudge).toBe(true);
    expect(d3.deferredNudgeCount).toBe(2);
    const firmerText = renderNudgeText(d3, cfg);
    expect(firmerText).toContain("Substantial settled history");
    expect(firmerText).toContain("2 deferred nudges");
    // No window utilization % in the firmer note line!
    expect(firmerText.split("\n").find((l) => l.includes("Substantial settled history"))).not.toContain("%");

    // Provider error rolls back ignoredT1NudgeCount cleanly
    econ.commitNudge(d3, cfg, 300);
    expect(econ.ignoredT1NudgeCount).toBe(3);
    econ.onProviderError();
    expect(econ.ignoredT1NudgeCount).toBe(2);

    // Successful fold resets ignoredT1NudgeCount to 0
    econ.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      t1FoldedTokens: 20_000,
      netSavedTokens: 19_000,
    });
    expect(econ.ignoredT1NudgeCount).toBe(0);
  });
});
