import { describe, expect, test } from "bun:test";
import { alignMessagesWithBranch, extractBranchNodes } from "../../src/branch-align.ts";
import {
  CacheLedger,
  computeOutboundFingerprints,
  computeWeightedLcpRatio,
} from "../../src/cache-ledger.ts";
import { registerMoltCommand } from "../../src/commands.ts";
import { DEFAULT_CONFIG, mergeConfigForModel } from "../../src/config.ts";
import {
  EconomicsEngine,
  computeBreakevenTurns,
  countToolRoundsSinceLastHumanUser,
  discoverDistillationCandidates,
  extractPricingMultipliers,
  toGatePricing,
} from "../../src/economics.ts";
import { buildFoldedView } from "../../src/fold-view.ts";
import {
  embedMediaRefsInSummary,
  extractMediaRefsFromMessages,
  extractPersistentRefsFromText,
  mergeMediaRefs,
} from "../../src/media.ts";
import { injectTransientNudge, renderNudgeText } from "../../src/nudge.ts";
import { STATIC_MOLT_DOCTRINE } from "../../src/prompts.ts";
import {
  MOLT_CUSTOM_TYPE,
  cloneWithoutSymbols,
  getBlockCurrentTurnMutationState,
  replayBranchState,
} from "../../src/state.ts";
import { estimateMessagesTokens } from "../../src/tokens.ts";
import {
  createCompressTool,
  parseCompressContent,
} from "../../src/tools/compress.ts";
import { formatMoltStatusReport } from "../../src/tools/status.ts";
import type {
  AgentMessage,
  CommandDefinition,
  ExtensionAPI,
  ExtensionContext,
  FoldBlockRecord,
  LiveFoldBlock,
  ModelInfo,
  MoltEntryData,
  NudgeDecision,
  SessionEntry,
} from "../../src/types.ts";

function mkMsg(
  id: string,
  parentId: string | null,
  message: AgentMessage
): SessionEntry {
  return {
    id,
    parentId,
    type: "message",
    timestamp: message.timestamp ?? 1000,
    message,
  };
}

function mkMolt(
  id: string,
  parentId: string | null,
  data: MoltEntryData
): SessionEntry {
  return {
    id,
    parentId,
    type: "custom",
    customType: MOLT_CUSTOM_TYPE,
    timestamp: 5000,
    data,
  };
}

const DEEPSEEK_MODEL: ModelInfo = {
  provider: "magpie",
  id: "group/deepseek",
  api: "openai-completions",
  contextWindow: 128_000,
  cost: { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 },
};

describe("Live-test defect fixes F1–F9 regression suite", () => {
  test("F1 Part 1 & 2: active-tail carrier retained 1 turn without ZYt, co-elides resolved failed retries, elides once settled", () => {
    const ZYt = Symbol("agent.message.contextHistoryIndex");
    const b1: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e3",
      startRef: "m0002",
      endRef: "m0003",
      directEntryIds: ["e2", "e3"],
      directBlockIds: [],
      effectiveEntryIds: ["e2", "e3"],
      summary: "Folded phase 1 summary with key paths and line numbers.",
      topic: "Phase 1",
      compressedTokens: 8_000,
      sourceTokens: 8_000,
      summaryTokens: 120,
      mediaRefs: [],
      occurredStart: 1001,
      occurredEnd: 1002,
      createdAt: 2000,
      compressCallId: "cc_ok",
    };

    // Scenario A: 2 failed pure compress retries followed by 1 succeeded compress (active tail — no reply yet!)
    const branchActive: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root task", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "work 1" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "work 2", timestamp: 1002 }),
      mkMsg("e4", "e3", { role: "user", content: "now fold phase 1 and continue", timestamp: 1003 }),
      mkMsg("e5", "e4", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_err1", name: "compress", arguments: { content: "bad" } }],
        timestamp: 1004,
      }),
      mkMsg("e6", "e5", {
        role: "toolResult",
        toolCallId: "cc_err1",
        toolName: "compress",
        isError: true,
        content: [{ type: "text", text: "[compress rejected] 0 chars" }],
        timestamp: 1005,
      }),
      mkMsg("e7", "e6", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_err2", name: "compress", arguments: { content: "bad2" } }],
        timestamp: 1006,
      }),
      mkMsg("e8", "e7", {
        role: "toolResult",
        toolCallId: "cc_err2",
        toolName: "compress",
        isError: true,
        content: [{ type: "text", text: "[compress rejected] protected m0004" }],
        timestamp: 1007,
      }),
      mkMsg("e9", "e8", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_ok", name: "compress", arguments: { content: "m0002..m0003 ..." } }],
        timestamp: 1008,
      }),
      mkMolt("f1", "e9", { v: 1, op: "fold", blocks: [b1], compressCallId: "cc_ok" }),
      mkMsg("e10", "f1", {
        role: "toolResult",
        toolCallId: "cc_ok",
        toolName: "compress",
        content: [{ type: "text", text: "[Folded b1 (T1, m0002..m0003). Do NOT call compress again. Continue the user's current task.]" }],
        timestamp: 1009,
      }),
    ];

    const liveActive: AgentMessage[] = branchActive
      .filter((e) => e.type === "message")
      .map((e, i) => {
        const m = structuredClone(e.message!);
        (m as unknown as Record<symbol, unknown>)[ZYt] = i;
        return m;
      });

    const alignedActive = alignMessagesWithBranch(liveActive, branchActive);
    const stateActive = replayBranchState(
      alignedActive.postResetBranch,
      alignedActive.activeNodes,
      DEFAULT_CONFIG
    );
    const viewActive = buildFoldedView(liveActive, alignedActive, stateActive);

    // Failed retries cc_err1 & cc_err2 IMMEDIATELY elided; cc_ok RETAINED for this 1 turn!
    expect(viewActive.elidedCarrierCallIds).toEqual(["cc_err2", "cc_err1"]);
    expect(viewActive.retainedCarrierCallIds).toEqual(["cc_ok"]);
    expect(viewActive.retainedTailCarrierTokens).toBeGreaterThan(0);
    // Outbound messages: [e1, FoldBlock(b1), e4, A_ok(cloned), TR_ok(cloned)]
    expect(viewActive.messages.length).toBe(5);
    const rawActive = JSON.stringify(viewActive.messages);
    expect(rawActive).not.toContain("cc_err1");
    expect(rawActive).not.toContain("cc_err2");
    expect(rawActive).toContain("cc_ok");

    // b1 anchor & e4 PRESERVE ZYt; retained tail A_ok & TR_ok MUST have ZYt stripped!
    expect((viewActive.messages[1] as unknown as Record<symbol, unknown>)[ZYt]).toBe(1);
    expect((viewActive.messages[2] as unknown as Record<symbol, unknown>)[ZYt]).toBe(3);
    expect(Object.getOwnPropertySymbols(viewActive.messages[3]!)).toEqual([]);
    expect(Object.getOwnPropertySymbols(viewActive.messages[4]!)).toEqual([]);

    // Scenario B: Next turn after assistant replies normally -> cc_ok is NOW elided too!
    const branchSettled: SessionEntry[] = [
      ...branchActive,
      mkMsg("e11", "e10", { role: "assistant", content: [{ type: "text", text: "Continuing task now." }], timestamp: 1010 }),
      mkMsg("e12", "e11", { role: "user", content: "next question", timestamp: 1011 }),
    ];
    const liveSettled: AgentMessage[] = branchSettled
      .filter((e) => e.type === "message")
      .map((e, i) => {
        const m = structuredClone(e.message!);
        (m as unknown as Record<symbol, unknown>)[ZYt] = i;
        return m;
      });
    const alignedSettled = alignMessagesWithBranch(liveSettled, branchSettled);
    const stateSettled = replayBranchState(
      alignedSettled.postResetBranch,
      alignedSettled.activeNodes,
      DEFAULT_CONFIG
    );
    const viewSettled = buildFoldedView(liveSettled, alignedSettled, stateSettled);

    expect(viewSettled.retainedCarrierCallIds).toEqual([]);
    expect(viewSettled.retainedTailCarrierTokens).toBe(0);
    expect(viewSettled.elidedCarrierCallIds).toContain("cc_ok");
    expect(viewSettled.elidedCarrierCallIds).toContain("cc_err1");
    expect(viewSettled.elidedCarrierCallIds).toContain("cc_err2");
    // Outbound messages: [e1, FoldBlock(b1), e4, e11, e12] — prefix [0..2] 100% identical to Turn +1!
    expect(viewSettled.messages.length).toBe(5);
    expect(JSON.stringify(viewSettled.messages.slice(0, 3))).toBe(
      JSON.stringify(viewActive.messages.slice(0, 3))
    );

    // Scenario C: Unresolved failed compress (no succeeding A_ok yet) stays visible!
    const branchUnresolved = branchActive.slice(0, 6); // ends at TR_err1
    const liveUnresolved = branchUnresolved
      .filter((e) => e.type === "message")
      .map((e) => structuredClone(e.message!));
    const alignedUnres = alignMessagesWithBranch(liveUnresolved, branchUnresolved);
    const stateUnres = replayBranchState(
      alignedUnres.postResetBranch,
      alignedUnres.activeNodes,
      DEFAULT_CONFIG
    );
    const viewUnres = buildFoldedView(liveUnresolved, alignedUnres, stateUnres);
    expect(JSON.stringify(viewUnres.messages)).toContain("cc_err1");
  });

  test("F1 Part 3: same-turn repeat-fold / repeat-rewrite guard stops spin without error, unlocked by decompress or new human turn", async () => {
    const entries: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "Root task", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "A".repeat(4000) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "mid work", timestamp: 1002 }),
      mkMsg("e4", "e3", { role: "assistant", content: [{ type: "text", text: "B".repeat(4000) }], timestamp: 1003 }),
      mkMsg("e5", "e4", { role: "user", content: "Please summarize and compress older work now.", timestamp: 1004 }),
    ];
    let seq = 0;
    const pi: ExtensionAPI = {
      typebox: {
        Type: {
          Object: (p) => p,
          String: (o) => o,
          Number: (o) => o,
          Boolean: (o) => o,
          Optional: (s) => s,
        },
      },
      on() {},
      registerTool() {},
      registerCommand() {},
      appendEntry(customType, data) {
        const id = `m_${++seq}`;
        entries.push({
          id,
          parentId: entries[entries.length - 1]!.id,
          type: "custom",
          customType,
          timestamp: Date.now(),
          data,
        });
      },
    };
    const ctx: ExtensionContext = {
      sessionManager: {
        getBranch: () => entries,
        getLeafId: () => entries[entries.length - 1]!.id,
      },
      model: DEEPSEEK_MODEL,
    };

    const cfg = mergeConfigForModel({ preserveRecentMessages: 1, preserveRecentTokens: 10 });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const compress = createCompressTool({
      pi,
      getConfig: () => cfg,
      economics,
      cacheLedger,
      onStateMutated: () => {},
    });

    // 1. Initial fold of m0002..m0004 -> creates b1
    const r1 = await compress.execute(
      "c1",
      { content: "m0002..m0004 [Phase 1]\nSummary of phase 1 work with well over fifty characters of detail." },
      undefined,
      undefined,
      ctx
    );
    expect(r1.isError).toBeUndefined();
    expect((r1.content[0] as { text: string }).text).toContain("Do NOT call compress again");
    const lenAfterFold = entries.length;

    // 2. Immediate repeat with exact m0002..m0004 in SAME human turn -> non-fatal stop notice, zero new entry!
    const r2 = await compress.execute(
      "c2",
      { content: "m0002..m0004 [Phase 1 retry]\nDifferent wording summary of phase 1 attempting to spin rewrite b1." },
      undefined,
      undefined,
      ctx
    );
    expect(r2.isError).toBeUndefined();
    expect((r2.content[0] as { text: string }).text).toBe(
      "[Already folded in b1 in this turn — do NOT call compress again; proceed directly with the user's task.]"
    );
    expect(entries.length).toBe(lenAfterFold);
    expect(economics.circuitBreaker.consecutiveFailures).toBe(0);

    // 3. Immediate repeat with partial cut m0002..m0003 OR explicit b1 in SAME turn -> also stopped!
    const r3 = await compress.execute(
      "c3",
      { content: "m0002..m0003 [Partial]\nDifferent wording trying partial cut into newly created b1 in same turn." },
      undefined,
      undefined,
      ctx
    );
    expect((r3.content[0] as { text: string }).text).toContain("Already folded in b1 in this turn");
    expect(entries.length).toBe(lenAfterFold);

    const r4 = await compress.execute(
      "c4",
      { content: "b1 [Explicit]\nDifferent wording trying explicit b1 rewrite right after folding in same turn." },
      undefined,
      undefined,
      ctx
    );
    expect((r4.content[0] as { text: string }).text).toContain("Already folded in b1 in this turn");
    expect(entries.length).toBe(lenAfterFold);

    // 4. New human user turn asking to rewrite b1 -> 1st rewrite SUCCEEDS, 2nd rewrite in same turn STOPPED!
    entries.push(
      mkMsg("e6", entries[entries.length - 1]!.id, {
        role: "user",
        content: "Please rewrite b1 to add note X.",
        timestamp: 1010,
      })
    );
    const r5 = await compress.execute(
      "c5",
      { content: "b1 [Phase 1 v2]\nUpdated b1 summary including note X requested explicitly by user." },
      undefined,
      undefined,
      ctx
    );
    expect(r5.isError).toBeUndefined();
    expect((r5.content[0] as { text: string }).text).toContain("Rewritten b1");
    const lenAfterRw1 = entries.length;

    const r6 = await compress.execute(
      "c6",
      { content: "b1 [Phase 1 v2 spin]\nSecond rewrite attempt of b1 in the exact same human turn." },
      undefined,
      undefined,
      ctx
    );
    expect((r6.content[0] as { text: string }).text).toBe(
      "[Already folded in b1 in this turn — do NOT call compress again; proceed directly with the user's task.]"
    );
    expect(entries.length).toBe(lenAfterRw1);

    // 5. Decompressing b1 in the SAME turn unlocks rewriting b1!
    entries.push(
      mkMsg("d_a", entries[entries.length - 1]!.id, {
        role: "assistant",
        content: [{ type: "toolCall", id: "dec_1", name: "decompress", arguments: { target: "b1" } }],
        timestamp: 1011,
      }),
      mkMsg("d_tr", "d_a", {
        role: "toolResult",
        toolCallId: "dec_1",
        toolName: "decompress",
        content: [{ type: "text", text: "=== Decompressed b1 ===" }],
        timestamp: 1012,
      })
    );
    const r7 = await compress.execute(
      "c7",
      { content: "b1 [Phase 1 v3 post-decompress]\nRefined summary after decompressing b1 to recover exact detail." },
      undefined,
      undefined,
      ctx
    );
    expect(r7.isError).toBeUndefined();
    expect((r7.content[0] as { text: string }).text).toContain("Rewritten b1");
  });

  test("F2: breakevenFloorR (default 0.08) unblocks DeepSeek r=0.02 normal T1 & standalone T2 while still blocking unprofitable folds", () => {
    expect(DEFAULT_CONFIG.breakevenFloorR).toBe(0.08);
    const rawPricing = extractPricingMultipliers(DEEPSEEK_MODEL);
    expect(rawPricing.r).toBeCloseTo(0.02, 6);

    const gatePricing = toGatePricing(rawPricing, DEFAULT_CONFIG);
    expect(gatePricing.r).toBeCloseTo(0.08, 6);

    // 1. Unprofitable small gain + big hot tail (E2E Test #2) STILL strictly blocked (> 8.0)!
    const nBad = computeBreakevenTurns({
      prefixTokensX: 5_000,
      sourceTokensS: 1_300,
      tailTokensT: 7_500,
      summaryTokensSigma: 330,
      pricing: gatePricing,
    });
    expect(nBad).toBeGreaterThan(60);

    // 2. Default DeepSeek threshold S=150k, T=15k, X=25k, sigma=2.5k passes <= 8.0!
    const nDefault = computeBreakevenTurns({
      prefixTokensX: 25_000,
      sourceTokensS: 150_000,
      tailTokensT: 15_000,
      summaryTokensSigma: 2_500,
      pricing: gatePricing,
    });
    expect(nDefault).toBeLessThan(8.0);

    // 3. Scaled live-test config S=20k, T=6k, X=10k, sigma=800 passes <= 8.0!
    const nScaled = computeBreakevenTurns({
      prefixTokensX: 10_000,
      sourceTokensS: 20_000,
      tailTokensT: 6_000,
      summaryTokensSigma: 800,
      pricing: gatePricing,
    });
    expect(nScaled).toBeLessThan(8.0);

    // 4. Standalone Tier 2 S=12k, T=15k, X=20k, sigma=500 passes <= 25.0!
    const nT2 = computeBreakevenTurns({
      prefixTokensX: 20_000,
      sourceTokensS: 12_000,
      tailTokensT: 15_000,
      summaryTokensSigma: 500,
      pricing: gatePricing,
    });
    expect(nT2).toBeLessThan(25.0);

    // 5. Verify discoverDistillationCandidates + evaluateNudge actually fires standalone T2 on DeepSeek r=0.02!
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const add = (id: string, m: AgentMessage) => {
      branch.push(mkMsg(id, prev, m));
      liveMsgs.push(structuredClone(m));
      prev = id;
    };
    add("u0", { role: "user", content: "root goal", timestamp: 1000 });
    const oldBlocks: FoldBlockRecord[] = [];
    for (let i = 1; i <= 5; i++) {
      add(`a${i}`, { role: "assistant", content: [{ type: "text", text: `raw ${i}` }], timestamp: 1000 + i * 2 });
      add(`u${i}`, { role: "user", content: `step ${i}`, timestamp: 1001 + i * 2 });
      oldBlocks.push({
        blockId: `b${i}`,
        tier: 1,
        startEntryId: `a${i}`,
        endEntryId: `u${i}`,
        startRef: `m${String(i * 2).padStart(4, "0")}`,
        endRef: `m${String(i * 2 + 1).padStart(4, "0")}`,
        directEntryIds: [`a${i}`, `u${i}`],
        directBlockIds: [],
        effectiveEntryIds: [`a${i}`, `u${i}`],
        summary: "S".repeat(9_600), // 2.4k tok each -> 12k total
        compressedTokens: 25_000,
        sourceTokens: 25_000,
        summaryTokens: 2_400,
        mediaRefs: [],
        occurredStart: 1000,
        occurredEnd: 1100,
        createdAt: 2000,
        compressCallId: "cc_old",
      });
    }
    branch.push(mkMolt("f_old", prev, { v: 1, op: "fold", blocks: oldBlocks, compressCallId: "cc_old" }));
    prev = "f_old";
    for (let t = 1; t <= 5; t++) {
      add(`post_a${t}`, { role: "assistant", content: [{ type: "text", text: `reply ${t}` }], timestamp: 3000 + t * 2 });
      add(`post_u${t}`, { role: "user", content: `prompt ${t}`, timestamp: 3001 + t * 2 });
    }
    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 150_000, // T1 won't fire -> test standalone T2!
      growthFloorTokens: 5_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 100,
    });
    const aligned = alignMessagesWithBranch(liveMsgs, branch);
    const state = replayBranchState(aligned.postResetBranch, aligned.activeNodes, cfg);
    const dCands = discoverDistillationCandidates({
      targetTier: 2,
      activeNodes: aligned.activeNodes,
      branchState: state,
      config: cfg,
      pricing: gatePricing,
      overheadTokens: 5_000,
      requireOld: true,
      relaxedTrigger: false,
    });
    expect(dCands.length).toBe(1);
    expect(dCands[0]!.breakevenTurns).toBeLessThan(25.0);

    const engine = new EconomicsEngine();
    engine.billingBaseline = {
      promptTokens: 25_000,
      activeBlocksSig: state.activeBlocksSig,
      leafId: prev,
      modelKey: "magpie/group/deepseek",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      renderedEstimate: 15_000,
      overhead: 10_000,
      unfoldedPrunedIds: new Set(),
    };
    const dec = engine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: cfg,
      model: DEEPSEEK_MODEL,
      modelKey: "magpie/group/deepseek",
    });
    expect(dec.shouldNudge).toBe(true);
    expect(dec.reason).toBe("normal_standalone_t2");
  });

  test("F3: normal-zone <6 tool rounds deferred, >=6 allowed; openai-completions inlines nudge into cloned toolResult without ZYt; ledger deducts transient nudge", () => {
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const add = (id: string, m: AgentMessage) => {
      branch.push(mkMsg(id, prev, m));
      liveMsgs.push(structuredClone(m));
      prev = id;
    };
    add("u1", { role: "user", content: "Inspect codebase", timestamp: 1000 });
    for (let i = 1; i <= 4; i++) {
      add(`a${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 1000 + i * 2,
      });
      add(`tr${i}`, {
        role: "toolResult",
        toolCallId: `r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "X".repeat(32_000) }], // 8k tok each -> 32k total
        timestamp: 1001 + i * 2,
      });
    }

    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 12_000,
      growthFloorTokens: 5_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 1_000,
    });
    const aligned4 = alignMessagesWithBranch(liveMsgs, branch);
    const state4 = replayBranchState(aligned4.postResetBranch, aligned4.activeNodes, cfg);

    expect(countToolRoundsSinceLastHumanUser(liveMsgs)).toEqual({
      endsWithToolResult: true,
      toolRounds: 4,
    });

    // 4 tool rounds (< 6) in normal zone -> DEFERRED!
    const engine = new EconomicsEngine();
    const dec4 = engine.evaluateNudge({
      alignment: aligned4,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state4,
      config: cfg,
      model: DEEPSEEK_MODEL,
      modelKey: "magpie/group/deepseek",
    });
    expect(dec4.shouldNudge).toBe(false);
    expect(dec4.reason).toBe("mid_tool_loop_deferred");

    // Add 2 more tool rounds (total 6 >= 6) -> FIRES in normal zone!
    for (let i = 5; i <= 6; i++) {
      add(`a${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 1000 + i * 2,
      });
      add(`tr${i}`, {
        role: "toolResult",
        toolCallId: `r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "Y".repeat(4_000) }],
        timestamp: 1001 + i * 2,
      });
    }
    const aligned6 = alignMessagesWithBranch(liveMsgs, branch);
    const state6 = replayBranchState(aligned6.postResetBranch, aligned6.activeNodes, cfg);
    const dec6 = engine.evaluateNudge({
      alignment: aligned6,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state6,
      config: cfg,
      model: DEEPSEEK_MODEL,
      modelKey: "magpie/group/deepseek",
    });
    expect(dec6.shouldNudge).toBe(true);
    expect(dec6.reason).toBe("normal_t1");

    // Test Part 2: inline injection on openai-completions + trailing toolResult
    const ZYt = Symbol("agent.message.contextHistoryIndex");
    const origToolResult: AgentMessage = {
      role: "toolResult",
      toolCallId: "r6",
      toolName: "read",
      content: [{ type: "text", text: "[m0013] file content" }],
    };
    (origToolResult as unknown as Record<symbol, unknown>)[ZYt] = 12;

    const openaiOut: AgentMessage[] = [
      { role: "user", content: "[m0001] root" },
      origToolResult,
    ];
    const injectedOpenAI = injectTransientNudge({
      messages: openaiOut,
      decision: dec6,
      config: cfg,
      api: "openai-completions",
    });
    expect(injectedOpenAI.inlined).toBe(true);
    expect(openaiOut.length).toBe(2); // NO extra role: "user" message pushed!
    expect(openaiOut[1]!.role).toBe("toolResult");
    expect(openaiOut[1]).not.toBe(origToolResult); // Shallow cloned!
    expect(Object.getOwnPropertySymbols(openaiOut[1]!)).toEqual([]); // ZYt stripped!
    expect((origToolResult.content as unknown[]).length).toBe(1); // Original NOT mutated!
    expect((openaiOut[1]!.content as Array<{ text?: string }>).length).toBe(2);
    expect((openaiOut[1]!.content as Array<{ text?: string }>)[1]!.text).toContain("<molt-nudge>");

    // Anthropic keeps standalone trailing role: "user" nudge!
    const anthropicOut: AgentMessage[] = [
      { role: "user", content: "[m0001] root" },
      origToolResult,
    ];
    const injectedAnthropic = injectTransientNudge({
      messages: anthropicOut,
      decision: dec6,
      config: cfg,
      api: "anthropic-messages",
    });
    expect(injectedAnthropic.inlined).toBe(false);
    expect(anthropicOut.length).toBe(3);
    expect(anthropicOut[2]!.role).toBe("user");
    expect(anthropicOut[2]!.synthetic).toBe(true);

    // Part 3: CacheLedger deducts prevTransientTailTokens so disappearing nudge is NOT billed as Upstream TTL
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["static system"]);
    ledger.recordOutboundContext(openaiOut, "magpie/group/deepseek", 1_000, {
      transientTailTokens: 450,
      overheadTokens: 5_000,
    });
    ledger.recordTurnUsage({
      usage: { input: 20_450, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 20_550 },
      modelKey: "magpie/group/deepseek",
      nowMs: 1_000,
    });

    // Next turn: inline nudge removed, +600 new content -> prompt=20,600, cacheRead=20,000, missed=600 -> ALL newContent!
    const nextTurnMsgs: AgentMessage[] = [
      { role: "user", content: "[m0001] root" },
      origToolResult,
      { role: "assistant", content: [{ type: "text", text: "continuing" }] },
    ];
    ledger.recordOutboundContext(nextTurnMsgs, "magpie/group/deepseek", 2_000, {
      transientTailTokens: 0,
      overheadTokens: 5_000,
    });
    const t2 = ledger.recordTurnUsage({
      usage: { input: 600, cacheRead: 20_000, cacheWrite: 0, output: 100, totalTokens: 20_700 },
      modelKey: "magpie/group/deepseek",
      nowMs: 2_000,
    })!;
    expect(t2.attribution.newContent).toBe(600);
    expect(t2.attribution.ttlOrExternal).toBe(0);
    expect(t2.lcpRatio).toBeGreaterThan(0.95);
  });

  test("F4, F5, F6: pure wire fingerprints immune to omp metadata, overhead in LCP, large file read excluded from anomalies, prefixWarmRate retires cooling", () => {
    // F4: Adding omp post-turn metadata fields MUST NOT change wire fingerprint!
    const baseAsst: AgentMessage = {
      role: "assistant",
      content: [
        { type: "thinking", thinking: "plan" },
        { type: "toolCall", id: "tc1", name: "read", arguments: { path: "a.ts" } },
      ],
    };
    const pollutedAsst: AgentMessage = {
      ...baseAsst,
      timestamp: 999999999,
      completedAt: 1796697427284,
      upstreamProvider: "magpie",
      disabledFeatures: ["x"],
      toolCallAbortMessages: [],
      contextSnapshot: { promptTokens: 5681, nonMessageTokens: 5094 },
      usage: { input: 500, output: 100, cacheRead: 5000, cacheWrite: 0, totalTokens: 5600 },
      content: [
        { type: "thinking", thinking: "plan", duration: 120 },
        { type: "toolCall", id: "tc1", name: "read", arguments: { path: "a.ts" }, partialArgs: "{}", streamIndex: 0 },
      ],
    };
    const fp1 = computeOutboundFingerprints([baseAsst]);
    const fp2 = computeOutboundFingerprints([pollutedAsst]);
    expect(fp1.fingerprints).toEqual(fp2.fingerprints);

    // F4: overheadTokens included in numerator & denominator of computeWeightedLcpRatio
    const lcpWithOverhead = computeWeightedLcpRatio(
      {
        messageFingerprints: ["a"],
        messageTokenWeights: [500],
        systemPromptHash: "s1",
        overheadTokens: 5_000,
        modelKey: "m",
        sentAtMs: 1,
      },
      {
        messageFingerprints: ["a", "b"],
        messageTokenWeights: [500, 500],
        systemPromptHash: "s1",
        overheadTokens: 5_000,
        modelKey: "m",
        sentAtMs: 2,
      }
    );
    // (5000 + 500) / (5000 + 1000) = 5500 / 6000 = 0.9167
    expect(lcpWithOverhead).toBeCloseTo(5500 / 6000, 4);

    // F5: Normal large file read with 180 tok DeepSeek block-alignment remainder is NOT an anomaly!
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["system prompt"]);
    ledger.recordOutboundContext([{ role: "user", content: "hi" }], "magpie/group/deepseek", 1000, { overheadTokens: 5_000 });
    ledger.recordTurnUsage({
      usage: { input: 6_000, cacheRead: 0, cacheWrite: 0, output: 50, totalTokens: 6_050 },
      modelKey: "magpie/group/deepseek",
      nowMs: 1000,
    });
    ledger.recordOutboundContext(
      [
        { role: "user", content: "hi" },
        { role: "toolResult", toolCallId: "r1", content: [{ type: "text", text: "Z".repeat(44_000) }] },
      ],
      "magpie/group/deepseek",
      2000,
      { overheadTokens: 5_000 }
    );
    const bigReadTurn = ledger.recordTurnUsage({
      // prompt grew by 11,400; cacheRead = 5,820 (180 tok block alignment remainder!)
      usage: { input: 11_580, cacheRead: 5_820, cacheWrite: 0, output: 100, totalTokens: 17_500 },
      modelKey: "magpie/group/deepseek",
      nowMs: 2000,
    })!;
    expect(bigReadTurn.attribution.newContent).toBe(11_400);
    expect(bigReadTurn.attribution.ttlOrExternal).toBe(180);
    expect(bigReadTurn.anomalyReason).toBeUndefined(); // NOT mislabeled as Upstream TTL!

    // F6: Post-fold cooling retires early via prefixWarmRate >= 85% even when reading a new file pulls total hitRate to 82%!
    ledger.registerFold({
      blockId: "b1",
      tier: 1,
      sourceTokensS: 10_000,
      summaryTokensSigma: 600,
      prefixTokensX: 5_000,
      pricing: extractPricingMultipliers(DEEPSEEK_MODEL),
    });
    // Turn 3: compress turn itself
    ledger.recordOutboundContext([{ role: "user", content: "hi" }], "magpie/group/deepseek", 3000, { overheadTokens: 5_000 });
    ledger.recordTurnUsage({
      usage: { input: 600, cacheRead: 17_400, cacheWrite: 0, output: 300, totalTokens: 18_300 },
      modelKey: "magpie/group/deepseek",
      nowMs: 3000,
    });
    // Turn 4 (post-fold Turn +1): repays 6,400 (prompt=12,000, cacheRead=5,600)
    ledger.recordOutboundContext([{ role: "user", content: "[Folded b1]" }], "magpie/group/deepseek", 4000, { overheadTokens: 5_000 });
    const postFold1 = ledger.recordTurnUsage({
      usage: { input: 6_400, cacheRead: 5_600, cacheWrite: 0, output: 100, totalTokens: 12_100 },
      modelKey: "magpie/group/deepseek",
      nowMs: 4000,
    })!;
    expect(postFold1.attribution.foldRepay).toBe(6_400);
    expect(ledger.getFolds()[0]!.coolingTurnsRemaining).toBe(3);

    // Turn 5 (post-fold Turn +2): reads new 2.6K file -> prompt=14,600, cacheRead=12,000
    // hitRate = 82.2% < 85%, BUT prefixWarmRate = 12,000 / min(14,600, 12,000) = 100% >= 85% -> retires cooling to 0!
    ledger.recordOutboundContext(
      [
        { role: "user", content: "[Folded b1]" },
        { role: "toolResult", toolCallId: "r2", content: [{ type: "text", text: "N".repeat(10_400) }] },
      ],
      "magpie/group/deepseek",
      5000,
      { overheadTokens: 5_000 }
    );
    ledger.recordTurnUsage({
      usage: { input: 2_600, cacheRead: 12_000, cacheWrite: 0, output: 100, totalTokens: 14_700 },
      modelKey: "magpie/group/deepseek",
      nowMs: 5000,
    });
    expect(ledger.getFolds()[0]!.coolingTurnsRemaining).toBe(0);
    expect(ledger.getFolds()[0]!.measuredRepayT).toBe(6_400); // Exact, uninflated!
  });

  test("F7: parseCompressContent handles single-line [topic] <summary>, outer code fences, [mXXXX]..[mYYYY], ### and - prefixes without false prose splits", () => {
    // 1. Exact Run B3 resp#19 single-line format
    const singleLine =
      "m0002..m0021 [Phase 1 settled: p1_econ.ts audit] Phase 1 (p1_econ.ts, 466 lines, 14,000 B) audited and settled cleanly.";
    const p1 = parseCompressContent(singleLine);
    expect(p1.error).toBeUndefined();
    expect(p1.sections.length).toBe(1);
    expect(p1.sections[0]!.startToken).toBe("m0002");
    expect(p1.sections[0]!.endToken).toBe("m0021");
    expect(p1.sections[0]!.topic).toBe("Phase 1 settled: p1_econ.ts audit");
    expect(p1.sections[0]!.summary).toBe(
      "Phase 1 (p1_econ.ts, 466 lines, 14,000 B) audited and settled cleanly."
    );

    // 2. Outer code fence with inner code block + first-line bullet + [m0002]..[m0012] + ### prefixes
    const fenced = [
      "```markdown",
      "- ### [m0002]..[m0012] [Alpha audit]",
      "TASK AS OF THIS BLOCK: Audited alpha.ts.",
      "```ts",
      "const x = 1;",
      "m0099..m0100 [inside code fence MUST NOT split]",
      "```",
      "- m0002..m0005 read alpha.ts lines 1-200.",
      "",
      "[b1]..[b2] [Distilled A+B] Source: b1+b2 combined outcomes across alpha and beta.",
      "",
      "### b3 [Refined topic] Refined single-line rewrite summary text for b3.",
      "```",
    ].join("\n");
    const p2 = parseCompressContent(fenced);
    expect(p2.error).toBeUndefined();
    expect(p2.sections.length).toBe(3);
    expect(p2.sections[0]!.startToken).toBe("m0002");
    expect(p2.sections[0]!.endToken).toBe("m0012");
    expect(p2.sections[0]!.topic).toBe("Alpha audit");
    // Prose bullet `- m0002..m0005 ...` inside summary MUST NOT split the section!
    expect(p2.sections[0]!.summary).toContain("- m0002..m0005 read alpha.ts lines 1-200.");
    expect(p2.sections[0]!.summary).toContain("const x = 1;");
    expect(p2.sections[1]!.kind).toBe("range_b");
    expect(p2.sections[1]!.startToken).toBe("b1");
    expect(p2.sections[1]!.endToken).toBe("b2");
    expect(p2.sections[1]!.topic).toBe("Distilled A+B");
    expect(p2.sections[1]!.summary).toContain("Source: b1+b2 combined outcomes");
    expect(p2.sections[2]!.kind).toBe("single_b");
    expect(p2.sections[2]!.startToken).toBe("b3");
    expect(p2.sections[2]!.topic).toBe("Refined topic");
    expect(p2.sections[2]!.summary).toContain("Refined single-line rewrite summary");
  });

  test("F8: media.ts extracts and carries omp native local:// image refs", () => {
    const text =
      "Attached image: local://image-2a1f83eb9b44c622.webp and https://assets.example.com/molt/arch-v2.png";
    const refs = extractPersistentRefsFromText(text);
    expect(refs).toEqual([
      "local://image-2a1f83eb9b44c622.webp",
      "https://assets.example.com/molt/arch-v2.png",
    ]);

    const fromMsgs = extractMediaRefsFromMessages([
      { role: "user", content: [{ type: "text", text }] },
    ]);
    expect(fromMsgs).toContain("local://image-2a1f83eb9b44c622.webp");

    const merged = mergeMediaRefs(
      ["local://image-2a1f83eb9b44c622.webp"],
      ["https://assets.example.com/molt/arch-v2.png"]
    );
    expect(merged).toContain("local://image-2a1f83eb9b44c622.webp");

    const embedded = embedMediaRefsInSummary("Distilled T2 summary.", merged);
    expect(embedded).toContain("local://image-2a1f83eb9b44c622.webp");
  });

  test("F9: /molt status Nudge Gate (zero % & zero side effects), silent-skip prompt rule, and single-channel emitCommandOutput with fallback", async () => {
    // 1. Quiet-skip guidance present without over-broad gag rule ("never mention <molt-nudge>")
    expect(STATIC_MOLT_DOCTRINE).toContain("without narrating it");
    expect(STATIC_MOLT_DOCTRINE).not.toContain("never mention <molt-nudge>");

    const dummyDecision: NudgeDecision = {
      shouldNudge: true,
      reason: "normal_t1",
      mode: "normal",
      primaryTier: 1,
      t1Candidates: [],
      t1TotalTokens: 20_000,
      t1Breakeven: 3.5,
      distillationCandidates: [],
      piggybackDistillation: [],
      effectivePromptTokens: 40_000,
      contextWindow: 128_000,
      usagePct: 0.31,
      growthSinceRef: 25_000,
      breakdown: {
        toolTokens: 30_000,
        codeTokens: 2_000,
        summaryTokens: 0,
        textTokens: 2_000,
        totalTokens: 34_000,
        toolPct: 88,
        codePct: 6,
        textPct: 6,
      },
      tokenCountSource: "usage",
    };
    const nudgeText = renderNudgeText(dummyDecision, DEFAULT_CONFIG);
    expect(nudgeText).toContain("without narrating compression");
    expect(nudgeText).not.toContain("never mention <molt-nudge>");
    expect(nudgeText).not.toContain("%");

    // 2. Human /molt status includes Nudge Gate diagnostic without mutating economics state
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "A".repeat(4_800) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "B".repeat(32_000), timestamp: 1002 }),
    ];
    const economics = new EconomicsEngine();
    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 800,
      growthFloorTokens: 300,
      preserveRecentMessages: 1,
      preserveRecentTokens: 5_000,
      maxBreakevenTurnsNormal: 8.0,
    });
    const ctx: ExtensionContext = {
      sessionManager: {
        getBranch: () => branch,
        getLeafId: () => "e3",
      },
      model: DEEPSEEK_MODEL,
    };
    const statusWithGate = formatMoltStatusReport({
      ctx,
      config: cfg,
      economics,
      scope: "all",
      includeNudgeGate: true,
    });
    expect(statusWithGate).toContain("Nudge Gate: blocked (breakeven_blocked");
    expect(statusWithGate).toContain("n*_gate=");
    expect(statusWithGate).toContain("r_gate=0.08");
    expect(economics.estimateHoldRounds).toBe(0);
    expect(economics.lastKnownPromptTokens).toBe(0); // Read-only dryRun!

    // 3. Single-channel emitCommandOutput: prefers pi.sendMessage("molt-notice"), falls back to ctx.ui.notify ONLY on throw
    const commands = new Map<string, CommandDefinition>();
    const sent: Array<Record<string, unknown>> = [];
    const notified: Array<{ msg: string; level?: string }> = [];
    let shouldThrow = false;

    const pi: ExtensionAPI = {
      typebox: {
        Type: {
          Object: (p) => p,
          String: (o) => o,
          Number: (o) => o,
          Boolean: (o) => o,
          Optional: (s) => s,
        },
      },
      on() {},
      registerTool() {},
      registerCommand(name, def) {
        commands.set(name, def);
      },
      appendEntry() {},
      sendMessage(msg) {
        if (shouldThrow) throw new Error("sendMessage unavailable");
        sent.push(msg);
      },
    };
    const uiCtx: ExtensionContext = {
      ...ctx,
      ui: {
        notify: (msg, level) => notified.push({ msg, level }),
      },
    };
    registerMoltCommand({
      pi,
      getConfig: () => cfg,
      economics,
      cacheLedger: new CacheLedger(),
    });
    const cmd = commands.get("molt")!;

    await cmd.handler("status", uiCtx);
    expect(sent.length).toBe(1);
    expect(sent[0]!.customType).toBe("molt-notice");
    expect(sent[0]!.excludeFromContext).toBe(true);
    expect(sent[0]!.display).toBe(true);
    expect(String(sent[0]!.content)).toContain("Nudge Gate:");
    expect(notified.length).toBe(0); // ZERO duplicate notify!

    // When sendMessage throws -> fallback to ctx.ui.notify!
    shouldThrow = true;
    await cmd.handler("status", uiCtx);
    expect(notified.length).toBe(1);
    expect(notified[0]!.msg).toContain("Nudge Gate:");

    // Quick sanity check on cloneWithoutSymbols
    const sym = Symbol("ZYt");
    const obj: AgentMessage = { role: "user", content: "hi" };
    (obj as unknown as Record<symbol, unknown>)[sym] = 42;
    const cloned = cloneWithoutSymbols(obj);
    expect(Object.getOwnPropertySymbols(cloned)).toEqual([]);
    expect((obj as unknown as Record<symbol, unknown>)[sym]).toBe(42);

    // Post-carrier-elision watermark refinement: if retained active-tail carrier estimator underestimates
    // true tokenizer count on Turn +1, Turn +2 (post-elision) re-anchors lastNudgeRefTokens downward cleanly!
    const reanchorEngine = new EconomicsEngine();
    const emptyState = replayBranchState([], [], DEFAULT_CONFIG);
    const sigState = { ...emptyState, activeBlocksSig: "b1@f1" };
    reanchorEngine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      foldedTiers: [1],
      t1FoldedTokens: 10_000,
      netSavedTokens: 8_000,
    });
    reanchorEngine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 10_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 8_000, // estimator underestimated real 12k carrier
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 1000,
    });
    reanchorEngine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 27_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 27_100 },
      },
      currentBranchState: sigState,
      currentLeafId: "l1",
      currentModelKey: "magpie/group/deepseek",
    });
    expect(reanchorEngine.lastNudgeRefTokens).toBe(19_000);
    expect(reanchorEngine.postFoldReanchorState).toEqual({
      modelKey: "magpie/group/deepseek",
      stableRenderedEstimate: 10_000,
      maxPossibleStablePrompt: 27_000,
    });

    // Turn +2: carrier elided (retainedCarrierTokens = 0), +200 new rendered growth, real prompt = 15,200 -> ref refines to 15,000!
    reanchorEngine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 10_200,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 0,
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 2000,
    });
    reanchorEngine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 15_200, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 15_300 },
      },
      currentBranchState: sigState,
      currentLeafId: "l2",
      currentModelKey: "magpie/group/deepseek",
    });
    expect(reanchorEngine.postFoldReanchorState).toBeNull();
    expect(reanchorEngine.lastNudgeRefTokens).toBe(15_000);
  });

  test("Audit A1: parseCompressContent prevents false markdown/bullet/prose splits, preserves nested brackets and embedded code fences", () => {
    // 1. T2 summary containing blank-line-preceded bullet lists and prose referencing b1 / mXXXX..mYYYY
    const t2Markdown = [
      "b1..b2 [Auth & API Audit]",
      "TASK AS OF THIS BLOCK: Distilled auth and API findings.",
      "",
      "- b1: Auth OAuth2 PKCE flow implemented in auth.ts.",
      "",
      "- b1 [T1]: Token refresh rotation verified with tests.",
      "",
      "b1: Direct colon label inside prose must not split.",
      "",
      "b1 [alpha] already recorded in earlier section.",
      "",
      "b1 [T1]: Bracketed tag with colon summary must not split.",
      "",
      "- m0002..m0010: read alpha.ts lines 1-400.",
      "",
      "- m0002..m0010 [settled]: beta.ts checked and verified.",
      "",
      "```markdown",
      "---",
      "m0002..m0005 [example inside code fence]",
      "b1 [inside code fence]",
      "```",
    ].join("\n");
    const parsedT2 = parseCompressContent(t2Markdown);
    expect(parsedT2.error).toBeUndefined();
    expect(parsedT2.sections.length).toBe(1);
    expect(parsedT2.sections[0]!.kind).toBe("range_b");
    expect(parsedT2.sections[0]!.startToken).toBe("b1");
    expect(parsedT2.sections[0]!.endToken).toBe("b2");
    expect(parsedT2.sections[0]!.summary).toContain("- b1: Auth OAuth2 PKCE flow");
    expect(parsedT2.sections[0]!.summary).toContain("- b1 [T1]: Token refresh rotation");
    expect(parsedT2.sections[0]!.summary).toContain("b1 [alpha] already recorded");
    expect(parsedT2.sections[0]!.summary).toContain("- m0002..m0010: read alpha.ts");
    expect(parsedT2.sections[0]!.summary).toContain("- m0002..m0010 [settled]: beta.ts");
    expect(parsedT2.sections[0]!.summary).toContain("m0002..m0005 [example inside code fence]");
    expect(parsedT2.sections[0]!.summary).toContain("b1 [inside code fence]");

    // 2. Nested brackets in topic (both multi-line and single-line inline body)
    const nestedMulti = [
      "m0002..m0020 [Phase 1 [T1] audit]",
      "Audited p1_econ.ts and verified pricing formulas.",
    ].join("\n");
    const pNestedMulti = parseCompressContent(nestedMulti);
    expect(pNestedMulti.error).toBeUndefined();
    expect(pNestedMulti.sections.length).toBe(1);
    expect(pNestedMulti.sections[0]!.topic).toBe("Phase 1 [T1] audit");
    expect(pNestedMulti.sections[0]!.summary).toBe(
      "Audited p1_econ.ts and verified pricing formulas."
    );

    const nestedInline =
      "m0002..m0020 [Phase 1 [T1] audit] Audited p1_econ.ts inline without truncating brackets.";
    const pNestedInline = parseCompressContent(nestedInline);
    expect(pNestedInline.error).toBeUndefined();
    expect(pNestedInline.sections.length).toBe(1);
    expect(pNestedInline.sections[0]!.topic).toBe("Phase 1 [T1] audit");
    expect(pNestedInline.sections[0]!.summary).toBe(
      "Audited p1_econ.ts inline without truncating brackets."
    );

    // 3. Valid subsequent single_b headers still split properly
    const validMulti = [
      "m0002..m0010 [First]",
      "First section summary body text here.",
      "",
      "b1 [Phase 1 [T1] refined]",
      "Refined b1 summary body text here.",
      "",
      "rewrite b2 [Second refined] Inline rewrite summary for b2.",
      "",
      "b3",
      "Bare b3 rewrite summary text here.",
    ].join("\n");
    const pValid = parseCompressContent(validMulti);
    expect(pValid.error).toBeUndefined();
    expect(pValid.sections.length).toBe(4);
    expect(pValid.sections[1]!.topic).toBe("Phase 1 [T1] refined");
    expect(pValid.sections[2]!.topic).toBe("Second refined");
    expect(pValid.sections[2]!.summary).toBe("Inline rewrite summary for b2.");
    expect(pValid.sections[3]!.startToken).toBe("b3");
  });

  test("Audit A2: bidirectional post-elision CJK re-anchor, race resets, and zero double-count of retainedCarrierTokens", () => {
    const emptyState = replayBranchState([], [], DEFAULT_CONFIG);
    const sigState = { ...emptyState, activeBlocksSig: "b1@f1" };

    // 1. CJK overestimate (trueBase=15000, realCarrier=2500, estimatedRetained=5000):
    // Turn +1 sets ref=12500 (too low); Turn +2 (prompt=15200, +200 rendered growth) refines UPWARD to 15000!
    const engine = new EconomicsEngine();
    engine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      foldedTiers: [1],
      t1FoldedTokens: 12_000,
      netSavedTokens: 10_000,
    });
    engine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 10_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 5_000,
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 1_000,
    });
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 17_500, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 17_600 },
      },
      currentBranchState: sigState,
      currentLeafId: "l1",
      currentModelKey: "magpie/group/deepseek",
    });
    expect(engine.lastNudgeRefTokens).toBe(12_500);

    // Turn +2 with transient nudge (400) AND new +200 rendered content -> prompt = 15_600
    engine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 10_200,
      hadTransientNudge: true,
      transientNudgeTokens: 400,
      retainedCarrierTokens: 0,
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 2_000,
    });
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 15_600, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 15_700 },
      },
      currentBranchState: sigState,
      currentLeafId: "l2",
      currentModelKey: "magpie/group/deepseek",
    });
    expect(engine.postFoldReanchorState).toBeNull();
    expect(engine.lastNudgeRefTokens).toBe(15_000); // Refined UPWARD accurately, deducting nudge & Turn +2 growth!

    // 2. Race clears: onFoldCommitted, settleAbortReanchorIfNeeded, and modelKey mismatch all clear postFoldReanchorState
    engine.postFoldReanchorState = {
      modelKey: "m/a",
      stableRenderedEstimate: 10_000,
      maxPossibleStablePrompt: 17_500,
    };
    engine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      foldedTiers: [1],
      t1FoldedTokens: 5_000,
      netSavedTokens: 4_000,
    });
    expect(engine.postFoldReanchorState).toBeNull();

    engine.awaitingPostFoldUsage = false;
    engine.postFoldReanchorState = {
      modelKey: "m/a",
      stableRenderedEstimate: 10_000,
      maxPossibleStablePrompt: 17_500,
    };
    engine.abortReanchor = { anchor: 12_000 };
    engine.settleAbortReanchorIfNeeded(13_000);
    expect(engine.postFoldReanchorState).toBeNull();

    engine.postFoldReanchorState = {
      modelKey: "m/a",
      stableRenderedEstimate: 10_000,
      maxPossibleStablePrompt: 17_500,
    };
    engine.lastNudgeRefTokens = 14_000;
    engine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 10_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 0,
      modelKey: "m/b", // switched model!
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 3_000,
    });
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 20_000, cacheRead: 0, cacheWrite: 0, output: 50, totalTokens: 20_050 },
      },
      currentBranchState: sigState,
      currentLeafId: "l3",
      currentModelKey: "m/b",
    });
    expect(engine.postFoldReanchorState).toBeNull();
    expect(engine.lastNudgeRefTokens).toBe(14_000); // Untouched on model mismatch!

    // 2b. Upper-bound clamp: refined anchor can NEVER exceed Turn +1's maxPossibleStablePrompt
    // (realCarrier >= 0), so unestimated growth on Turn +2 (e.g. dynamic prompt growth) is never swallowed!
    const clampEngine = new EconomicsEngine();
    clampEngine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      foldedTiers: [1],
      t1FoldedTokens: 4_000,
      netSavedTokens: 3_500,
    });
    clampEngine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 3_500,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 100,
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 4_000,
    });
    clampEngine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 6_700, cacheRead: 0, cacheWrite: 0, output: 20, totalTokens: 6_720 },
      },
      currentBranchState: sigState,
      currentLeafId: "l4",
      currentModelKey: "magpie/group/deepseek",
    });
    clampEngine.recordSentContext({
      activeBlocksSig: "b1@f1",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 3_520,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 0,
      modelKey: "magpie/group/deepseek",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 5_000,
    });
    clampEngine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 7_600, cacheRead: 0, cacheWrite: 0, output: 20, totalTokens: 7_620 },
      },
      currentBranchState: sigState,
      currentLeafId: "l5",
      currentModelKey: "magpie/group/deepseek",
    });
    expect(clampEngine.lastNudgeRefTokens).toBe(6_700); // Clamped to Turn +1 promptTokens, NOT 7_580!

    // 3. No double-count of retainedTailCarrierTokens in estimatePromptWatermark
    const wmEngine = new EconomicsEngine();
    const stableMsg: AgentMessage = { role: "user", content: "X".repeat(4_000) }; // ~1000 est
    const carrierMsg: AgentMessage = { role: "assistant", content: [{ type: "text", text: "Y".repeat(16_000) }] }; // ~4000 est
    const stableEst = estimateMessagesTokens([stableMsg]);
    const carrierEst = estimateMessagesTokens([carrierMsg]);
    wmEngine.billingBaseline = {
      promptTokens: 15_000, // 10k stable + 1k overhead + 4k carrier
      activeBlocksSig: "b1@f1",
      leafId: "l1",
      modelKey: "magpie/group/deepseek",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: carrierEst,
      renderedEstimate: stableEst, // stored WITHOUT carrier!
      overhead: 15_000 - stableEst - carrierEst,
      unfoldedPrunedIds: new Set(),
    };
    const wm = wmEngine.estimatePromptWatermark({
      renderedMessages: [stableMsg, carrierMsg],
      retainedCarrierTokens: carrierEst,
      unfoldedPrunedIds: new Set(),
      branchState: sigState,
      modelKey: "magpie/group/deepseek",
    });
    expect(wm.renderedEstimate).toBe(stableEst);
    expect(wm.effectivePromptTokens).toBe(15_000 - carrierEst); // Carrier NOT added back into deltaRendered!
  });

  test("Audit A3: aborted/in-flight decompress never unlocks same-turn guard; completed child-block decompress unlocks T2 parent", () => {
    const t2Block: LiveFoldBlock = {
      blockId: "b3",
      tier: 2,
      startEntryId: "e2",
      endEntryId: "e5",
      startRef: "m0002",
      endRef: "m0005",
      directEntryIds: [],
      directBlockIds: ["b1", "b2"],
      effectiveEntryIds: ["e2", "e3", "e4", "e5"],
      summary: "T2 summary",
      compressedTokens: 10_000,
      sourceTokens: 2_000,
      summaryTokens: 400,
      mediaRefs: [],
      mediaImages: [],
      occurredStart: 1000,
      occurredEnd: 1005,
      createdAt: 1006,
      foldEntryId: "f2",
      foldBranchIndex: 1,
      currentRevisionEntryId: "f2",
      active: true,
      compressCallId: "tc_fold_t2",
      revisions: [],
      survivedTurns: 0,
      age: "young",
    };

    const foldEntry: SessionEntry = {
      type: "custom",
      id: "f2",
      parentId: "e6",
      timestamp: 1006,
      customType: MOLT_CUSTOM_TYPE,
      data: {
        v: 1,
        op: "fold",
        blocks: [
          {
            blockId: "b3",
            tier: 2,
            startEntryId: "e2",
            endEntryId: "e5",
            startRef: "m0002",
            endRef: "m0005",
            directEntryIds: [],
            directBlockIds: ["b1", "b2"],
            effectiveEntryIds: ["e2", "e3", "e4", "e5"],
            summary: "T2 summary",
            compressedTokens: 10_000,
            sourceTokens: 2_000,
            summaryTokens: 400,
            mediaRefs: [],
            occurredStart: 1000,
            occurredEnd: 1005,
            createdAt: 1006,
          },
        ],
      },
    };

    // Case 1: Aborted / in-flight decompress (toolCall present, NO toolResult!) -> MUST stay locked!
    const abortedBranch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "Do task", timestamp: 1000 }),
      foldEntry,
      mkMsg("e7", "f2", {
        role: "assistant",
        stopReason: "aborted",
        content: [{ type: "toolCall", id: "dec_aborted", name: "decompress", arguments: { target: "b3" } }],
        timestamp: 1007,
      }),
    ];
    const stAborted = getBlockCurrentTurnMutationState(t2Block, abortedBranch, 0);
    expect(stAborted.createdSinceDecompress).toBe(true);

    // Case 2: Completed non-error decompress targeting child block `b1` -> MUST unlock T2 parent `b3`!
    const childDecompBranch: SessionEntry[] = [
      ...abortedBranch,
      mkMsg("e8", "e7", {
        role: "assistant",
        content: [{ type: "toolCall", id: "dec_child", name: "decompress", arguments: { target: "b1" } }],
        timestamp: 1008,
      }),
      mkMsg("e9", "e8", {
        role: "toolResult",
        toolCallId: "dec_child",
        toolName: "decompress",
        isError: false,
        content: [{ type: "text", text: "raw b1 messages" }],
        timestamp: 1009,
      }),
    ];
    const stUnlocked = getBlockCurrentTurnMutationState(t2Block, childDecompBranch, 0);
    expect(stUnlocked.createdSinceDecompress).toBe(false);
    expect(stUnlocked.rewritesSinceDecompress).toBe(0);
  });

  test("Audit A4: mixed batch with already-folded block + new range rejects explicitly instead of silently dropping new range", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "Root task", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "r1", name: "read", arguments: { path: "a.ts" } }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "toolResult",
        toolCallId: "r1",
        toolName: "read",
        content: [{ type: "text", text: "A".repeat(4_000) }],
        timestamp: 1002,
      }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "r2", name: "read", arguments: { path: "b.ts" } }],
        timestamp: 1003,
      }),
      mkMsg("e5", "e4", {
        role: "toolResult",
        toolCallId: "r2",
        toolName: "read",
        content: [{ type: "text", text: "B".repeat(4_000) }],
        timestamp: 1004,
      }),
      mkMsg("e6", "e5", {
        role: "assistant",
        content: [{ type: "text", text: "Tail message keeping recent window occupied cleanly." }],
        timestamp: 1005,
      }),
    ];

    let nextId = 100;
    const pi: ExtensionAPI = {
      typebox: {
        Type: {
          Object: (p) => p,
          String: (o) => o,
          Number: (o) => o,
          Boolean: (o) => o,
          Optional: (s) => s,
        },
      },
      on() {},
      registerTool() {},
      registerCommand() {},
      appendEntry(customType, data) {
        const id = `c${nextId++}`;
        branch.push({
          type: "custom",
          id,
          parentId: branch[branch.length - 1]?.id ?? null,
          timestamp: Date.now(),
          customType,
          data,
        });
      },
      sendMessage() {},
    };

    const cfg = mergeConfigForModel({
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
    });
    const compressTool = createCompressTool({
      pi,
      getConfig: () => cfg,
      economics: new EconomicsEngine(),
      cacheLedger: new CacheLedger(),
      onStateMutated() {},
    });
    const ctx: ExtensionContext = {
      sessionManager: {
        getBranch: () => branch,
        getLeafId: () => branch[branch.length - 1]?.id ?? null,
      },
      model: DEEPSEEK_MODEL,
    };

    // Fold m0002..m0003 into b1 in current turn
    const res1 = await compressTool.execute(
      "tc_fold_1",
      {
        content:
          "m0002..m0003 [Alpha]\nTASK AS OF THIS BLOCK: Audited alpha.ts completely with all details preserved.",
      },
      undefined,
      undefined,
      ctx
    );
    expect(res1.isError).toBeUndefined();
    expect(res1.content[0]!.text).toContain("[Folded b1");

    // Mixed batch: b1 (already folded in this turn) + m0004..m0005 (brand new valid range) -> MUST reject explicitly!
    const resMixed = await compressTool.execute(
      "tc_fold_mixed",
      {
        content: [
          "b1 [Alpha again]",
          "TASK AS OF THIS BLOCK: Repeating alpha summary unnecessarily in same turn.",
          "",
          "m0004..m0005 [Beta]",
          "TASK AS OF THIS BLOCK: Audited beta.ts completely with all details preserved.",
        ].join("\n"),
      },
      undefined,
      undefined,
      ctx
    );
    expect(resMixed.isError).toBe(true);
    expect(resMixed.content[0]!.text).toContain("b1");
    expect(resMixed.content[0]!.text).toContain("resubmit only the remaining new range");

    // Pure already-folded batch (b1 only) -> non-fatal alreadyFoldedNotice!
    const resOnlyOld = await compressTool.execute(
      "tc_fold_dup",
      {
        content:
          "b1 [Alpha again]\nTASK AS OF THIS BLOCK: Repeating alpha summary unnecessarily in same turn.",
      },
      undefined,
      undefined,
      ctx
    );
    expect(resOnlyOld.isError).toBeUndefined();
    expect(resOnlyOld.content[0]!.text).toContain("[Already folded in b1 in this turn");
  });

  test("Audit A5: CacheLedger does not retire cooling when prevStablePrompt === 0 (division-by-1 guard)", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["sys"]);
    const mkMsgs = (tag: string): AgentMessage[] => [
      { role: "user", content: `msg ${tag}` },
    ];

    // Turn 1: prompt=500, transientTailTokens=600 (> promptTokens -> prevStablePrompt clamps to 0)
    ledger.recordOutboundContext(mkMsgs("t1"), "magpie/group/deepseek", 1_000, {
      transientTailTokens: 600,
      overheadTokens: 100,
    });
    ledger.recordTurnUsage({
      usage: { input: 500, cacheRead: 0, cacheWrite: 0, output: 50, totalTokens: 550 },
      modelKey: "magpie/group/deepseek",
      nowMs: 1_000,
    });

    ledger.registerFold({
      blockId: "b1",
      tier: 1,
      sourceTokensS: 8_000,
      summaryTokensSigma: 300,
      prefixTokensX: 500,
      pricing: { r: 0.02, w: 1.0, q: 1.5, hasExplicitCost: true },
    });

    // Turn 2: 0.01% cache hit (cacheRead=1 / 10_000) MUST NOT trigger early cooling retirement!
    ledger.recordOutboundContext(mkMsgs("t2"), "magpie/group/deepseek", 2_000, {
      transientTailTokens: 0,
      overheadTokens: 100,
    });
    ledger.recordTurnUsage({
      usage: { input: 9_999, cacheRead: 1, cacheWrite: 0, output: 50, totalTokens: 10_050 },
      modelKey: "magpie/group/deepseek",
      nowMs: 2_000,
    });
    // Started with default coolingTurnsRemaining=5, decremented by 1 to 4 (NOT early-retired to 0!)
    expect(ledger.getFolds()[0]!.coolingTurnsRemaining).toBe(4);
  });

  test("Audit A6: /molt status Nudge Gate labels breakeven-exempt modes as (exempt) instead of <= max", () => {
    // Construct an emergency-zone branch (>= 95% of 10k window) whose T1 n*_gate >> max 8.0
    const tinyWindowModel: ModelInfo = {
      ...DEEPSEEK_MODEL,
      contextWindow: 10_000,
    };
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "text", text: "A".repeat(4_800) }], // ~1200 tok foldable
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "user",
        content: "B".repeat(34_000), // ~8500 tok hot tail -> 97% usagePct -> emergency_t1, huge n*_gate > 8.0!
        timestamp: 1002,
      }),
    ];
    const economics = new EconomicsEngine();
    economics.billingBaseline = {
      promptTokens: 9_700,
      activeBlocksSig: "",
      leafId: "e3",
      modelKey: "magpie/group/deepseek",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      retainedCarrierTokens: 0,
      renderedEstimate: 9_700,
      overhead: 0,
      unfoldedPrunedIds: new Set(),
    };
    const cfg = mergeConfigForModel({
      preserveRecentMessages: 1,
      preserveRecentTokens: 5_000,
      maxBreakevenTurnsNormal: 8.0,
      maxBreakevenTurnsPressure: 12.0,
    });
    const ctx: ExtensionContext = {
      sessionManager: {
        getBranch: () => branch,
        getLeafId: () => "e3",
      },
      model: tinyWindowModel,
    };

    const report = formatMoltStatusReport({
      ctx,
      config: cfg,
      economics,
      scope: "all",
      includeNudgeGate: true,
    });
    expect(report).toContain("mode=emergency");
    expect(report).toContain("(exempt)");
    expect(report).not.toContain("<= max");
  });
});
