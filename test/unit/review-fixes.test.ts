import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import {
  alignMessagesWithBranch,
  computeMessageFingerprint,
  extractBranchNodes,
} from "../../src/branch-align.ts";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { mergeConfigForModel } from "../../src/config.ts";
import {
  EconomicsEngine,
  discoverDistillationCandidates,
} from "../../src/economics.ts";
import { buildFoldedView } from "../../src/fold-view.ts";
import { MOLT_CUSTOM_TYPE, replayBranchState } from "../../src/state.ts";
import {
  createCompressTool,
  parseCompressContent,
} from "../../src/tools/compress.ts";
import {
  SecureExportManager,
  createDecompressTool,
  findForwardUnprunedReadHint,
  parseReadPathSpec,
} from "../../src/tools/decompress.ts";
import { formatMoltStatusReport } from "../../src/tools/status.ts";
import type {
  AgentMessage,
  ExtensionAPI,
  ExtensionContext,
  FoldBlockRecord,
  MoltEntryData,
  SessionEntry,
} from "../../src/types.ts";

function mkMsg(id: string, parentId: string | null, message: AgentMessage): SessionEntry {
  return { id, parentId, type: "message", timestamp: message.timestamp ?? 1000, message };
}

function makeRuntime(initial: SessionEntry[]) {
  const entries = [...initial];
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
      const parentId = entries.length > 0 ? entries[entries.length - 1]!.id : null;
      entries.push({ id, parentId, type: "custom", customType, timestamp: Date.now(), data });
    },
  };
  const ctx: ExtensionContext = {
    sessionManager: {
      getBranch: () => entries,
      getLeafId: () => (entries.length > 0 ? entries[entries.length - 1]!.id : null),
    },
    model: {
      provider: "mock-openai",
      id: "mock-gpt-vision",
      api: "openai-completions",
      contextWindow: 200_000,
      cost: { input: 2.5, output: 10, cacheRead: 0.25, cacheWrite: 2.5 },
    },
  };
  return { pi, ctx, entries };
}

describe("final-reviewer regression suite (items #1-#8)", () => {
  test("#1 Critical: post-fold cooldown release resets lastShownByTier so 2nd normal T1 nudge fires cleanly after 170k->30k->165k", () => {
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const add = (id: string, msg: AgentMessage) => {
      branch.push(mkMsg(id, prev, msg));
      liveMsgs.push(structuredClone(msg));
      prev = id;
    };

    // Build initial ~140k tokens of foldable content + small tail
    add("u1", { role: "user", content: "Root goal", timestamp: 1000 });
    for (let i = 1; i <= 7; i++) {
      add(`a${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 1000 + i * 2,
      });
      add(`t${i}`, {
        role: "toolResult",
        toolCallId: `r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "X".repeat(80_000) }], // 20k tok each -> 140k tok!
        timestamp: 1001 + i * 2,
      });
    }
    add("tail1", { role: "assistant", content: [{ type: "text", text: "Tail summary reply. " + "T".repeat(4_500) }], timestamp: 2000 });

    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 130_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 1_000,
    });
    const model = {
      provider: "mock-openai",
      id: "mock-gpt-vision",
      api: "openai-completions",
      contextWindow: 200_000,
      cost: { input: 2.5, output: 10, cacheRead: 0.25, cacheWrite: 2.5 },
    };

    const engine = new EconomicsEngine();
    // Simulate Turn 15 at 170k (85% below or normal zone: use 165k = 82.5% normal T1)
    const aligned1 = alignMessagesWithBranch(liveMsgs, branch);
    const state1 = replayBranchState(aligned1.postResetBranch, aligned1.activeNodes, cfg);
    engine.billingBaseline = {
      promptTokens: 168_000,
      activeBlocksSig: "",
      leafId: prev,
      modelKey: "mock-openai/mock-gpt-vision",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      renderedEstimate: 140_000,
      overhead: 28_000,
      unfoldedPrunedIds: new Set(),
    };

    // 1st Nudge at ~168k fires!
    const d1 = engine.evaluateNudge({
      alignment: aligned1,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state1,
      config: cfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(d1.shouldNudge).toBe(true);
    expect(d1.primaryTier).toBe(1);

    // Commit nudge -> records lastShownByTier[1] >= 168_000!
    engine.commitNudge(d1, cfg, 400);
    expect(engine.lastShownByTier[1]).toBeGreaterThanOrEqual(168_000);

    // Also set a stale Tier 2 shown at 168k to verify non-folded tier gets clamped to 30k!
    engine.lastShownByTier[2] = 168_000;
    engine.lastPressureNudgeTokens = 168_000;

    // Turn 15 sends sig "" with nudge
    engine.recordSentContext({
      activeBlocksSig: "",
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 140_000,
      hadTransientNudge: true,
      transientNudgeTokens: 400,
      modelKey: "mock-openai/mock-gpt-vision",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 2000,
    });

    // Fold happens! Creates b1 covering a1..t7
    const b1: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "a1",
      endEntryId: "t7",
      startRef: "m0002",
      endRef: "m0015",
      directEntryIds: ["a1", "t1", "a2", "t2", "a3", "t3", "a4", "t4", "a5", "t5", "a6", "t6", "a7", "t7"],
      directBlockIds: [],
      effectiveEntryIds: ["a1", "t1", "a2", "t2", "a3", "t3", "a4", "t4", "a5", "t5", "a6", "t6", "a7", "t7"],
      summary: "Folded first 7 files.",
      compressedTokens: 140_000,
      sourceTokens: 140_000,
      summaryTokens: 300,
      mediaRefs: [],
      occurredStart: 1002,
      occurredEnd: 1015,
      createdAt: 2100,
      compressCallId: "cc_1",
    };
    branch.push({ id: "f1", parentId: prev, type: "custom", customType: MOLT_CUSTOM_TYPE, timestamp: 2100, data: { v: 1, op: "fold", blocks: [b1], compressCallId: "cc_1" } });
    prev = "f1";
    engine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      foldedTiers: [1],
      t1FoldedTokens: 140_000,
      netSavedTokens: 139_700,
    });

    const statePostFold = replayBranchState(
      branch,
      extractBranchNodes(branch).activeNodes,
      cfg
    );

    // Turn 15 turn_end (pre-fold usage 168.4k) -> overhead subtracts transientNudgeTokens (400)!
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "toolUse",
        usage: { input: 168_400, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 168_500 },
      },
      currentBranchState: statePostFold,
      currentLeafId: prev,
      currentModelKey: "mock-openai/mock-gpt-vision",
    });
    expect(engine.awaitingPostFoldUsage).toBe(true);
    expect(engine.billingBaseline?.overhead).toBe(28_000); // 168_400 - 140_000 - 400!

    // Turn 16 sends post-fold sig "b1@f1", turn_end reports real post-fold usage 30k!
    engine.recordSentContext({
      activeBlocksSig: statePostFold.activeBlocksSig,
      unfoldedPrunedIds: new Set(),
      renderedEstimate: 2_000,
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      modelKey: "mock-openai/mock-gpt-vision",
      messageFingerprints: [],
      systemPromptHash: "h1",
      sentAtMs: 3000,
    });
    engine.onTurnEnd({
      message: {
        role: "assistant",
        stopReason: "stop",
        usage: { input: 30_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 30_100 },
      },
      currentBranchState: statePostFold,
      currentLeafId: prev,
      currentModelKey: "mock-openai/mock-gpt-vision",
    });

    // Verify cooldowns reset/clamped!
    expect(engine.awaitingPostFoldUsage).toBe(false);
    expect(engine.lastNudgeRefTokens).toBe(30_000);
    expect(engine.lastShownByTier[1]).toBe(-Infinity);
    expect(engine.lastShownTurnByTier[1]).toBe(-1);
    expect(engine.lastShownByTier[2]).toBe(30_000); // clamped from 168k down to 30k!
    expect(engine.lastPressureNudgeTokens).toBe(30_000);

    // Grow again by another 140k raw tokens -> total watermark ~165k (below 168k where 1st nudge fired!)
    for (let i = 8; i <= 14; i++) {
      add(`a${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 4000 + i * 2,
      });
      add(`t${i}`, {
        role: "toolResult",
        toolCallId: `r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "Y".repeat(80_000) }], // 20k tok each -> 140k tok!
        timestamp: 4001 + i * 2,
      });
    }
    add("tail2", { role: "assistant", content: [{ type: "text", text: "Tail 2 reply. " + "T".repeat(4_500) }], timestamp: 5000 });

    const aligned2 = alignMessagesWithBranch(liveMsgs, branch);
    const state2 = replayBranchState(aligned2.postResetBranch, aligned2.activeNodes, cfg);
    const view2 = buildFoldedView(structuredClone(liveMsgs), aligned2, state2);
    engine.billingBaseline = {
      promptTokens: 165_000, // LOWER than 1st nudge's 168k, yet +135k growth since 30k!
      activeBlocksSig: state2.activeBlocksSig,
      leafId: prev,
      modelKey: "mock-openai/mock-gpt-vision",
      hadTransientNudge: false,
      transientNudgeTokens: 0,
      renderedEstimate: 141_500,
      overhead: 23_500,
      unfoldedPrunedIds: new Set(),
    };

    const d2 = engine.evaluateNudge({
      alignment: aligned2,
      renderedMessages: view2.messages,
      unfoldedPrunedIds: new Set(),
      branchState: state2,
      config: cfg,
      model,
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(d2.shouldNudge).toBe(true);
    expect(d2.mode).toBe("normal");
    expect(d2.primaryTier).toBe(1);
  });

  test("#2 & #3: prefixTokensX uses block summaryTokens (not raw 150k) & skips elided pure compress carriers across compress/economics/status", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "toolCall", id: "r1", name: "read", arguments: { path: "a.ts" } }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "toolResult", toolCallId: "r1", toolName: "read", content: [{ type: "text", text: "A".repeat(400_000) }], timestamp: 1002 }), // 100k raw tok!
      mkMsg("c1_a", "e3", { role: "assistant", content: [{ type: "toolCall", id: "cc1", name: "compress", arguments: { content: "A".repeat(16_000) } }], timestamp: 1003 }),
      mkMsg("c1_tr", "c1_a", { role: "toolResult", toolCallId: "cc1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 }),
      mkMsg("e4", "c1_tr", { role: "assistant", content: [{ type: "toolCall", id: "r2", name: "read", arguments: { path: "b.ts" } }], timestamp: 1005 }),
      mkMsg("e5", "e4", { role: "toolResult", toolCallId: "r2", toolName: "read", content: [{ type: "text", text: "B".repeat(20_000) }], timestamp: 1006 }), // 5k raw tok
      mkMsg("e6", "e5", { role: "assistant", content: [{ type: "text", text: "Recent tail message exceeding twenty tokens easily." }], timestamp: 1007 }),
    ];

    const rt = makeRuntime(branch);
    // Insert fold entry for b1 (covering e2..e3) with compressCallId = "cc1" right after c1_a
    const b1Rec: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e3",
      startRef: "m0002",
      endRef: "m0003",
      directEntryIds: ["e2", "e3"],
      directBlockIds: [],
      effectiveEntryIds: ["e2", "e3"],
      summary: "Concise b1 summary.",
      compressedTokens: 100_000,
      sourceTokens: 100_000,
      summaryTokens: 200,
      mediaRefs: [],
      occurredStart: 1001,
      occurredEnd: 1002,
      createdAt: 1500,
      compressCallId: "cc1",
    };
    rt.entries.splice(4, 0, {
      id: "f1",
      parentId: "c1_a",
      type: "custom",
      customType: MOLT_CUSTOM_TYPE,
      timestamp: 1500,
      data: { v: 1, op: "fold", blocks: [b1Rec], compressCallId: "cc1" },
    });

    const cfg = mergeConfigForModel({ preserveRecentMessages: 1, preserveRecentTokens: 10 });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const compress = createCompressTool({
      pi: rt.pi,
      getConfig: () => cfg,
      economics,
      cacheLedger,
      onStateMutated: () => {},
    });

    // Fold m0006..m0007 (e4..e5) -> b2!
    const r2 = await compress.execute(
      "cc2",
      { content: "m0006..m0007 [Module B]\nSummary of module B with enough characters to satisfy minimum length." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(r2.isError).toBeUndefined();

    // Check b2's registered prefixTokensX in cacheLedger:
    // Must be ~200 (b1 summary) + ~5 (e1), NOT 100_000 (b1 raw) and NOT +4_000 (elided c1_a)!
    const b2Econ = cacheLedger.getFolds().find((f) => f.blockId === "b2")!;
    expect(b2Econ.prefixTokensX).toBeLessThan(500);

    // Also verify status.ts Composition excludes elided c1_a (which has 16k chars = 4k toolTokens!)
    const statusText = formatMoltStatusReport({ ctx: rt.ctx, config: cfg, economics, scope: "all" });
    expect(statusText).toContain("Composition: 0 tool");

    // Now distill b1..b2 -> b3 (T2): elided (c1_a, c1_tr) sitting BETWEEN b1 and b2 MUST NOT enter directEntryIds or gapTokens!
    const r3 = await compress.execute(
      "cc3",
      { content: "b1..b2 [Combined]\nSource: b1+b2. Combined Tier 2 distilled summary for modules A and B." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(r3.isError).toBeUndefined();
    const state3 = replayBranchState(rt.entries, extractBranchNodes(rt.entries).activeNodes, cfg);
    const b3 = state3.blocks.get("b3")!;
    expect(b3.directEntryIds).toEqual([]); // elided carrier NOT in directEntryIds!
    expect(b3.sourceTokens).toBeLessThan(400); // only b1.summaryTokens + b2.summaryTokens, NOT +4k from c1_a!

    // Also verify discoverDistillationCandidates skips elided carriers in tailTokensT
    const statePreT2 = replayBranchState(
      rt.entries.slice(0, -1),
      extractBranchNodes(rt.entries.slice(0, -1)).activeNodes,
      cfg
    );
    const dCands = discoverDistillationCandidates({
      targetTier: 2,
      activeNodes: extractBranchNodes(rt.entries.slice(0, -1)).activeNodes,
      branchState: statePreT2,
      config: mergeConfigForModel({ tier2MinSummaryTokens: 100 }),
      pricing: { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true },
      overheadTokens: 0,
      requireOld: false,
      relaxedTrigger: true,
    });
    expect(dCands.length).toBe(1);
    expect(dCands[0]!.tailTokensT).toBeLessThan(200); // elided 4k compress call excluded!
  });

  test("#4: range_m partial cut into active block converts to rewrite; enclosing Tier 2/3 block + extra raw is rejected", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "A".repeat(4000) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "B".repeat(4000), timestamp: 1002 }),
      mkMsg("e4", "e3", { role: "assistant", content: [{ type: "text", text: "C".repeat(4000) }], timestamp: 1003 }),
      mkMsg("e5", "e4", { role: "user", content: "Recent user prompt exceeding ten token budget easily.", timestamp: 1004 }),
    ];
    const rt = makeRuntime(branch);
    const cfg = mergeConfigForModel({ preserveRecentMessages: 1, preserveRecentTokens: 10 });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const compress = createCompressTool({
      pi: rt.pi,
      getConfig: () => cfg,
      economics,
      cacheLedger,
      onStateMutated: () => {},
    });

    // Fold m0002..m0003 as b1, then artificially mark b1 as Tier 2
    await compress.execute(
      "c1",
      { content: "m0002..m0003 [First block]\nSummary of m0002..m0003 with more than fifty characters of content." },
      undefined,
      undefined,
      rt.ctx
    );
    const f1Data = rt.entries[rt.entries.length - 1]!.data as Extract<MoltEntryData, { op: "fold" }>;
    f1Data.blocks[0]!.tier = 2;

    // Advance to a new human user turn so legitimate cross-turn partial cut converts to REWRITE
    rt.entries.push(
      mkMsg("e6_next", rt.entries[rt.entries.length - 1]!.id, {
        role: "user",
        content: "Next turn: update b1 summary with extra detail.",
        timestamp: 1005,
      })
    );

    // 4a. Partial cut m0002..m0002 expands to exact b1 (m0002..m0003) -> auto-converts to REWRITE keeping Tier 2!
    const partialRes = await compress.execute(
      "c2",
      { content: "m0002..m0002 [First block updated]\nUpdated summary via partial cut into b1 preserving Tier 2 status." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(partialRes.isError).toBeUndefined();
    expect((partialRes.content[0] as { text: string }).text).toContain("Rewritten b1");
    const stAfterPartial = replayBranchState(rt.entries, extractBranchNodes(rt.entries).activeNodes, cfg);
    expect(stAfterPartial.blocks.get("b1")!.tier).toBe(2);

    // 4b. Enclosing Tier 2 b1 + extra raw m0004 via range_m -> REJECTED (never downgrade Tier 2 to Tier 1!)
    const downgradeRes = await compress.execute(
      "c3",
      { content: "m0002..m0004 [Downgrade attempt]\nAttempted raw range enclosing Tier 2 block b1 plus extra raw message." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(downgradeRes.isError).toBe(true);
    expect((downgradeRes.content[0] as { text: string }).text).toContain("encloses higher-tier block b1");
  });

  test("#5: backlogDrainReady respects config.minContextLimitPct (0.45)", () => {
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const add = (id: string, m: AgentMessage) => {
      branch.push(mkMsg(id, prev, m));
      liveMsgs.push(structuredClone(m));
      prev = id;
    };
    add("u1", { role: "user", content: "root", timestamp: 1000 });
    add("a1", { role: "assistant", content: [{ type: "text", text: "Z".repeat(40_000) }], timestamp: 1001 }); // 10k tok
    add("tail", { role: "user", content: "recent tail user message", timestamp: 1002 });

    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 4_000, // backlogDrainThreshold = min(8k, 0.70*200k) = 8k <= 10k!
      minContextLimitPct: 0.45,
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
    });
    const aligned = alignMessagesWithBranch(liveMsgs, branch);
    const state = replayBranchState(aligned.postResetBranch, aligned.activeNodes, cfg);

    // growthSinceRef = 0 (lastNudgeRefTokens = promptTokens), usagePct = 10k/200k = 5% < 45% -> backlogDrainReady MUST be false!
    const engine = new EconomicsEngine();
    engine.lastNudgeRefTokens = 20_000;
    const dec = engine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: cfg,
      model: { provider: "mock-openai", id: "mock-gpt-vision", api: "openai-completions", contextWindow: 200_000 },
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(dec.shouldNudge).toBe(false);
  });

  test("#6: CacheLedger retires cooling window after warm hitRate>=85%, uses lcpRatio for TTL vs foldRepay, and tracks rewrite cooling", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["sys"]);

    // Turn 1 cold start
    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "b" }], "p/m", 1000);
    ledger.recordTurnUsage({ usage: { input: 20_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 20_100 }, modelKey: "p/m", nowMs: 1000 });

    // Fold b1 on Turn 2
    ledger.registerFold({
      blockId: "b1",
      tier: 1,
      sourceTokensS: 15_000,
      summaryTokensSigma: 500,
      prefixTokensX: 1_000,
      pricing: { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true },
    });
    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "b" }], "p/m", 2000);
    ledger.recordTurnUsage({ usage: { input: 100, cacheRead: 20_000, cacheWrite: 0, output: 100, totalTokens: 20_200 }, modelKey: "p/m", nowMs: 2000 });

    // Turn 3 (post-fold Turn +1): prefix shifted, high hitRate 90% (already warmed!) -> retires cooling window early!
    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "[Folded b1]" }], "p/m", 3000);
    const t3 = ledger.recordTurnUsage({ usage: { input: 1_000, cacheRead: 9_000, cacheWrite: 0, output: 50, totalTokens: 10_050 }, modelKey: "p/m", nowMs: 3000 })!;
    expect(t3.attribution.foldRepay).toBe(1_000);

    // Turn 4 (post-fold Turn +2): 15 minutes idle, prefix UNCHANGED, upstream TTL expired (hitRate 10%) -> MUST go to ttlOrExternal, NOT foldRepay!
    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "[Folded b1]" }, { role: "user", content: "c" }], "p/m", 903_000);
    const t4 = ledger.recordTurnUsage({ usage: { input: 9_500, cacheRead: 1_000, cacheWrite: 0, output: 50, totalTokens: 10_550 }, modelKey: "p/m", nowMs: 903_000 })!;
    expect(t4.attribution.foldRepay).toBe(0);
    expect(t4.attribution.ttlOrExternal).toBe(9_000);
    expect(ledger.getFolds()[0]!.measuredRepayT).toBe(1_000); // NOT polluted by Turn 4 TTL drop!

    // Rewrite b1 on Turn 5 -> Turn 6 post-rewrite cache miss MUST go to foldRepay!
    ledger.registerRewrite({
      blockId: "b1",
      newSummaryTokens: 400,
      prefixTokensX: 1_000,
      pricing: { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true },
    });
    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "[Folded b1]" }, { role: "user", content: "c" }], "p/m", 904_000);
    ledger.recordTurnUsage({ usage: { input: 100, cacheRead: 10_500, cacheWrite: 0, output: 50, totalTokens: 10_650 }, modelKey: "p/m", nowMs: 904_000 });

    ledger.recordOutboundContext([{ role: "user", content: "a" }, { role: "user", content: "[Folded b1 v2]" }, { role: "user", content: "c" }], "p/m", 905_000);
    const t6 = ledger.recordTurnUsage({ usage: { input: 6_000, cacheRead: 4_500, cacheWrite: 0, output: 50, totalTokens: 10_550 }, modelKey: "p/m", nowMs: 905_000 })!;
    expect(t6.attribution.foldRepay).toBe(6_000);
    expect(t6.attribution.ttlOrExternal).toBe(0);
  });

  test("#7: parseCompressContent supports unbracketed `bN topic` on 2nd+ batch section while keeping prose sentences intact", () => {
    const batch1 = [
      "m0002..m0010 t1",
      "Summary for m0002..m0010 discussing module one in detail.",
      "b1 was discussed in passing here.",
      "",
      "b1 topic-v1",
      "Updated summary for block b1 without square brackets around topic.",
    ].join("\n");
    const p1 = parseCompressContent(batch1);
    expect(p1.error).toBeUndefined();
    expect(p1.sections.length).toBe(2);
    expect(p1.sections[0]!.summary).toContain("b1 was discussed in passing here.");
    expect(p1.sections[1]!.kind).toBe("single_b");
    expect(p1.sections[1]!.startToken).toBe("b1");
    expect(p1.sections[1]!.topic).toBe("topic-v1");

    const batch2 = [
      "b1 topic one",
      "First block rewrite summary text exceeding twenty chars.",
      "",
      "b2 topic two",
      "Second block rewrite summary text exceeding twenty chars.",
    ].join("\n");
    const p2 = parseCompressContent(batch2);
    expect(p2.error).toBeUndefined();
    expect(p2.sections.length).toBe(2);
    expect(p2.sections[0]!.startToken).toBe("b1");
    expect(p2.sections[1]!.startToken).toBe("b2");
    expect(p2.sections[1]!.topic).toBe("topic two");
  });

  test("#8: decompress offset/limit-only & ./path normalization & exact line index 3; assistant fingerprint includes stopReason", async () => {
    // 8a. Assistant fingerprint distinguishes same-ms aborted vs normal stopReason
    const fpAborted = computeMessageFingerprint({
      role: "assistant",
      stopReason: "aborted",
      timestamp: 5000,
      content: [{ type: "text", text: "partial" }],
    });
    const fpNormal = computeMessageFingerprint({
      role: "assistant",
      stopReason: "stop",
      timestamp: 5000,
      content: [{ type: "text", text: "partial" }],
    });
    expect(fpAborted).not.toBe(fpNormal);

    // 8b. parseReadPathSpec normalizes leading ./
    expect(parseReadPathSpec("./src/app.ts:10-20").basePath).toBe("src/app.ts");
    expect(parseReadPathSpec("././src/app.ts").basePath).toBe("src/app.ts");

    // 8c. offset-only and limit-only forward read matching
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "read", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "rd_old", name: "read", arguments: { path: "./src/x.ts", limit: 30 } }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "toolResult",
        toolCallId: "rd_old",
        toolName: "read",
        prunedAt: 5000,
        content: [{ type: "text", text: "[Superseded by a newer read of this file]" }],
        timestamp: 1002,
      }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "rd_new", name: "read", arguments: { path: "src/x.ts", offset: 1 } }],
        timestamp: 1003,
      }),
      mkMsg("e5", "e4", {
        role: "toolResult",
        toolCallId: "rd_new",
        toolName: "read",
        content: [{ type: "text", text: "X".repeat(12_000) }],
        timestamp: 1004,
      }),
    ];
    const { allNodes } = extractBranchNodes(branch);
    const hint = findForwardUnprunedReadHint(allNodes[2]!, 2, allNodes, new Map());
    expect(hint).toContain('latest unpruned read of "./src/x.ts" is at m0005');

    // 8d. Exact 1-based line number in exported file index (first section starts at line 3, not 2!)
    const rt = makeRuntime(branch);
    const exportMgr = new SecureExportManager();
    try {
      const decTool = createDecompressTool({
        pi: rt.pi,
        getConfig: () => mergeConfigForModel({}),
        exportManager: exportMgr,
      });
      const res = await decTool.execute("d1", { target: "m0004..m0005", to_file: true }, undefined, undefined, rt.ctx);
      const outText = (res.content[0] as { text: string }).text;
      const filePath = (res.details as { filePath: string }).filePath;
      const fileLines = fs.readFileSync(filePath, "utf8").split("\n");
      // First entry m0004 must be indexed at line 3 and fileLines[2] (0-based) must start with "[m0004]"!
      expect(outText).toContain("- m0004: line 3");
      expect(fileLines[2]).toStartWith("[m0004]");
    } finally {
      exportMgr.cleanup();
    }
  });
});
