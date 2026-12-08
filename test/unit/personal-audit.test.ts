import fs from "node:fs";
import { describe, expect, test } from "bun:test";
import {
  alignMessagesWithBranch,
  extractBranchNodes,
} from "../../src/branch-align.ts";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { registerMoltCommand } from "../../src/commands.ts";
import { DEFAULT_CONFIG, mergeConfigForModel } from "../../src/config.ts";
import {
  EconomicsEngine,
  discoverDistillationCandidates,
} from "../../src/economics.ts";
import {
  assertValidToolPairing,
  buildFoldedView,
} from "../../src/fold-view.ts";
import moltExtension from "../../src/index.ts";
import {
  STATIC_MOLT_DOCTRINE,
  injectStaticDoctrine,
} from "../../src/prompts.ts";
import {
  MOLT_CUSTOM_TYPE,
  collectEffectiveFoldBlockIds,
  replayBranchState,
} from "../../src/state.ts";
import { createCompressTool } from "../../src/tools/compress.ts";
import {
  SecureExportManager,
  createDecompressTool,
} from "../../src/tools/decompress.ts";
import { createSearchFoldedTool } from "../../src/tools/search.ts";
import type {
  AgentMessage,
  CommandDefinition,
  ExtensionAPI,
  ExtensionContext,
  FoldBlockRecord,
  ModelInfo,
  MoltEntryData,
  SessionEntry,
  ToolDefinition,
} from "../../src/types.ts";

function mkMsg(
  id: string,
  parentId: string | null,
  message: AgentMessage,
  ts = Number(message.timestamp ?? 1000)
): SessionEntry {
  return { id, parentId, type: "message", timestamp: ts, message };
}

function mkMolt(
  id: string,
  parentId: string | null,
  data: MoltEntryData,
  ts = 5000
): SessionEntry {
  return {
    id,
    parentId,
    type: "custom",
    customType: MOLT_CUSTOM_TYPE,
    timestamp: ts,
    data,
  };
}

function createHarness(
  initialEntries: SessionEntry[],
  model: ModelInfo = {
    provider: "magpie",
    id: "group/deepseek",
    api: "openai-completions",
    contextWindow: 200_000,
    cost: { input: 0.15, output: 0.6, cacheRead: 0.003, cacheWrite: 0 },
  }
) {
  const entries: SessionEntry[] = [...initialEntries];
  const tools = new Map<string, ToolDefinition>();
  const commands = new Map<string, CommandDefinition>();
  const handlers = new Map<string, Array<(ev: any, ctx: any) => any>>();
  let seq = 1000;

  const typebox = {
    Type: {
      Object: (p: Record<string, unknown>) => ({ type: "object", properties: p }),
      String: (o?: Record<string, unknown>) => ({ type: "string", ...o }),
      Number: (o?: Record<string, unknown>) => ({ type: "number", ...o }),
      Boolean: (o?: Record<string, unknown>) => ({ type: "boolean", ...o }),
      Optional: (s: unknown) => s,
    },
  };

  const pi: ExtensionAPI = {
    typebox,
    on(event: string, handler: (ev: any, ctx: any) => any) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    registerTool(tool) {
      tools.set(tool.name, tool);
    },
    registerCommand(name, options) {
      commands.set(name, options);
    },
    appendEntry(customType, data) {
      const prev = entries.length > 0 ? entries[entries.length - 1]!.id : null;
      entries.push({
        id: `m_entry_${++seq}`,
        parentId: prev,
        type: "custom",
        customType,
        data,
        timestamp: Date.now(),
      });
    },
    sendMessage() {},
  };

  const ctx: ExtensionContext = {
    cwd: "/tmp/molt-audit-nonexistent",
    hasUI: false,
    model,
    sessionManager: {
      getBranch: () => entries,
      getEntries: () => entries,
      getLeafId: () => (entries.length > 0 ? entries[entries.length - 1]!.id : null),
      getSessionId: () => "sess_personal_audit",
    },
  };

  const emit = async (event: string, payload: Record<string, unknown>) => {
    let lastResult: any;
    for (const fn of handlers.get(event) ?? []) {
      const r = await fn(payload, ctx);
      if (r !== undefined) lastResult = r;
    }
    return lastResult;
  };

  return { entries, tools, commands, handlers, pi, ctx, emit };
}

describe("Personal line-by-line audit bug fixes regression suite", () => {
  test("Bug 1 & 6b: fold-view restores pre-fold anchors (with ZYt) on tool-pair split fallback and strips ZYt from discarded source slot on same-length active-tail clone", () => {
    const ZYt = Symbol("agent.message.contextHistoryIndex");

    // Part A: Corrupted/partial block placement that swallows assistant(toolCall) while leaving toolResult outside
    const badBlock: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e1",
      endEntryId: "e2",
      startRef: "m0001",
      endRef: "m0002",
      directEntryIds: ["e1", "e2"],
      directBlockIds: [],
      effectiveEntryIds: ["e1", "e2"],
      summary: "Corrupted partial placement cutting tool pair.",
      compressedTokens: 2_000,
      sourceTokens: 2_000,
      summaryTokens: 40,
      mediaRefs: [],
      occurredStart: 1000,
      occurredEnd: 1001,
      createdAt: 2000,
      compressCallId: "cc_bad_fixture",
    };

    const branchBad: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "start task", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "tc_split", name: "read", arguments: { path: "a.ts" } }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "toolResult",
        toolCallId: "tc_split",
        toolName: "read",
        content: [{ type: "text", text: "file contents" }],
        timestamp: 1002,
      }),
      mkMolt("f_bad", "e3", { v: 1, op: "fold", blocks: [badBlock], compressCallId: "cc_bad_fixture" }),
      mkMsg("e4", "f_bad", { role: "user", content: "next prompt", timestamp: 1003 }),
    ];

    const liveBad: AgentMessage[] = branchBad
      .filter((e) => e.type === "message")
      .map((e, idx) => {
        const m = structuredClone(e.message!);
        (m as unknown as Record<symbol, unknown>)[ZYt] = idx;
        return m;
      });
    const origAnchorRef = liveBad[0]!;

    const alignedBad = alignMessagesWithBranch(liveBad, branchBad);
    const stateBad = replayBranchState(
      alignedBad.postResetBranch,
      alignedBad.activeNodes,
      DEFAULT_CONFIG
    );
    const viewBad = buildFoldedView(liveBad, alignedBad, stateBad);

    expect(viewBad.pairingFallbackTriggered).toBe(true);
    expect(viewBad.foldedBlockIds).toEqual([]);
    expect(assertValidToolPairing(viewBad.messages).valid).toBe(true);
    expect(viewBad.messages.length).toBe(4);
    // Anchor object identity AND ZYt Symbol restored cleanly in-place, and stamped!
    expect(viewBad.messages[0]).toBe(origAnchorRef);
    expect((viewBad.messages[0] as unknown as Record<symbol, unknown>)[ZYt]).toBe(0);
    expect(viewBad.messages[0]!.content).toBe("[m0001] start task");
    expect((viewBad.messages[2]!.content as any)[0].text).toBe("[m0003] file contents");

    // Part B: 1-message block fold (`result.length === eventMessages.length`) with active-tail carrier:
    // source slot `eventMessages[idx]` MUST also have ZYt stripped so omp emitContext never re-attaches ZYt!
    const singleMsgBlock: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e2",
      startRef: "m0002",
      endRef: "m0002",
      directEntryIds: ["e2"],
      directBlockIds: [],
      effectiveEntryIds: ["e2"],
      summary: "Folded single large bashExecution output cleanly.",
      compressedTokens: 12_000,
      sourceTokens: 12_000,
      summaryTokens: 40,
      mediaRefs: [],
      occurredStart: 1001,
      occurredEnd: 1001,
      createdAt: 2000,
      compressCallId: "cc_single",
    };

    const branchSingle: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "run build", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "bashExecution",
        command: "bun run build",
        output: "X".repeat(48_000),
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", { role: "user", content: "fold build log", timestamp: 1002 }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_single", name: "compress", arguments: { content: "m0002..m0002 ..." } }],
        timestamp: 1003,
      }),
      mkMolt("f1", "e4", { v: 1, op: "fold", blocks: [singleMsgBlock], compressCallId: "cc_single" }),
      mkMsg("e5", "f1", {
        role: "toolResult",
        toolCallId: "cc_single",
        toolName: "compress",
        content: [{ type: "text", text: "[Folded b1]" }],
        timestamp: 1004,
      }),
    ];
    const liveSingle: AgentMessage[] = branchSingle
      .filter((e) => e.type === "message")
      .map((e, idx) => {
        const m = structuredClone(e.message!);
        (m as unknown as Record<symbol, unknown>)[ZYt] = idx;
        return m;
      });
    const alignedSingle = alignMessagesWithBranch(liveSingle, branchSingle);
    const stateSingle = replayBranchState(
      alignedSingle.postResetBranch,
      alignedSingle.activeNodes,
      DEFAULT_CONFIG
    );
    const viewSingle = buildFoldedView(liveSingle, alignedSingle, stateSingle);

    expect(viewSingle.messages.length).toBe(liveSingle.length); // exact same length!
    expect(viewSingle.retainedCarrierCallIds).toEqual(["cc_single"]);
    expect(Object.getOwnPropertySymbols(viewSingle.messages[3]!)).toEqual([]);
    expect(Object.getOwnPropertySymbols(viewSingle.messages[4]!)).toEqual([]);
    expect(Object.getOwnPropertySymbols(liveSingle[3]!)).toEqual([]);
    expect(Object.getOwnPropertySymbols(liveSingle[4]!)).toEqual([]);
  });

  test("Bug 2: discoverDistillationCandidates splits runs across protected gap messages and counts unprotected gap tokens in sourceTokens (not tailTokensT)", async () => {
    const mkT1 = (
      blockId: string,
      entryId: string,
      ref: string
    ): FoldBlockRecord => ({
      blockId,
      tier: 1,
      startEntryId: entryId,
      endEntryId: entryId,
      startRef: ref,
      endRef: ref,
      directEntryIds: [entryId],
      directBlockIds: [],
      effectiveEntryIds: [entryId],
      summary: `Summary for ${blockId} with substantial architectural notes. ` + "S".repeat(6_000),
      compressedTokens: 25_000,
      sourceTokens: 25_000,
      summaryTokens: 1_600,
      mediaRefs: [],
      occurredStart: 1000,
      occurredEnd: 1000,
      createdAt: 1500,
      compressCallId: `cc_${blockId}`,
    });

    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root goal", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "A".repeat(80_000) }], timestamp: 1001 }),
      mkMsg("e_prot", "e2", { role: "user", content: "CRITICAL_CONSTRAINT: keep this raw", timestamp: 1002 }),
      mkMsg("e3", "e_prot", { role: "assistant", content: [{ type: "text", text: "B".repeat(80_000) }], timestamp: 1003 }),
      mkMsg("e_gap", "e3", { role: "user", content: "G".repeat(4_000), timestamp: 1004 }), // ~1000 tok unprotected gap!
      mkMsg("e4", "e_gap", { role: "assistant", content: [{ type: "text", text: "C".repeat(80_000) }], timestamp: 1005 }),
      mkMolt("f_all", "e4", {
        v: 1,
        op: "fold",
        compressCallId: "cc_all",
        blocks: [
          mkT1("b1", "e2", "m0002"),
          mkT1("b2", "e3", "m0004"),
          mkT1("b3", "e4", "m0006"),
        ],
      }),
      mkMsg("a_age1", "f_all", { role: "assistant", content: [{ type: "text", text: "turn 1" }], timestamp: 1006 }),
      mkMsg("a_age2", "a_age1", { role: "assistant", content: [{ type: "text", text: "turn 2" }], timestamp: 1007 }),
      mkMsg("u_tail", "a_age2", { role: "user", content: "recent prompt", timestamp: 1008 }),
    ];

    const cfg = mergeConfigForModel({
      promotionThreshold: 2,
      tier2TriggerBlocks: 2,
      tier2MinSummaryTokens: 2_000,
      protectedUserPatterns: ["CRITICAL_CONSTRAINT:"],
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
    });
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const branchState = replayBranchState(postResetBranch, activeNodes, cfg);

    const candidates = discoverDistillationCandidates({
      targetTier: 2,
      activeNodes,
      branchState,
      config: cfg,
      pricing: { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true },
      overheadTokens: 0,
      requireOld: true,
      relaxedTrigger: false,
      protectedEntryIds: new Set(["e1", "e_prot", "u_tail"]),
    });

    // Must split around protected `e_prot` -> proposes ONLY `b2..b3` (never `b1..b3`!)
    expect(candidates.length).toBe(1);
    expect(candidates[0]!.startBlockId).toBe("b2");
    expect(candidates[0]!.endBlockId).toBe("b3");
    // Unprotected gap `e_gap` (~1004 tok) is absorbed into sourceTokens (1600 + 1600 + ~1004 > 4000) and NOT in tailTokensT!
    expect(candidates[0]!.sourceTokens).toBeGreaterThan(4_100);
    expect(candidates[0]!.tailTokensT).toBeLessThan(100);

    // Confirm compress tool accepts the exact candidate `b2..b3` on the first try!
    const h = createHarness(branch);
    const compress = createCompressTool({
      pi: h.pi,
      getConfig: () => cfg,
      economics: new EconomicsEngine(),
      cacheLedger: new CacheLedger(),
      onStateMutated: () => {},
    });
    const res = await compress.execute(
      "cc_distill",
      { content: "b2..b3 [Phase 2-3]\nSource: b2+b3 distilled cleanly including absorbed gap message." },
      undefined,
      undefined,
      h.ctx
    );
    expect(res.isError).toBeUndefined();
  });

  test("Bug 3: /molt toggle disabled turns do not poison billingBaseline.overhead when molt is re-enabled", async () => {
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
      summary: "Compact summary of 200K raw tokens.",
      compressedTokens: 200_000,
      sourceTokens: 200_000,
      summaryTokens: 100,
      mediaRefs: [],
      occurredStart: 1001,
      occurredEnd: 1002,
      createdAt: 1500,
      compressCallId: "cc_toggle_1",
    };

    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "initial request", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "X".repeat(400_000) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "Y".repeat(400_000), timestamp: 1002 }),
      mkMolt("f1", "e3", { v: 1, op: "fold", blocks: [b1], compressCallId: "cc_toggle_1" }),
      mkMsg("e4", "f1", { role: "user", content: "short follow up", timestamp: 1003 }),
    ];

    const h = createHarness(branch);
    moltExtension(h.pi);
    const moltCmd = h.commands.get("molt")!;

    const buildLive = () =>
      h.entries
        .filter((e) => e.type === "message")
        .map((e) => structuredClone(e.message!));

    // Turn 1 (molt ENABLED): folded prompt is ~5,200 tokens (5K system overhead + ~200 rendered)
    await h.emit("before_agent_start", { systemPrompt: ["Base system prompt"] });
    const ctxRes1 = await h.emit("context", { messages: buildLive() });
    expect(ctxRes1?.messages.length).toBe(3); // e1, b1, e4
    await h.emit("turn_end", {
      message: {
        role: "assistant",
        stopReason: "stop",
        content: [{ type: "text", text: "ok 1" }],
        usage: { input: 5_200, output: 30, cacheRead: 0, cacheWrite: 0 },
      },
    });

    // Disable molt via `/molt toggle`
    await moltCmd.handler("toggle", h.ctx);

    // Turn 2 (molt DISABLED): raw unfolded 205,200 tokens sent to provider
    const ctxRes2 = await h.emit("context", { messages: buildLive() });
    expect(ctxRes2).toBeUndefined();
    await h.emit("turn_end", {
      message: {
        role: "assistant",
        stopReason: "stop",
        content: [{ type: "text", text: "ok 2" }],
        usage: { input: 205_200, output: 30, cacheRead: 5_000, cacheWrite: 0 },
      },
    });

    // Re-enable molt via `/molt toggle`
    await moltCmd.handler("toggle", h.ctx);

    // Turn 3 (molt RE-ENABLED): watermark MUST NOT carry a poisoned 205K phantom overhead (which would fire Emergency >=95%!)
    const ctxRes3 = await h.emit("context", { messages: buildLive() });
    expect(ctxRes3?.messages.length).toBe(3);
    const serializedTurn3 = JSON.stringify(ctxRes3.messages);
    expect(serializedTurn3).not.toContain("<molt-nudge>");
  });

  test("Bug 4: CacheLedger freezes dropped/rewound folds, preserves multi-tier ancestor savings, attributes manual drop/undo to foldRepay, and handles session_tree/session_compact cleanly", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash("sys");
    const pricing = { r: 0.1, w: 1.0, q: 4.0, hasExplicitCost: true };

    // Turn 1: initial warm baseline
    const msgs1: AgentMessage[] = [
      { role: "user", content: "A".repeat(40_000) },
      { role: "assistant", content: [{ type: "text", text: "B".repeat(40_000) }] },
    ];
    ledger.recordOutboundContext(msgs1, "m/1", 1_000);
    ledger.recordTurnUsage({
      usage: { input: 20_000, output: 100, cacheRead: 0, cacheWrite: 0, totalTokens: 20_100 },
      modelKey: "m/1",
      nowMs: 1_000,
    });

    // Turn 2: compress executes during Turn 2 (foldTurnSeq = 2), then Turn 2 completes
    ledger.registerFold({
      blockId: "b1",
      tier: 1,
      sourceTokensS: 20_000,
      summaryTokensSigma: 1_000,
      prefixTokensX: 1_000,
      pricing,
    });
    ledger.recordOutboundContext(msgs1, "m/1", 1_500);
    ledger.recordTurnUsage({
      usage: { input: 500, output: 120, cacheRead: 19_500, cacheWrite: 0, totalTokens: 20_120 },
      modelKey: "m/1",
      effectiveFoldIds: new Set(["b1"]),
      nowMs: 1_500,
    });

    // Turn 3: first post-fold turn with b1 active -> b1 accrues turnsSinceFold = 1
    const msgs2: AgentMessage[] = [
      { role: "user", synthetic: true, content: [{ type: "text", text: "[Folded Context b1] " + "S".repeat(4_000) }] },
      { role: "user", content: "next" },
    ];
    ledger.recordOutboundContext(msgs2, "m/1", 2_000);
    ledger.recordTurnUsage({
      usage: { input: 1_200, output: 50, cacheRead: 1_000, cacheWrite: 0, totalTokens: 2_250 },
      modelKey: "m/1",
      effectiveFoldIds: new Set(["b1"]),
      nowMs: 2_000,
    });
    expect(ledger.getFolds()[0]!.turnsSinceFold).toBe(1);
    const savedAtTurn2 = ledger.getFolds()[0]!.netSavedTokens;

    // User runs `/molt drop b1` -> registers manual mutation and removes b1 from effectiveFoldIds!
    ledger.registerManualMutation({ blockId: "b1" });

    // Turn 4: unfolded raw messages return -> prefix re-pay attributed to foldRepay (NOT ttlOrExternal!), and b1 stays frozen!
    const msgs3: AgentMessage[] = [
      ...msgs1,
      { role: "user", content: "after drop " + "C".repeat(8_000) },
    ];
    ledger.recordOutboundContext(msgs3, "m/1", 3_000);
    const rec3 = ledger.recordTurnUsage({
      usage: { input: 19_500, output: 50, cacheRead: 500, cacheWrite: 0, totalTokens: 20_050 },
      modelKey: "m/1",
      effectiveFoldIds: new Set(),
      nowMs: 3_000,
    })!;
    expect(rec3.attribution.ttlOrExternal).toBe(0);
    expect(rec3.attribution.foldRepay).toBeGreaterThan(0);
    // Dropped b1 MUST freeze turnsSinceFold & netSavedTokens!
    expect(ledger.getFolds()[0]!.turnsSinceFold).toBe(1);
    expect(ledger.getFolds()[0]!.netSavedTokens).toBe(savedAtTurn2);

    // Branch transition (`/rewind` from 20k back to 6k with 2k cacheRead): no fake Upstream TTL anomaly!
    ledger.onBranchTransition();
    ledger.recordOutboundContext([{ role: "user", content: "rewound" }], "m/1", 4_000);
    const rec4 = ledger.recordTurnUsage({
      usage: { input: 4_000, output: 40, cacheRead: 2_000, cacheWrite: 0, totalTokens: 6_040 },
      modelKey: "m/1",
      effectiveFoldIds: new Set(),
      nowMs: 4_000,
    })!;
    expect(rec4.attribution.ttlOrExternal).toBe(0);
    expect(rec4.attribution.newContent).toBe(4_000);
    expect(rec4.anomalyReason).toBeUndefined();

    // Verify collectEffectiveFoldBlockIds includes T1 ancestors superseded by active T2, and drops all when T2 is dropped
    const t1a: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e2",
      startRef: "m0002",
      endRef: "m0002",
      directEntryIds: ["e2"],
      directBlockIds: [],
      effectiveEntryIds: ["e2"],
      summary: "t1a",
      compressedTokens: 10_000,
      sourceTokens: 10_000,
      summaryTokens: 500,
      mediaRefs: [],
      occurredStart: 1000,
      occurredEnd: 1000,
      createdAt: 1100,
      compressCallId: "cc_t1a",
    };
    const t1b: FoldBlockRecord = {
      ...t1a,
      blockId: "b2",
      startEntryId: "e3",
      endEntryId: "e3",
      startRef: "m0003",
      endRef: "m0003",
      directEntryIds: ["e3"],
      effectiveEntryIds: ["e3"],
    };
    const t2: FoldBlockRecord = {
      ...t1a,
      blockId: "b3",
      tier: 2,
      startEntryId: "e2",
      endEntryId: "e3",
      startRef: "m0002",
      endRef: "m0003",
      directEntryIds: [],
      directBlockIds: ["b1", "b2"],
      effectiveEntryIds: ["e2", "e3"],
      compressedTokens: 20_000,
      sourceTokens: 1_000,
      summaryTokens: 150,
    };
    const treeEntries: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "u1" }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "a1" }] }),
      mkMsg("e3", "e2", { role: "user", content: "u2" }),
      mkMolt("f1", "e3", { v: 1, op: "fold", blocks: [t1a, t1b], compressCallId: "cc_t1" }),
      mkMolt("f2", "f1", { v: 1, op: "fold", blocks: [t2], compressCallId: "cc_t2" }),
    ];
    const nodes = extractBranchNodes(treeEntries).activeNodes;
    const stActive = replayBranchState(treeEntries, nodes, DEFAULT_CONFIG);
    expect([...collectEffectiveFoldBlockIds(stActive)].sort()).toEqual(["b1", "b2", "b3"]);

    treeEntries.push(mkMolt("f3", "f2", { v: 1, op: "retire", blockIds: ["b3"], reason: "manual" }));
    const stDropped = replayBranchState(treeEntries, nodes, DEFAULT_CONFIG);
    expect([...collectEffectiveFoldBlockIds(stDropped)]).toEqual([]);
  });

  test("Bug 5: compress rejects negative-savings summaries atomically, excludes elided carriers from effectiveEntryIds/decompress/search, and orders decompress(full=false) chronologically", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "tiny msg" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "assistant", content: [{ type: "text", text: "A".repeat(8_000) }], timestamp: 1002 }),
      mkMsg("c1_err_a", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_fail", name: "compress", arguments: { content: "SECRET_CARRIER_NOISE_TOKEN" } }],
        timestamp: 1003,
      }),
      mkMsg("c1_err_tr", "c1_err_a", {
        role: "toolResult",
        toolCallId: "cc_fail",
        toolName: "compress",
        isError: true,
        content: [{ type: "text", text: "[compress rejected] SECRET_CARRIER_NOISE_TOKEN" }],
        timestamp: 1004,
      }),
      mkMsg("c1_ok_a", "c1_err_tr", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_ok1", name: "compress", arguments: { content: "SECRET_CARRIER_NOISE_TOKEN_OK" } }],
        timestamp: 1005,
      }),
      mkMsg("c1_ok_tr", "c1_ok_a", {
        role: "toolResult",
        toolCallId: "cc_ok1",
        toolName: "compress",
        content: [{ type: "text", text: "[Folded b1]" }],
        timestamp: 1006,
      }),
      mkMsg("e_gap", "c1_ok_tr", { role: "user", content: "MIDDLE_CHRONOLOGICAL_GAP_NOTE " + "M".repeat(400), timestamp: 1007 }),
      mkMsg("e4", "e_gap", { role: "assistant", content: [{ type: "text", text: "B".repeat(8_000) }], timestamp: 1008 }),
      mkMsg("e_tail", "e4", { role: "user", content: "recent protected tail", timestamp: 1009 }),
    ];

    const cfg = mergeConfigForModel({ preserveRecentMessages: 1, preserveRecentTokens: 5 });
    const h = createHarness(branch);
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const exportManager = new SecureExportManager();

    try {
      const compress = createCompressTool({
        pi: h.pi,
        getConfig: () => cfg,
        economics,
        cacheLedger,
        onStateMutated: () => {},
      });
      const decompress = createDecompressTool({
        pi: h.pi,
        getConfig: () => cfg,
        exportManager,
      });
      const search = createSearchFoldedTool({
        pi: h.pi,
        getConfig: () => cfg,
      });

      // 5a: Multi-section batch where section 1 (m0003..m0003, ~2000 tok) is valid,
      // and section 2 (m0002..m0002, ~6 tok) has a bloated >=250-tok summary >= sourceTokens -> ENTIRE batch rejected atomically!
      const entriesBefore = h.entries.length;
      const bloatedRes = await compress.execute(
        "cc_bloated",
        {
          content: [
            "m0003..m0003 [Valid large]",
            "Compact summary of 2000-token message e3 saving over 1950 tokens.",
            "",
            "m0002..m0002 [Bloated tiny]",
            "Bloated verbatim dump exceeding both sourceTokens and 250-token framing floor: " + "W".repeat(1_200),
          ].join("\n"),
        },
        undefined,
        undefined,
        h.ctx
      );
      expect(bloatedRes.isError).toBe(true);
      expect((bloatedRes.content[0] as { text: string }).text).toContain("not smaller than source content");
      expect(h.entries.length).toBe(entriesBefore);
      expect(cacheLedger.getFolds().length).toBe(0);

      // 5b: Fold e3 (m0003) as b1 using compressCallId "cc_ok1" (so c1_err_* and c1_ok_* become elided carriers!),
      // fold e4 (m0009) as b2, then distill b1..b2 -> b3 (which spans across elided carriers AND gap message m0008!)
      const rB1 = await compress.execute(
        "cc_ok1",
        { content: "m0003..m0003 [Mod A]\nSummary of module A implementation with verified behavior and paths." },
        undefined,
        undefined,
        h.ctx
      );
      expect(rB1.isError).toBeUndefined();

      const rB2 = await compress.execute(
        "cc_ok2",
        { content: "m0009..m0009 [Mod B]\nSummary of module B implementation with verified behavior and paths." },
        undefined,
        undefined,
        h.ctx
      );
      expect(rB2.isError).toBeUndefined();

      const rB3 = await compress.execute(
        "cc_ok3",
        { content: "b1..b2 [Combined A+B]\nSource: b1+b2 distilled summary covering Mod A, middle gap note, and Mod B." },
        undefined,
        undefined,
        h.ctx
      );
      expect(rB3.isError).toBeUndefined();

      const st = replayBranchState(
        h.entries,
        extractBranchNodes(h.entries).activeNodes,
        cfg
      );
      const b3 = st.blocks.get("b3")!;
      expect(b3.effectiveEntryIds).not.toContain("c1_err_a");
      expect(b3.effectiveEntryIds).not.toContain("c1_err_tr");
      expect(b3.effectiveEntryIds).not.toContain("c1_ok_a");
      expect(b3.effectiveEntryIds).not.toContain("c1_ok_tr");
      expect(b3.effectiveEntryIds).toEqual(["e3", "e_gap", "e4"]);

      // search_folded MUST NOT match SECRET_CARRIER_NOISE_TOKEN from elided compress calls!
      const searchRes = await search.execute(
        "s1",
        { query: "SECRET_CARRIER_NOISE_TOKEN" },
        undefined,
        undefined,
        h.ctx
      );
      expect((searchRes.content[0] as { text: string }).text).toContain("No matches found");

      // decompress("b3", { full: true }) (>10KB -> exported to secure file) MUST NOT leak SECRET_CARRIER_NOISE_TOKEN!
      const decFull = await decompress.execute(
        "d_full",
        { target: "b3", full: true },
        undefined,
        undefined,
        h.ctx
      );
      const decFullNotice = (decFull.content[0] as { text: string }).text;
      expect(decFullNotice).not.toContain("SECRET_CARRIER_NOISE_TOKEN");
      const exportedPath = (decFull.details as { filePath?: string } | undefined)?.filePath;
      const decFullBody = exportedPath ? fs.readFileSync(exportedPath, "utf8") : decFullNotice;
      expect(decFullBody).not.toContain("SECRET_CARRIER_NOISE_TOKEN");
      expect(decFullBody).toContain("MIDDLE_CHRONOLOGICAL_GAP_NOTE");

      // decompress("b3", { full: false }) MUST place [b1, m0008 (e_gap), b2] in strict chronological order!
      const decTiered = await decompress.execute(
        "d_tiered",
        { target: "b3", full: false },
        undefined,
        undefined,
        h.ctx
      );
      const decTieredText = (decTiered.content[0] as { text: string }).text;
      const idxB1 = decTieredText.indexOf("[b1 |");
      const idxGap = decTieredText.indexOf("MIDDLE_CHRONOLOGICAL_GAP_NOTE");
      const idxB2 = decTieredText.indexOf("[b2 |");
      expect(idxB1).toBeGreaterThan(0);
      expect(idxGap).toBeGreaterThan(idxB1);
      expect(idxB2).toBeGreaterThan(idxGap);
    } finally {
      exportManager.cleanup();
    }
  });

  test("Bug 6a & 6c: failed pure compress attempts never age young blocks, and injectStaticDoctrine is idempotent on string-flattened system prompts", () => {
    const b1: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e2",
      startRef: "m0002",
      endRef: "m0002",
      directEntryIds: ["e2"],
      directBlockIds: [],
      effectiveEntryIds: ["e2"],
      summary: "Folded b1.",
      compressedTokens: 5_000,
      sourceTokens: 5_000,
      summaryTokens: 50,
      mediaRefs: [],
      occurredStart: 1000,
      occurredEnd: 1000,
      createdAt: 1100,
      compressCallId: "cc_1",
    };

    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "u1", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "a1" }], timestamp: 1001 }),
      mkMsg("c_ok", "e2", {
        role: "assistant",
        content: [{ type: "toolCall", id: "cc_1", name: "compress", arguments: { content: "..." } }],
        timestamp: 1002,
      }),
      mkMolt("f1", "c_ok", { v: 1, op: "fold", blocks: [b1], compressCallId: "cc_1" }),
      mkMsg("c_ok_tr", "f1", {
        role: "toolResult",
        toolCallId: "cc_1",
        toolName: "compress",
        content: [{ type: "text", text: "[Folded b1]" }],
        timestamp: 1003,
      }),
      // Two failed pure compress retries (NOT in consumedCompressCallIds!)
      mkMsg("c_fail1", "c_ok_tr", {
        role: "assistant",
        stopReason: "toolUse",
        content: [{ type: "toolCall", id: "cc_bad1", name: "compress", arguments: { content: "x" } }],
        timestamp: 1004,
      }),
      mkMsg("c_fail1_tr", "c_fail1", {
        role: "toolResult",
        toolCallId: "cc_bad1",
        toolName: "compress",
        isError: true,
        content: [{ type: "text", text: "[compress rejected]" }],
        timestamp: 1005,
      }),
      mkMsg("c_fail2", "c_fail1_tr", {
        role: "assistant",
        stopReason: "toolUse",
        content: [{ type: "toolCall", id: "cc_bad2", name: "compress", arguments: { content: "y" } }],
        timestamp: 1006,
      }),
      mkMsg("c_fail2_tr", "c_fail2", {
        role: "toolResult",
        toolCallId: "cc_bad2",
        toolName: "compress",
        isError: true,
        content: [{ type: "text", text: "[compress rejected]" }],
        timestamp: 1007,
      }),
    ];

    const cfg = mergeConfigForModel({ promotionThreshold: 2 });
    const st = replayBranchState(
      branch,
      extractBranchNodes(branch).activeNodes,
      cfg
    );
    expect(st.blocks.get("b1")!.survivedTurns).toBe(0);
    expect(st.blocks.get("b1")!.age).toBe("young");

    // Flattened single-string systemPrompt already containing doctrine -> must return null (no double-injection)
    const flattened = `Base system instructions\n\n${STATIC_MOLT_DOCTRINE}\n\n<memories>\nfoo\n</memories>`;
    expect(injectStaticDoctrine(flattened)).toBeNull();
  });
});
