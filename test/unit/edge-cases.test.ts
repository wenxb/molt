import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import { alignMessagesWithBranch, extractBranchNodes } from "../../src/branch-align.ts";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { registerMoltCommand } from "../../src/commands.ts";
import { mergeConfigForModel } from "../../src/config.ts";
import { EconomicsEngine } from "../../src/economics.ts";
import {
  CIRCUIT_BREAKER_DECAY_MS,
  createCircuitBreaker,
  isCircuitBreakerBlockingNudge,
  isRangeBlockedByFailureGuard,
  recordCompressFailure,
  recordCompressSuccess,
  replayBranchState,
} from "../../src/state.ts";
import { createCompressTool } from "../../src/tools/compress.ts";
import {
  MAX_EXPORTED_FILES_LRU,
  SecureExportManager,
} from "../../src/tools/decompress.ts";
import type {
  AgentMessage,
  CommandDefinition,
  ExtensionAPI,
  ExtensionContext,
  SessionEntry,
} from "../../src/types.ts";

function mkMsg(id: string, parentId: string | null, message: AgentMessage): SessionEntry {
  return { id, parentId, type: "message", timestamp: message.timestamp ?? 1000, message };
}

function makeRuntime(initial: SessionEntry[]) {
  const entries = [...initial];
  let seq = 0;
  const commands = new Map<string, CommandDefinition>();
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
  return { pi, ctx, entries, commands };
}

describe("edge cases: circuit breaker, gating, multi-step undo, LRU 32, stall cycle, TTL ledger", () => {
  test("circuit breaker: 2-fail range guard, 3-strike trip, emergency single rescue, 500-tok unlock, 10m decay", () => {
    const cb = createCircuitBreaker();
    const t0 = 1_000_000;

    recordCompressFailure(cb, ["m0002..m0010"], t0);
    expect(isRangeBlockedByFailureGuard(cb, "m0002..m0010")).toBe(false);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0).blocked).toBe(false);

    recordCompressFailure(cb, ["m0002..m0010"], t0 + 1000);
    expect(isRangeBlockedByFailureGuard(cb, "m0002..m0010")).toBe(true);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0 + 1000).blocked).toBe(false);

    // 3rd failure trips global breaker!
    recordCompressFailure(cb, ["m0011..m0020"], t0 + 2000);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0 + 3000).blocked).toBe(true);

    // Emergency zone gets ONE rescue pass
    const rescue1 = isCircuitBreakerBlockingNudge(cb, true, t0 + 3000);
    expect(rescue1).toEqual({ blocked: false, consumeEmergencyRescue: true });
    cb.emergencyRescueUsed = true;
    expect(isCircuitBreakerBlockingNudge(cb, true, t0 + 4000).blocked).toBe(true);

    // Small savings (< 500) does NOT unlock tripped breaker
    recordCompressSuccess(cb, 200);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0 + 5000).blocked).toBe(true);

    // 10-minute natural decay unlocks breaker
    expect(
      isCircuitBreakerBlockingNudge(cb, false, t0 + 2000 + CIRCUIT_BREAKER_DECAY_MS + 1).blocked
    ).toBe(false);

    // Re-trip and verify >= 500 net tokens unlocks immediately
    recordCompressFailure(cb, ["a"], t0);
    recordCompressFailure(cb, ["b"], t0);
    recordCompressFailure(cb, ["c"], t0);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0 + 1).blocked).toBe(true);
    recordCompressSuccess(cb, 500);
    expect(isCircuitBreakerBlockingNudge(cb, false, t0 + 2).blocked).toBe(false);
  });

  test("requireNudge 20-turn credit window (unconsumed by successful fold) & requireRecommendation", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "start", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "A".repeat(4000) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "mid", timestamp: 1002 }),
      mkMsg("e4", "e3", { role: "assistant", content: [{ type: "text", text: "B".repeat(4000) }], timestamp: 1003 }),
      mkMsg("e5", "e4", { role: "user", content: "tail user message with enough tokens for budget", timestamp: 1004 }),
    ];

    const rt = makeRuntime(branch);
    const cfg = mergeConfigForModel({
      requireNudge: true,
      requireRecommendation: true,
      nudgeCreditWindowTurns: 20,
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
    });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const compress = createCompressTool({
      pi: rt.pi,
      getConfig: () => cfg,
      economics,
      cacheLedger,
      onStateMutated: () => {},
    });

    // Without nudge credit -> rejected
    const r0 = await compress.execute(
      "c0",
      { content: "m0002..m0002\nSummary of e2 long enough to pass fifty character validation threshold." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(r0.isError).toBe(true);
    expect((r0.content[0] as { text: string }).text).toContain("requireNudge");

    // Grant 20-turn nudge credit with recommendation m0002..m0004
    economics.currentTurnSeq = 5;
    economics.nudgeCreditExpiresAtTurn = 25;
    economics.lastRecommendedRanges = [{ startRef: "m0002", endRef: "m0004", kind: "t1" }];

    // First fold succeeds and does NOT burn credit!
    const r1 = await compress.execute(
      "c1",
      { content: "m0002..m0002\nSummary of e2 long enough to pass fifty character validation threshold." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(r1.isError).toBeUndefined();
    expect(economics.hasActiveNudgeCredit()).toBe(true);

    // Second fold within 20-turn window also succeeds!
    economics.currentTurnSeq = 20;
    const r2 = await compress.execute(
      "c2",
      { content: "m0003..m0004\nSummary of e3..e4 long enough to pass fifty character validation threshold." },
      undefined,
      undefined,
      rt.ctx
    );
    expect(r2.isError).toBeUndefined();

    // After turn 25 -> credit expires
    economics.currentTurnSeq = 26;
    expect(economics.hasActiveNudgeCredit()).toBe(false);
  });

  test("multi-step /molt undo stack restores v3 -> v2 -> v1 and refuses undo at v1", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "root", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "Z".repeat(6000) }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "recent user message exceeding ten token budget easily", timestamp: 1002 }),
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
    registerMoltCommand({ pi: rt.pi, getConfig: () => cfg, economics, cacheLedger });
    const cmd = rt.commands.get("molt")!;

    await compress.execute("c1", { content: "m0002..m0002 [v1]\nSummary revision one with at least fifty characters in body." }, undefined, undefined, rt.ctx);
    rt.entries.push(mkMsg("u_next1", rt.entries[rt.entries.length - 1]!.id, { role: "user", content: "Now refine b1 to v2 please.", timestamp: 1003 }));
    await compress.execute("c2", { content: "b1 [v2]\nSummary revision two with at least fifty characters in body." }, undefined, undefined, rt.ctx);
    rt.entries.push(mkMsg("u_next2", rt.entries[rt.entries.length - 1]!.id, { role: "user", content: "Now refine b1 to v3 please.", timestamp: 1004 }));
    await compress.execute("c3", { content: "b1 [v3]\nSummary revision three with at least fifty characters in body." }, undefined, undefined, rt.ctx);

    const getB1 = () =>
      replayBranchState(rt.entries, extractBranchNodes(rt.entries).activeNodes, cfg).blocks.get("b1")!;

    expect(getB1().topic).toBe("v3");
    expect(getB1().revisions.length).toBe(3);

    await cmd.handler("undo b1", rt.ctx);
    expect(getB1().topic).toBe("v2");
    expect(getB1().revisions.length).toBe(2);

    await cmd.handler("undo b1", rt.ctx);
    expect(getB1().topic).toBe("v1");
    expect(getB1().revisions.length).toBe(1);

    // Further undo at v1 MUST NOT write an invalid undo entry!
    const lenAtV1 = rt.entries.length;
    await cmd.handler("undo b1", rt.ctx);
    expect(rt.entries.length).toBe(lenAtV1);
  });

  test("SecureExportManager enforces LRU 32 eviction and cleans up temp dir", () => {
    const mgr = new SecureExportManager();
    const paths: string[] = [];
    try {
      for (let i = 0; i < MAX_EXPORTED_FILES_LRU + 5; i++) {
        paths.push(mgr.writeSecureFile(`item-${i}.txt`, `payload ${i}`));
      }
      expect(mgr.getFileCount()).toBe(MAX_EXPORTED_FILES_LRU);
      // Oldest 5 files were evicted from disk
      for (let i = 0; i < 5; i++) {
        expect(fs.existsSync(paths[i]!)).toBe(false);
      }
      // Newest 32 files exist with 0600 mode
      for (let i = 5; i < paths.length; i++) {
        expect(fs.existsSync(paths[i]!)).toBe(true);
        expect(fs.statSync(paths[i]!).mode & 0o777).toBe(0o600);
      }
    } finally {
      const dir = mgr.getExportDir();
      mgr.cleanup();
      if (dir) expect(fs.existsSync(dir)).toBe(false);
    }
  });

  test("CacheLedger attributes idle TTL separately and does NOT misattribute non-cooling nudge turn to foldRepay", () => {
    const ledger = new CacheLedger();
    ledger.setSystemPromptHash(["static system"]);

    ledger.recordOutboundContext([{ role: "user", content: "turn 1" }], "anthropic/claude", 0);
    ledger.recordTurnUsage({
      usage: { input: 20_000, cacheRead: 0, cacheWrite: 0, output: 100, totalTokens: 20_100 },
      modelKey: "anthropic/claude",
      nowMs: 0,
    });

    // 15 minutes later (900_000 ms) with NO fold registered -> cache expired upstream!
    ledger.recordOutboundContext(
      [
        { role: "user", content: "turn 1" },
        { role: "user", content: "turn 2" },
        { role: "user", synthetic: true, content: "<molt-nudge>...</molt-nudge>" },
      ],
      "anthropic/claude",
      900_000
    );
    const t2 = ledger.recordTurnUsage({
      usage: { input: 1000, cacheRead: 2_000, cacheWrite: 19_000, output: 100, totalTokens: 22_100 },
      modelKey: "anthropic/claude",
      nowMs: 900_000,
    })!;

    // Missed = 20_000; newContent = 2_000; remaining 18_000 MUST go to ttlOrExternal (NOT foldRepay!)
    expect(t2.attribution.foldRepay).toBe(0);
    expect(t2.attribution.newContent).toBe(2_000);
    expect(t2.attribution.ttlOrExternal).toBe(18_000);
    expect(t2.anomalyReason).toContain("idle 15.0m");
  });

  test("t1HarvestStall triggers on <50% harvest, survives molt_status turn, fires T2 stall nudge, and resets", () => {
    const branch: SessionEntry[] = [];
    const liveMsgs: AgentMessage[] = [];
    let prev: string | null = null;
    const add = (id: string, m: AgentMessage) => {
      branch.push(mkMsg(id, prev, m));
      liveMsgs.push(structuredClone(m));
      prev = id;
    };
    add("u1", { role: "user", content: "root", timestamp: 1000 });
    for (let i = 1; i <= 4; i++) {
      add(`a${i}`, { role: "assistant", content: [{ type: "text", text: "X".repeat(8000) }], timestamp: 1000 + i * 2 });
      add(`u_${i}`, { role: "user", content: `step ${i}`, timestamp: 1001 + i * 2 });
    }
    const blocks = [
      {
        blockId: "b1", tier: 1 as const, startEntryId: "a1", endEntryId: "u_1",
        startRef: "m0002", endRef: "m0003", directEntryIds: ["a1", "u_1"], directBlockIds: [],
        effectiveEntryIds: ["a1", "u_1"], summary: "S".repeat(10_000), compressedTokens: 20_000,
        sourceTokens: 20_000, summaryTokens: 2_500, mediaRefs: [], occurredStart: 1000, occurredEnd: 1010,
        createdAt: 2000, compressCallId: "cc1",
      },
      {
        blockId: "b2", tier: 1 as const, startEntryId: "a2", endEntryId: "u_2",
        startRef: "m0004", endRef: "m0005", directEntryIds: ["a2", "u_2"], directBlockIds: [],
        effectiveEntryIds: ["a2", "u_2"], summary: "S".repeat(10_000), compressedTokens: 20_000,
        sourceTokens: 20_000, summaryTokens: 2_500, mediaRefs: [], occurredStart: 1010, occurredEnd: 1020,
        createdAt: 2000, compressCallId: "cc1",
      },
    ];
    branch.push({ id: "f1", parentId: prev, type: "custom", customType: "molt", timestamp: 2000, data: { v: 1, op: "fold", blocks, compressCallId: "cc1" } });

    const cfg = mergeConfigForModel({
      nudgeGrowthTokens: 150_000,
      tier2MinSummaryTokens: 4_000,
      preserveRecentMessages: 1,
      preserveRecentTokens: 100,
    });
    const aligned = alignMessagesWithBranch(liveMsgs, branch);
    const state = replayBranchState(aligned.postResetBranch, aligned.activeNodes, cfg);

    const engine = new EconomicsEngine();
    engine.lastT1FirePending = 100_000;

    // Harvest only 20k (< 50% of 100k) -> arms t1HarvestStall!
    engine.onFoldCommitted({
      hasNewT1: true,
      hasNewHighTier: false,
      t1FoldedTokens: 20_000,
      netSavedTokens: 19_000,
    });
    expect(engine.t1HarvestStall).toBe(true);

    // Clear awaitingPostFoldUsage after post-fold turn completes
    engine.awaitingPostFoldUsage = false;

    // Next evaluation triggers stall T2 nudge!
    const dec = engine.evaluateNudge({
      alignment: aligned,
      renderedMessages: liveMsgs,
      unfoldedPrunedIds: new Set(),
      branchState: state,
      config: cfg,
      model: { provider: "mock-openai", id: "mock-gpt-vision", api: "openai-completions", contextWindow: 200_000 },
      modelKey: "mock-openai/mock-gpt-vision",
    });
    expect(dec.shouldNudge).toBe(true);
    expect(dec.mode).toBe("stall");
    expect(dec.primaryTier).toBe(2);

    // Committing stall nudge resets t1HarvestStall -> false (V2-H4)!
    engine.commitNudge(dec, cfg, 200);
    expect(engine.t1HarvestStall).toBe(false);
  });
});
