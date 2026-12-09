import { describe, expect, test } from "bun:test";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { formatStatusBarText } from "../../src/commands.ts";
import { DEFAULT_CONFIG } from "../../src/config.ts";
import { EconomicsEngine } from "../../src/economics.ts";
import {
  EmergencyPauseGuard,
  hasHumanUserSinceLastAssistant,
  isMoltManagementToolTurn,
} from "../../src/emergency-pause.ts";
import moltExtension from "../../src/index.ts";
import { formatMoltStatusReport } from "../../src/tools/status.ts";
import type {
  AgentMessage,
  ExtensionAPI,
  ExtensionContext,
  ReplayedBranchState,
  SessionEntry,
} from "../../src/types.ts";

function makeAssistant(
  stopReason: string,
  toolNames: string[] = []
): AgentMessage {
  return {
    role: "assistant",
    stopReason,
    content:
      toolNames.length > 0
        ? toolNames.map((name, i) => ({
            type: "toolCall" as const,
            id: `tc_${i}`,
            name,
            arguments: {},
          }))
        : [{ type: "text" as const, text: "ok" }],
  };
}

function makeBranchState(enabled = true): ReplayedBranchState {
  return {
    enabled,
    blocks: new Map(),
    activeBlocks: [],
    activeBlocksSig: "",
    consumedCompressCallIds: new Set(),
    nextBlockSeq: 1,
    totalAssistantTurns: 2,
  };
}

describe("EmergencyPauseGuard (95% notify + pause, manual recovery, no host auto-compaction)", () => {
  test("hasHumanUserSinceLastAssistant distinguishes human prompts from tool loops and goal-continuation", () => {
    expect(
      hasHumanUserSinceLastAssistant([{ role: "user", content: "Hello" }])
    ).toBe(true);

    // Unattended toolResult continuation
    expect(
      hasHumanUserSinceLastAssistant([
        { role: "user", content: "Read a" },
        makeAssistant("toolUse", ["read"]),
        { role: "toolResult", toolCallId: "tc_0", toolName: "read", content: "data" },
      ])
    ).toBe(false);

    // Unattended goal-continuation custom message
    expect(
      hasHumanUserSinceLastAssistant([
        { role: "user", content: "Work on goal" },
        makeAssistant("stop"),
        {
          role: "custom",
          customType: "goal-continuation",
          attribution: "agent",
          content: "Continue working toward the goal",
        },
      ])
    ).toBe(false);

    // Human prompt followed by synthetic memory notice
    expect(
      hasHumanUserSinceLastAssistant([
        { role: "user", content: "Old" },
        makeAssistant("stop"),
        { role: "user", content: "Please compress" },
        {
          role: "custom",
          customType: "memory-notice",
          attribution: "agent",
          content: "memory loaded",
        },
      ])
    ).toBe(true);

    // Human prompt arriving right after a synthetic aborted assistant
    expect(
      hasHumanUserSinceLastAssistant([
        { role: "user", content: "Read a" },
        makeAssistant("toolUse", ["read"]),
        { role: "toolResult", toolCallId: "tc_0", toolName: "read", content: "data" },
        makeAssistant("aborted"),
        { role: "user", content: "Call compress now" },
      ])
    ).toBe(true);
  });

  test("isMoltManagementToolTurn matches only molt_status/compress tool turns", () => {
    expect(isMoltManagementToolTurn(makeAssistant("toolUse", ["molt_status"]))).toBe(
      true
    );
    expect(isMoltManagementToolTurn(makeAssistant("toolUse", ["compress"]))).toBe(
      true
    );
    expect(
      isMoltManagementToolTurn(makeAssistant("toolUse", ["molt_status", "compress"]))
    ).toBe(true);
    expect(
      isMoltManagementToolTurn(makeAssistant("toolUse", ["molt_status", "read"]))
    ).toBe(false);
    expect(isMoltManagementToolTurn(makeAssistant("stop"))).toBe(false);
  });

  test("turn_end triggers pause + one-shot toast at >= 95%, ignores synthetic abort, and clears below 95%", () => {
    const guard = new EmergencyPauseGuard();

    // Below 95% -> no pause
    expect(
      guard.evaluateTurnEnd({
        message: makeAssistant("toolUse", ["read"]),
        promptTokens: 18_800,
        contextWindow: 20_000,
        thresholdPct: 0.95,
        awaitingPostFoldUsage: false,
        turnSeq: 1,
      })
    ).toEqual({ shouldAbort: false, notification: null });
    expect(guard.isPaused()).toBe(false);

    // Crosses 95% -> triggers pause + warning notification
    const hit = guard.evaluateTurnEnd({
      message: makeAssistant("toolUse", ["read"]),
      promptTokens: 19_200,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 2,
    });
    expect(hit.shouldAbort).toBe(true);
    expect(hit.notification).toContain("96.0%");
    expect(hit.notification).toContain("Session paused");
    expect(guard.isPaused()).toBe(true);
    expect(guard.formatStatusBarBadge()).toBe("⚠ 96% paused");

    // Synthetic aborted turn_end right after our abort -> keeps pause, no duplicate toast
    const afterAbort = guard.evaluateTurnEnd({
      message: makeAssistant("aborted"),
      promptTokens: 0,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 3,
    });
    expect(afterAbort).toEqual({ shouldAbort: false, notification: null });
    expect(guard.isPaused()).toBe(true);

    // Next manual turn drops below 95% -> clears pause completely
    const recovered = guard.evaluateTurnEnd({
      message: makeAssistant("stop"),
      promptTokens: 12_000,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 4,
    });
    expect(recovered).toEqual({ shouldAbort: false, notification: null });
    expect(guard.isPaused()).toBe(false);
    expect(guard.formatStatusBarBadge()).toBeNull();
  });

  test("context backstop never falsely pauses before real >= 95% usage, and blocks unattended goal-continuation while paused", () => {
    const guard = new EmergencyPauseGuard();

    // Not paused yet -> context never aborts unattended toolResult on heuristics alone
    expect(
      guard.evaluateContext({
        messages: [
          { role: "user", content: "Read" },
          makeAssistant("toolUse", ["read"]),
          { role: "toolResult", toolCallId: "tc_0", toolName: "read", content: "huge" },
        ],
        awaitingPostFoldUsage: false,
      })
    ).toEqual({ shouldAbort: false, notification: null });

    // Real upstream usage hits >= 95% in turn_end -> activates pause
    const hit = guard.evaluateTurnEnd({
      message: makeAssistant("stop"),
      promptTokens: 19_600,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 2,
    });
    expect(hit.shouldAbort).toBe(true);
    expect(hit.notification).toContain("98.0%");
    expect(guard.isPaused()).toBe(true);

    // Subsequent unattended goal-continuation while already paused -> blocked before LLM call without duplicate toast
    const goalBlocked = guard.evaluateContext({
      messages: [
        { role: "user", content: "Read" },
        makeAssistant("stop"),
        {
          role: "custom",
          customType: "goal-continuation",
          attribution: "agent",
          content: "Continue goal",
        },
      ],
      awaitingPostFoldUsage: false,
    });
    expect(goalBlocked).toEqual({ shouldAbort: true, notification: null });

    // Subsequent racing toolResult while already paused -> blocked before LLM call without duplicate toast
    const toolRaceBlocked = guard.evaluateContext({
      messages: [
        { role: "user", content: "Read" },
        makeAssistant("toolUse", ["read"]),
        { role: "toolResult", toolCallId: "tc_0", toolName: "read", content: "data" },
      ],
      awaitingPostFoldUsage: false,
    });
    expect(toolRaceBlocked).toEqual({ shouldAbort: true, notification: null });
  });

  test("manual rescue grants 1 molt_status/compress grace turn, exempts committed fold, and re-pauses non-molt loops", () => {
    const guard = new EmergencyPauseGuard();

    // Pause at 96%
    guard.evaluateTurnEnd({
      message: makeAssistant("stop"),
      promptTokens: 19_200,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 1,
    });
    expect(guard.isPaused()).toBe(true);

    // Human manually asks to inspect and compress -> context allows Turn 1
    expect(
      guard.evaluateContext({
        messages: [
          { role: "user", content: "Old" },
          makeAssistant("stop"),
          { role: "user", content: "Check status then compress" },
        ],
        awaitingPostFoldUsage: false,
      })
    ).toEqual({ shouldAbort: false, notification: null });

    // Turn 1 calls molt_status -> granted 1 grace turn
    expect(
      guard.evaluateTurnEnd({
        message: makeAssistant("toolUse", ["molt_status"]),
        promptTokens: 19_300,
        contextWindow: 20_000,
        thresholdPct: 0.95,
        awaitingPostFoldUsage: false,
        turnSeq: 2,
      })
    ).toEqual({ shouldAbort: false, notification: null });

    // Turn 2 context (after molt_status toolResult) is allowed once
    expect(
      guard.evaluateContext({
        messages: [
          { role: "user", content: "Check status then compress" },
          makeAssistant("toolUse", ["molt_status"]),
          { role: "toolResult", toolCallId: "tc_0", toolName: "molt_status", content: "status" },
        ],
        awaitingPostFoldUsage: false,
      })
    ).toEqual({ shouldAbort: false, notification: null });

    // Turn 2 calls compress and commits fold -> awaitingPostFoldUsage=true exempts turn_end & Turn 3 context!
    expect(
      guard.evaluateTurnEnd({
        message: makeAssistant("toolUse", ["compress"]),
        promptTokens: 19_400,
        contextWindow: 20_000,
        thresholdPct: 0.95,
        awaitingPostFoldUsage: true,
        turnSeq: 3,
      })
    ).toEqual({ shouldAbort: false, notification: null });
    expect(
      guard.evaluateContext({
        messages: [
          { role: "user", content: "Check status then compress" },
          makeAssistant("toolUse", ["compress"]),
          { role: "toolResult", toolCallId: "tc_0", toolName: "compress", content: "folded b1" },
        ],
        awaitingPostFoldUsage: true,
      })
    ).toEqual({ shouldAbort: false, notification: null });

    // Turn 3 comes back at 50% -> clears pause!
    expect(
      guard.evaluateTurnEnd({
        message: makeAssistant("stop"),
        promptTokens: 10_000,
        contextWindow: 20_000,
        thresholdPct: 0.95,
        awaitingPostFoldUsage: false,
        turnSeq: 4,
      })
    ).toEqual({ shouldAbort: false, notification: null });
    expect(guard.isPaused()).toBe(false);

    // Re-pause and test a manual turn that runs a non-molt tool (bash) -> immediately re-paused!
    guard.evaluateTurnEnd({
      message: makeAssistant("stop"),
      promptTokens: 19_500,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 5,
    });
    guard.evaluateContext({
      messages: [makeAssistant("stop"), { role: "user", content: "Run bash anyway" }],
      awaitingPostFoldUsage: false,
    });
    const rePaused = guard.evaluateTurnEnd({
      message: makeAssistant("toolUse", ["bash"]),
      promptTokens: 19_600,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 6,
    });
    expect(rePaused.shouldAbort).toBe(true);
    expect(rePaused.notification).toContain("98.0%");
  });

  test("status bar badge, /molt status zero-% line, and extension lifecycle/auto-compaction veto", () => {
    const guard = new EmergencyPauseGuard();
    guard.evaluateTurnEnd({
      message: makeAssistant("stop"),
      promptTokens: 19_300,
      contextWindow: 20_000,
      thresholdPct: 0.95,
      awaitingPostFoldUsage: false,
      turnSeq: 1,
    });

    const styled = formatStatusBarText(
      makeBranchState(true),
      {
        sessionManager: { getBranch: () => [], getLeafId: () => null },
        ui: { theme: { fg: (color, text) => `[${color}]${text}` } },
      },
      new CacheLedger(),
      guard
    );
    expect(styled).toBe("[warning]molt: ready ⚠ 97% paused");

    // Disabled branch hides pause badge
    const disabledStyled = formatStatusBarText(
      makeBranchState(false),
      {
        sessionManager: { getBranch: () => [], getLeafId: () => null },
        ui: { theme: { fg: (color, text) => `[${color}]${text}` } },
      },
      new CacheLedger(),
      guard
    );
    expect(disabledStyled).toBe("[dim]molt: off");

    // Human /molt status shows Emergency Pause: ACTIVE with zero %; model molt_status hides it
    const entries: SessionEntry[] = [
      { id: "e1", parentId: null, type: "message", message: { role: "user", content: "hi" } },
    ];
    const statusCtx: ExtensionContext = {
      sessionManager: { getBranch: () => entries, getLeafId: () => "e1" },
      model: { provider: "mock", id: "m1", contextWindow: 20_000 },
    };
    const humanReport = formatMoltStatusReport({
      ctx: statusCtx,
      config: DEFAULT_CONFIG,
      economics: new EconomicsEngine(),
      emergencyPause: guard,
      scope: "all",
      includeNudgeGate: true,
    });
    expect(humanReport).toContain("Emergency Pause: ACTIVE");
    expect(humanReport).not.toContain("%");

    const modelReport = formatMoltStatusReport({
      ctx: statusCtx,
      config: DEFAULT_CONFIG,
      economics: new EconomicsEngine(),
      emergencyPause: guard,
      scope: "all",
      includeNudgeGate: false,
    });
    expect(modelReport).not.toContain("Emergency Pause");

    // Wire full moltExtension and verify:
    // 1. turn_end at >= 95% calls ctx.abort() and notifies
    // 2. session_before_compact STILL cancels inAutoCompaction (no host built-in compaction!)
    // 3. session_compact resets pause status
    const handlers = new Map<string, Array<(e: Record<string, unknown>, c: ExtensionContext) => unknown>>();
    const pi: ExtensionAPI = {
      typebox: {
        Type: {
          Object: (p) => p,
          String: () => ({}),
          Number: () => ({}),
          Boolean: () => ({}),
          Optional: (s) => s,
        },
      },
      on(event, handler) {
        const list = handlers.get(event) ?? [];
        list.push(handler);
        handlers.set(event, list);
      },
      registerTool() {},
      registerCommand() {},
      appendEntry() {},
    };
    moltExtension(pi);

    let abortCalls = 0;
    const notifications: Array<{ msg: string; level?: string }> = [];
    const statuses: string[] = [];
    const ctx: ExtensionContext = {
      sessionManager: { getBranch: () => entries, getLeafId: () => "e1" },
      model: { provider: "mock", id: "m1", contextWindow: 20_000 },
      abort: () => {
        abortCalls += 1;
      },
      ui: {
        notify: (msg, level) => notifications.push({ msg, level }),
        setStatus: (_key, text) => {
          if (text) statuses.push(text);
        },
      },
    };

    const emit = (event: string, payload: Record<string, unknown>) => {
      let last: unknown;
      for (const h of handlers.get(event) ?? []) {
        last = h(payload, ctx);
      }
      return last;
    };

    emit("turn_end", {
      message: {
        role: "assistant",
        stopReason: "toolUse",
        content: [{ type: "toolCall", id: "c1", name: "read", arguments: {} }],
        usage: { input: 19_200, output: 20, cacheRead: 0, cacheWrite: 0, totalTokens: 19_220 },
      },
    });
    expect(abortCalls).toBe(1);
    expect(notifications.length).toBe(1);
    expect(notifications[0]!.level).toBe("warning");
    expect(notifications[0]!.msg).toContain("96.0%");
    expect(statuses.at(-1)).toContain("⚠ 96% paused");

    // Host auto-compaction is STILL cancelled even when paused at 96%!
    emit("auto_compaction_start", { action: "compact" });
    expect(emit("session_before_compact", {})).toEqual({ cancel: true });
    emit("auto_compaction_end", {});

    // Manual /compact is allowed and resets pause badge
    expect(emit("session_before_compact", {})).toBeUndefined();
    emit("session_compact", {});
    expect(statuses.at(-1)).toBe("molt: ready");
  });
});
