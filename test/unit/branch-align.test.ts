import { describe, expect, test } from "bun:test";
import {
  alignMessagesWithBranch,
  computeMessageFingerprint,
  extractBranchNodes,
} from "../../src/branch-align.ts";
import { DEFAULT_CONFIG } from "../../src/config.ts";
import { buildFoldedView } from "../../src/fold-view.ts";
import { replayBranchState } from "../../src/state.ts";
import type { AgentMessage, SessionEntry } from "../../src/types.ts";

function msgEntry(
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

describe("branch-align.ts", () => {
  test("symmetrically skips excludeFromContext, empty custom_message, hidden customTypes, and rewind-report-suppressed branch_summary", () => {
    const branch: SessionEntry[] = [
      msgEntry("e1", null, { role: "user", content: "hello", timestamp: 1000 }),
      {
        id: "e2",
        parentId: "e1",
        type: "custom_message",
        customType: "prewalk-plan",
        content: "hidden plan",
        timestamp: 1001,
      },
      {
        id: "e3",
        parentId: "e2",
        type: "custom_message",
        customType: "notice",
        content: "   ", // empty custom_message (!qA)
        timestamp: 1002,
      },
      msgEntry("e4", "e3", {
        role: "custom",
        customType: "molt-command-output",
        content: "excluded output",
        excludeFromContext: true,
        timestamp: 1003,
      }),
      {
        id: "e5",
        parentId: "e4",
        type: "branch_summary",
        summary: "old branch summary suppressed",
        timestamp: 1004,
      },
      {
        id: "e6",
        parentId: "e5",
        type: "custom_message",
        customType: "rewind-report",
        content: "Rewound cleanly",
        timestamp: 1005,
      },
      msgEntry("e7", "e6", {
        role: "assistant",
        content: [{ type: "text", text: "hi back" }],
        timestamp: 1006,
      }),
    ];

    const { allNodes } = extractBranchNodes(branch);
    // Only e1 (user), e6 (rewind-report), e7 (assistant) produce messages
    expect(allNodes.map((n) => [n.entryId, n.ref])).toEqual([
      ["e1", "m0001"],
      ["e6", "m0002"],
      ["e7", "m0003"],
    ]);

    // Symmetrical skip on event.messages when excludeFromContext: true is still in agent.state.messages
    const eventMsgs: AgentMessage[] = [
      { role: "user", content: "hello", timestamp: 1000 },
      {
        role: "custom",
        customType: "molt-command-output",
        content: "excluded output",
        excludeFromContext: true,
        timestamp: 1003,
      },
      {
        role: "custom",
        customType: "rewind-report",
        content: "Rewound cleanly",
        timestamp: 1005,
      },
      {
        role: "assistant",
        content: [{ type: "text", text: "hi back" }],
        timestamp: 1006,
      },
    ];

    const aligned = alignMessagesWithBranch(eventMsgs, branch);
    expect(aligned.isLiveSteering).toBe(false);
    expect(aligned.slots.map((s) => [s.kind, s.entryId, s.ref])).toEqual([
      ["matched", "e1", "m0001"],
      ["excluded", undefined, undefined],
      ["matched", "e6", "m0002"],
      ["matched", "e7", "m0003"],
    ]);
  });

  test("toolResult fingerprint tr:${toolCallId}:${timestamp} is 100% immune to supersedeReads content mutation", () => {
    const orig: AgentMessage = {
      role: "toolResult",
      toolCallId: "call_read_1",
      toolName: "read",
      timestamp: 5000,
      content: [{ type: "text", text: "file contents line 1..500" }],
    };
    const pruned: AgentMessage = {
      role: "toolResult",
      toolCallId: "call_read_1",
      toolName: "read",
      timestamp: 5000,
      prunedAt: 9999,
      content: [{ type: "text", text: "[Superseded by a newer read of this file]" }],
    };

    expect(computeMessageFingerprint(orig)).toBe("tr:call_read_1:5000");
    expect(computeMessageFingerprint(pruned)).toBe("tr:call_read_1:5000");
  });

  test("forward-tolerant alignment skips aborted/error assistant nodes stripped by jp()", () => {
    const branch: SessionEntry[] = [
      msgEntry("e1", null, { role: "user", content: "run task", timestamp: 1000 }),
      msgEntry("e2", "e1", {
        role: "assistant",
        stopReason: "aborted",
        content: [{ type: "text", text: "partial interrupted text" }],
        timestamp: 1010,
      }),
      msgEntry("e3", "e2", { role: "user", content: "retry please", timestamp: 1020 }),
      msgEntry("e4", "e3", {
        role: "assistant",
        stopReason: "stop",
        content: [{ type: "text", text: "completed!" }],
        timestamp: 1030,
      }),
    ];

    // On --resume, jp() stripped e2 (aborted) from event.messages
    const eventMsgs: AgentMessage[] = [
      { role: "user", content: "run task", timestamp: 1000 },
      { role: "user", content: "retry please", timestamp: 1020 },
      {
        role: "assistant",
        stopReason: "stop",
        content: [{ type: "text", text: "completed!" }],
        timestamp: 1030,
      },
    ];

    const aligned = alignMessagesWithBranch(eventMsgs, branch);
    expect(aligned.isLiveSteering).toBe(false);
    expect(aligned.slots.map((s) => [s.entryId, s.ref])).toEqual([
      ["e1", "m0001"],
      ["e3", "m0003"],
      ["e4", "m0004"],
    ]);
  });

  test("detects isolated Live Steering subarray without length assumption (even 1-to-1)", () => {
    const branch: SessionEntry[] = [
      msgEntry("e1", null, { role: "user", content: "initial prompt", timestamp: 1000 }),
    ];

    // Live steering passes a 1-element array containing ONLY the new steering message!
    const steeringEventMsgs: AgentMessage[] = [
      { role: "user", content: "actually stop and do X instead", timestamp: 2000 },
    ];

    const aligned = alignMessagesWithBranch(steeringEventMsgs, branch);
    expect(aligned.isLiveSteering).toBe(true);
  });

  test("Turn 0 multiple unpersisted messages get stable monotonic mXXXX matching Turn 1 persisted refs", () => {
    // Turn 0: empty branch, event.messages has [excludedNotice, fileMention, user]
    const turn0Msgs: AgentMessage[] = [
      {
        role: "custom",
        customType: "prewalk-plan",
        content: "hidden",
        timestamp: 1000,
      },
      {
        role: "fileMention",
        files: ["src/app.ts"],
        content: "file mention",
        timestamp: 1001,
      },
      { role: "user", content: "fix the bug", timestamp: 1002 },
    ];

    const alignedT0 = alignMessagesWithBranch(turn0Msgs, []);
    expect(alignedT0.isLiveSteering).toBe(false);
    expect(alignedT0.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["excluded", undefined],
      ["unpersisted", "m0001"],
      ["unpersisted", "m0002"],
    ]);

    // Turn 1: messages persisted to branch
    const branchT1: SessionEntry[] = [
      {
        id: "c1",
        parentId: null,
        type: "custom_message",
        customType: "prewalk-plan",
        content: "hidden",
        timestamp: 1000,
      },
      msgEntry("e1", "c1", turn0Msgs[1]!),
      msgEntry("e2", "e1", turn0Msgs[2]!),
    ];
    const alignedT1 = alignMessagesWithBranch(turn0Msgs, branchT1);
    expect(alignedT1.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["excluded", undefined],
      ["matched", "m0001"],
      ["matched", "m0002"],
    ]);
  });

  test("manual /compact keeps monotonic mXXXX and includes firstKeptEntryId (>= boundary)", () => {
    const branch: SessionEntry[] = [
      msgEntry("e1", null, { role: "user", content: "old 1", timestamp: 1000 }),
      msgEntry("e2", "e1", { role: "assistant", content: [{ type: "text", text: "old 2" }], timestamp: 1001 }),
      msgEntry("e3", "e2", { role: "user", content: "kept start", timestamp: 1002 }),
      msgEntry("e4", "e3", { role: "assistant", content: [{ type: "text", text: "kept reply" }], timestamp: 1003 }),
      {
        id: "cmp1",
        parentId: "e4",
        type: "compaction",
        firstKeptEntryId: "e3",
        summary: "compacted summary",
        timestamp: 1004,
      },
    ];

    const eventMsgs: AgentMessage[] = [
      { role: "compactionSummary", summary: "compacted summary", timestamp: 1004 },
      { role: "user", content: "kept start", timestamp: 1002 },
      { role: "assistant", content: [{ type: "text", text: "kept reply" }], timestamp: 1003 },
    ];

    const aligned = alignMessagesWithBranch(eventMsgs, branch);
    expect(aligned.isLiveSteering).toBe(false);
    expect(aligned.activeNodes.map((n) => [n.entryId, n.ref])).toEqual([
      ["e3", "m0003"],
      ["e4", "m0004"],
    ]);
    expect(aligned.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["syntheticHeader", undefined],
      ["matched", "m0003"],
      ["matched", "m0004"],
    ]);
  });

  test("unpersisted developer/agent injections (e.g. omp unexpected-stop-retry) never receive shifting mXXXX refs", () => {
    const u1: AgentMessage = { role: "user", content: "start task", timestamp: 1000 };
    const a1: AgentMessage = {
      role: "assistant",
      content: [{ type: "thinking", thinking: "[reasoning unavailable]", thinkingSignature: "reasoning_content" }],
      stopReason: "stop",
      timestamp: 1001,
    };
    const devRetry: AgentMessage = {
      role: "developer",
      attribution: "agent",
      content: [{ type: "text", text: "<system-injection>\nContinue with tool call.\n</system-injection>" }],
      timestamp: 1002,
    };

    // Turn A (L176): devRetry sits at the very tail right when unexpected-stop-retry fires.
    // Must NOT get a temp mXXXX ref even at the tail!
    const branchA: SessionEntry[] = [
      msgEntry("e1", null, u1),
      msgEntry("e2", "e1", a1),
    ];
    const msgsA = structuredClone([u1, a1, devRetry]);
    const alignedA = alignMessagesWithBranch(msgsA, branchA);
    expect(alignedA.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["matched", "m0001"],
      ["matched", "m0002"],
      ["unpersisted", undefined],
    ]);
    const stateA = replayBranchState(alignedA.postResetBranch, alignedA.activeNodes, DEFAULT_CONFIG);
    const viewA = buildFoldedView(msgsA, alignedA, stateA);
    expect(JSON.stringify(viewA.messages[2]!.content)).not.toContain("[m0003]");

    // Turn B (L179): a2 + tr2 persisted AFTER devRetry, so devRetry is now mid-history.
    // Plus a new unpersisted human prompt u2 at the tail!
    // devRetry MUST stay unstamped AND must NOT pollute u2's temp ref (must be m0005, not m0006!).
    const a2: AgentMessage = {
      role: "assistant",
      content: [{ type: "toolCall", id: "tc_after", name: "bash", arguments: { command: "ls" } }],
      stopReason: "toolUse",
      timestamp: 1003,
    };
    const tr2: AgentMessage = {
      role: "toolResult",
      toolCallId: "tc_after",
      toolName: "bash",
      content: [{ type: "text", text: "ok" }],
      timestamp: 1004,
    };
    const u2: AgentMessage = {
      role: "user",
      attribution: "user",
      content: "next question",
      timestamp: 1005,
    };
    const branchB: SessionEntry[] = [
      ...branchA,
      msgEntry("e3", "e2", a2),
      msgEntry("e4", "e3", tr2),
    ];
    const msgsB = structuredClone([u1, a1, devRetry, a2, tr2, u2]);
    const alignedB = alignMessagesWithBranch(msgsB, branchB);
    expect(alignedB.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["matched", "m0001"],
      ["matched", "m0002"],
      ["unpersisted", undefined],
      ["matched", "m0003"],
      ["matched", "m0004"],
      ["unpersisted", "m0005"],
    ]);
    const stateB = replayBranchState(alignedB.postResetBranch, alignedB.activeNodes, DEFAULT_CONFIG);
    const viewB = buildFoldedView(msgsB, alignedB, stateB);

    // Byte-for-byte identical prefix at devRetry between Turn A and Turn B!
    expect(JSON.stringify(viewB.messages[2])).toBe(JSON.stringify(viewA.messages[2]));
    // u2 gets exact m0005 matching its persisted ref on Turn C!
    expect(viewB.messages[5]!.content).toBe("[m0005] next question");

    // Turn C: u2 persisted as m0005 — both devRetry and u2 remain byte-identical!
    const branchC: SessionEntry[] = [...branchB, msgEntry("e5", "e4", u2)];
    const msgsC = structuredClone([u1, a1, devRetry, a2, tr2, u2]);
    const alignedC = alignMessagesWithBranch(msgsC, branchC);
    const stateC = replayBranchState(alignedC.postResetBranch, alignedC.activeNodes, DEFAULT_CONFIG);
    const viewC = buildFoldedView(msgsC, alignedC, stateC);
    expect(JSON.stringify(viewC.messages[2])).toBe(JSON.stringify(viewA.messages[2]));
    expect(JSON.stringify(viewC.messages[5])).toBe(JSON.stringify(viewB.messages[5]));
  });

  test("mid-history unpersisted user message never shifts across turns", () => {
    const u1: AgentMessage = { role: "user", content: "first", timestamp: 1000 };
    const ephemeralUser: AgentMessage = { role: "user", content: "injected mid-history", timestamp: 1001 };
    const a1: AgentMessage = { role: "assistant", content: [{ type: "text", text: "reply" }], timestamp: 1002 };
    const branch: SessionEntry[] = [
      msgEntry("e1", null, u1),
      msgEntry("e2", "e1", a1),
    ];
    const aligned = alignMessagesWithBranch([u1, ephemeralUser, a1], branch);
    expect(aligned.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["matched", "m0001"],
      ["unpersisted", undefined],
      ["matched", "m0002"],
    ]);
  });

  test("tail unpersisted async-result custom message & toolResult get exact Turn+1 refs (zero drift), while interrupted-thinking stays unstamped", () => {
    const u1: AgentMessage = { role: "user", content: "run bg job", timestamp: 1000 };
    const a1: AgentMessage = {
      role: "assistant",
      content: [{ type: "toolCall", id: "tc_bg", name: "bash", arguments: { command: "sleep 1" } }],
      stopReason: "toolUse",
      timestamp: 1001,
    };
    const tr1: AgentMessage = {
      role: "toolResult",
      toolCallId: "tc_bg",
      toolName: "bash",
      content: [{ type: "text", text: "[backgrounded]" }],
      timestamp: 1002,
    };
    const asyncRes: AgentMessage = {
      role: "custom",
      customType: "async-result",
      content: "<system-notice>\nBackground job done.\n</system-notice>",
      display: true,
      attribution: "agent",
      timestamp: 1003,
    };

    // Turn A: omp's async persistence queue (#Ai) has not persisted tr1 & asyncRes yet when emitContext runs
    const branchA: SessionEntry[] = [
      msgEntry("e1", null, u1),
      msgEntry("e2", "e1", a1),
    ];
    const msgsA = structuredClone([u1, a1, tr1, asyncRes]);
    const alignedA = alignMessagesWithBranch(msgsA, branchA);
    expect(alignedA.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["matched", "m0001"],
      ["matched", "m0002"],
      ["unpersisted", "m0003"],
      ["unpersisted", "m0004"],
    ]);
    const stateA = replayBranchState(alignedA.postResetBranch, alignedA.activeNodes, DEFAULT_CONFIG);
    const viewA = buildFoldedView(msgsA, alignedA, stateA);
    expect(viewA.messages[3]!.content).toBe("[m0004] <system-notice>\nBackground job done.\n</system-notice>");

    // Turn B: tr1 & asyncRes are now persisted as m0003 & m0004 -> 100% byte-identical!
    const branchB: SessionEntry[] = [
      ...branchA,
      msgEntry("e3", "e2", tr1),
      {
        id: "e4",
        parentId: "e3",
        type: "custom_message",
        customType: "async-result",
        content: asyncRes.content,
        display: true,
        attribution: "agent",
        timestamp: 1003,
      },
    ];
    const msgsB = structuredClone([u1, a1, tr1, asyncRes]);
    const alignedB = alignMessagesWithBranch(msgsB, branchB);
    expect(alignedB.slots.map((s) => [s.kind, s.ref])).toEqual([
      ["matched", "m0001"],
      ["matched", "m0002"],
      ["matched", "m0003"],
      ["matched", "m0004"],
    ]);
    const stateB = replayBranchState(alignedB.postResetBranch, alignedB.activeNodes, DEFAULT_CONFIG);
    const viewB = buildFoldedView(msgsB, alignedB, stateB);
    expect(JSON.stringify(viewB.messages[2])).toBe(JSON.stringify(viewA.messages[2]));
    expect(JSON.stringify(viewB.messages[3])).toBe(JSON.stringify(viewA.messages[3]));

    // Ephemeral `interrupted-thinking` custom message appended by omp without persisting stays unstamped!
    const interrupted: AgentMessage = {
      role: "custom",
      customType: "interrupted-thinking",
      content: "prior reasoning",
      display: false,
      attribution: "agent",
      timestamp: 1004,
    };
    const alignedC = alignMessagesWithBranch([u1, a1, tr1, asyncRes, interrupted], branchB);
    expect(alignedC.slots[4]?.kind).toBe("unpersisted");
    expect(alignedC.slots[4]?.ref).toBeUndefined();
  });
});
