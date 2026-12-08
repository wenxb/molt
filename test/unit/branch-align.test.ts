import { describe, expect, test } from "bun:test";
import {
  alignMessagesWithBranch,
  computeMessageFingerprint,
  extractBranchNodes,
} from "../../src/branch-align.ts";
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
});
