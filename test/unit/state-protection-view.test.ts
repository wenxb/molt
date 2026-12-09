import { describe, expect, test } from "bun:test";
import { alignMessagesWithBranch, extractBranchNodes } from "../../src/branch-align.ts";
import { DEFAULT_CONFIG, mergeConfigForModel } from "../../src/config.ts";
import {
  assertValidToolPairing,
  buildFoldedView,
  mutateIntoFoldBlockInPlace,
} from "../../src/fold-view.ts";
import { stampMessageInPlace } from "../../src/stamping.ts";
import {
  MOLT_CUSTOM_TYPE,
  computeProtectionZone,
  computeT1CandidateRanges,
  getPureCompressCarrierCallId,
  replayBranchState,
  resolveSafeFoldRange,
} from "../../src/state.ts";
import type {
  AgentMessage,
  FoldBlockRecord,
  MoltEntryData,
  SessionEntry,
} from "../../src/types.ts";

function mkMsg(
  id: string,
  parentId: string | null,
  message: AgentMessage
): SessionEntry {
  return { id, parentId, type: "message", timestamp: message.timestamp ?? 1000, message };
}

function mkMolt(
  id: string,
  parentId: string | null,
  data: MoltEntryData
): SessionEntry {
  return { id, parentId, type: "custom", customType: MOLT_CUSTOM_TYPE, timestamp: 5000, data };
}

describe("state, protection matrix, stamping, fold-view", () => {
  test("event-sourcing replay handles fold+rewrite atomic entry, multi-step undo stack, versioned activeBlocksSig, and survivedTurns", () => {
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
      summary: "Initial summary v1 for auth module.",
      topic: "Auth v1",
      compressedTokens: 5000,
      sourceTokens: 5000,
      summaryTokens: 120,
      mediaRefs: ["https://example.com/v1"],
      occurredStart: 1001,
      occurredEnd: 1002,
      createdAt: 2000,
      compressCallId: "call_cmp_1",
    };

    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "start", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "work 1" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "next", timestamp: 1002 }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_cmp_1", name: "compress", arguments: { content: "..." } }],
        timestamp: 1003,
      }),
      mkMolt("f1", "e4", { v: 1, op: "fold", blocks: [b1], compressCallId: "call_cmp_1" }),
      mkMsg("e5", "f1", { role: "toolResult", toolCallId: "call_cmp_1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 }),
      // 3 qualifying assistant turns after f1 + 1 error assistant (must NOT count!) + 1 pure compress carrier (must NOT count!)
      mkMsg("e6", "e5", { role: "assistant", content: [{ type: "text", text: "turn 1" }], timestamp: 1005 }),
      mkMsg("e7", "e6", { role: "assistant", stopReason: "error", content: [{ type: "text", text: "err" }], timestamp: 1006 }),
      mkMsg("e8", "e7", { role: "assistant", content: [{ type: "text", text: "turn 2" }], timestamp: 1007 }),
      mkMsg("e9", "e8", {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_cmp_2", name: "compress", arguments: { content: "..." } }],
        timestamp: 1008,
      }),
      mkMolt("f2", "e9", {
        v: 1,
        op: "fold",
        blocks: [],
        rewrites: [
          {
            blockId: "b1",
            summary: "Rewritten summary v2 with extra details.",
            topic: "Auth v2",
            summaryTokens: 150,
            mediaRefs: ["https://example.com/v2"],
          },
        ],
        compressCallId: "call_cmp_2",
      }),
      mkMsg("e10", "f2", { role: "toolResult", toolCallId: "call_cmp_2", toolName: "compress", content: [{ type: "text", text: "[Rewritten b1]" }], timestamp: 1009 }),
      mkMsg("e11", "e10", { role: "assistant", content: [{ type: "text", text: "turn 3" }], timestamp: 1010 }),
    ];

    const cfg = mergeConfigForModel({ promotionThreshold: 3 });
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const sAfterRewrite = replayBranchState(postResetBranch, activeNodes, cfg);

    expect(sAfterRewrite.activeBlocksSig).toBe("b1@f2");
    expect(sAfterRewrite.consumedCompressCallIds.has("call_cmp_1")).toBe(true);
    expect(sAfterRewrite.consumedCompressCallIds.has("call_cmp_2")).toBe(true);

    const liveB1 = sAfterRewrite.blocks.get("b1")!;
    expect(liveB1.summary).toBe("Rewritten summary v2 with extra details.");
    expect(liveB1.topic).toBe("Auth v2");
    // Inherited mediaRefs union
    expect(liveB1.mediaRefs).toEqual(["https://example.com/v1", "https://example.com/v2"]);
    // survivedTurns = 3 (e6, e8, e11; skips e7 error and e9 pure compress carrier; NOT reset by rewrite f2!)
    expect(liveB1.survivedTurns).toBe(3);
    expect(liveB1.age).toBe("old");
    expect(liveB1.revisions.length).toBe(2);

    // Undo b1 -> restores v1 summary/topic/mediaRefs AND changes activeBlocksSig to b1@u1!
    const withUndo = [...branch, mkMolt("u1", "e11", { v: 1, op: "undo", blockId: "b1" })];
    const sAfterUndo = replayBranchState(withUndo, activeNodes, cfg);
    expect(sAfterUndo.activeBlocksSig).toBe("b1@u1");
    const restoredB1 = sAfterUndo.blocks.get("b1")!;
    expect(restoredB1.summary).toBe("Initial summary v1 for auth module.");
    expect(restoredB1.topic).toBe("Auth v1");
    expect(restoredB1.mediaRefs).toEqual(["https://example.com/v1"]);
    expect(restoredB1.revisions.length).toBe(1);

    // Retire b1 -> nextBlockSeq stays 2, consumedCompressCallIds STILL retains call_cmp_1 & call_cmp_2 (H1!)
    const withRetire = [
      ...withUndo,
      mkMolt("r1", "u1", { v: 1, op: "retire", blockIds: ["b1"], reason: "manual" }),
    ];
    const sAfterRetire = replayBranchState(withRetire, activeNodes, cfg);
    expect(sAfterRetire.activeBlocks.length).toBe(0);
    expect(sAfterRetire.nextBlockSeq).toBe(2);
    expect(sAfterRetire.consumedCompressCallIds.has("call_cmp_1")).toBe(true);
    expect(sAfterRetire.consumedCompressCallIds.has("call_cmp_2")).toBe(true);
  });

  test("8-dimensional protection: single-prompt long tool chain foldable (C3), protectedLatestTools ignores failed call (v2.1 §2), whole-group exemption (M6)", () => {
    const branch: SessionEntry[] = [];
    let prev: string | null = null;
    const push = (id: string, m: AgentMessage) => {
      branch.push(mkMsg(id, prev, m));
      prev = id;
    };

    // Single human prompt at m0001!
    push("u1", { role: "user", content: "Refactor entire repo autonomously", timestamp: 1000 });

    // Early valid todo_write snapshot (will be superseded by later valid todo_write)
    push("a_todo1", {
      role: "assistant",
      content: [{ type: "toolCall", id: "tc_todo_1", name: "todo_write", arguments: { items: ["step 1"] } }],
      timestamp: 1010,
    });
    push("r_todo1", {
      role: "toolResult",
      toolCallId: "tc_todo_1",
      toolName: "todo_write",
      content: [{ type: "text", text: "saved v1" }],
      timestamp: 1011,
    });

    // 6 read tool turns (exempt from preserveRecentMessages via neverPreserveRecentTools!)
    for (let i = 1; i <= 6; i++) {
      push(`a_r${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `tc_r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 1020 + i * 2,
      });
      push(`r_r${i}`, {
        role: "toolResult",
        toolCallId: `tc_r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "x".repeat(800) }],
        timestamp: 1021 + i * 2,
      });
    }

    // Second valid TODO_WRITE (case-insensitive!)
    push("a_todo2", {
      role: "assistant",
      content: [{ type: "toolCall", id: "tc_todo_2", name: "TODO_WRITE", arguments: { items: ["step 2"] } }],
      timestamp: 1100,
    });
    push("r_todo2", {
      role: "toolResult",
      toolCallId: "tc_todo_2",
      toolName: "TODO_WRITE",
      content: [{ type: "text", text: "saved v2" }],
      timestamp: 1101,
    });

    // Third todo_write FAILED (isError: true) -> MUST NOT revoke protection from a_todo2/r_todo2!
    push("a_todo3", {
      role: "assistant",
      content: [{ type: "toolCall", id: "tc_todo_3", name: "todo_write", arguments: {} }],
      timestamp: 1110,
    });
    push("r_todo3", {
      role: "toolResult",
      toolCallId: "tc_todo_3",
      toolName: "todo_write",
      isError: true,
      content: [{ type: "text", text: "validation error" }],
      timestamp: 1111,
    });

    // More read turns at tail
    for (let i = 7; i <= 10; i++) {
      push(`a_r${i}`, {
        role: "assistant",
        content: [{ type: "toolCall", id: `tc_r${i}`, name: "read", arguments: { path: `f${i}.ts` } }],
        timestamp: 1120 + i * 2,
      });
      push(`r_r${i}`, {
        role: "toolResult",
        toolCallId: `tc_r${i}`,
        toolName: "read",
        content: [{ type: "text", text: "y".repeat(400) }],
        timestamp: 1121 + i * 2,
      });
    }

    const cfg = mergeConfigForModel({
      preserveRecentMessages: 2,
      preserveRecentTokens: 200,
    });
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const state = replayBranchState(postResetBranch, activeNodes, cfg);
    const prot = computeProtectionZone(activeNodes, state, cfg, 200);

    // u1 (first & last human user) is protected, NOT everything after it (C3)!
    expect(prot.protectedEntryIds.has("u1")).toBe(true);
    // Old todo_write v1 is UNLOCKED (foldable!)
    expect(prot.protectedEntryIds.has("a_todo1")).toBe(false);
    expect(prot.protectedEntryIds.has("r_todo1")).toBe(false);
    // Latest VALID todo_write v2 stays PROTECTED despite later failed todo_write v3!
    expect(prot.protectedEntryIds.has("a_todo2")).toBe(true);
    expect(prot.protectedEntryIds.has("r_todo2")).toBe(true);
    // Early read turns are foldable (neverPreserveRecentTools whole-group exemption works!)
    expect(prot.protectedEntryIds.has("a_r1")).toBe(false);
    expect(prot.protectedEntryIds.has("r_r1")).toBe(false);
    // Trailing unreplied tool turn (a_r10, r_r10) is protected
    expect(prot.protectedEntryIds.has("a_r10")).toBe(true);
    expect(prot.protectedEntryIds.has("r_r10")).toBe(true);

    const candidates = computeT1CandidateRanges(
      activeNodes,
      state,
      prot.protectedEntryIds
    );
    expect(candidates.length).toBeGreaterThanOrEqual(1);
    expect(candidates[0]!.startEntryId).toBe("a_todo1");
  });

  test("resolveSafeFoldRange expands tool pairs & active blocks and contracts inward atomically", () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "hello", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "tc1", name: "read", arguments: { path: "a.ts" } }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "toolResult",
        toolCallId: "tc1",
        toolName: "read",
        content: [{ type: "text", text: "a" }],
        timestamp: 1002,
      }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "tc2", name: "read", arguments: { path: "b.ts" } }],
        timestamp: 1003,
      }),
      mkMsg("e5", "e4", {
        role: "toolResult",
        toolCallId: "tc2",
        toolName: "read",
        content: [{ type: "text", text: "b" }],
        timestamp: 1004,
      }),
    ];

    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const state = replayBranchState(postResetBranch, activeNodes, DEFAULT_CONFIG);
    const prot = new Set<string>(["e1"]);

    // Requesting e2..e3 (index 1..2) is valid; requesting just e2 (index 1) expands to include e3 (index 2)!
    const expanded = resolveSafeFoldRange(1, 1, activeNodes, state, prot);
    expect(expanded).toEqual({ ok: true, startIdx: 1, endIdx: 2 });

    // Explicitly targeting protected e1 -> rejected
    const hitProt = resolveSafeFoldRange(0, 2, activeNodes, state, prot);
    expect(hitProt.ok).toBe(false);

    // If e5 is protected and model asks e2..e4 (splitting tc2), outward expansion hits e5 -> inward contraction steps back past e4 to e2..e3!
    const protWithE5 = new Set<string>(["e1", "e5"]);
    const contracted = resolveSafeFoldRange(1, 3, activeNodes, state, protWithE5);
    expect(contracted).toEqual({ ok: true, startIdx: 1, endIdx: 2 });
  });

  test("stamping.ts is Inbound-Only idempotent, syncs richText/bodyRichText, keeps toolResult array, zero-touches assistant/bash/python/fileMention", () => {
    const userMsg: AgentMessage = {
      role: "user",
      content: "hello",
      richText: [{ type: "image" }, "hello"],
    };
    stampMessageInPlace(userMsg, "m0001");
    stampMessageInPlace(userMsg, "m0001"); // idempotent!
    expect(userMsg.content).toBe("[m0001] hello");
    expect(userMsg.richText![0]).toBe("[m0001] ");
    expect(userMsg.richText!.length).toBe(3);

    const customMsg: AgentMessage = {
      role: "custom",
      customType: "note",
      content: "note body",
      details: { bodyRichText: ["note body"] },
    };
    stampMessageInPlace(customMsg, "m0002");
    expect(customMsg.content).toBe("[m0002] note body");
    expect((customMsg.details!.bodyRichText as unknown[])[0]).toBe("[m0002] ");

    const trMsg: AgentMessage = {
      role: "toolResult",
      toolCallId: "tc1",
      content: [{ type: "image", mimeType: "image/png", data: "AA==" }],
    };
    stampMessageInPlace(trMsg, "m0003");
    expect(Array.isArray(trMsg.content)).toBe(true);
    expect((trMsg.content as Array<{ type: string; text?: string }>)[0]).toEqual({
      type: "text",
      text: "[m0003]",
    });

    // Zero-byte untouched roles
    const untouched: AgentMessage[] = [
      { role: "assistant", content: [{ type: "text", text: "reply" }] },
      { role: "bashExecution", command: "ls", output: "" },
      { role: "pythonExecution", command: "1+1", output: "2" },
      { role: "fileMention", files: ["a.ts"], content: "a.ts" },
    ];
    const snapshots = untouched.map((m) => JSON.stringify(m));
    untouched.forEach((m, i) => {
      expect(stampMessageInPlace(m, `m001${i}`)).toBe(false);
      expect(JSON.stringify(m)).toBe(snapshots[i]!);
    });
  });

  test("fold-view.ts preserves hidden ZYt Symbol in-place, elides pure carriers with tail guard, and passes I3 pairing check", () => {
    const ZYt = Symbol("agent.message.contextHistoryIndex");
    const anchor: AgentMessage & { [ZYt]?: number } = {
      role: "toolResult",
      toolCallId: "tc_old",
      content: [{ type: "text", text: "huge dump" }],
      timestamp: 1001,
      extraDirtyField: "must_be_deleted",
    };
    anchor[ZYt] = 1;

    const liveBlock = {
      blockId: "b1",
      tier: 1 as const,
      startEntryId: "e2",
      endEntryId: "e3",
      startRef: "m0002",
      endRef: "m0003",
      directEntryIds: ["e2", "e3"],
      directBlockIds: [],
      effectiveEntryIds: ["e2", "e3"],
      summary: "Concise summary",
      compressedTokens: 5000,
      sourceTokens: 5000,
      summaryTokens: 50,
      mediaRefs: [],
      occurredStart: Date.UTC(2026, 11, 8, 8, 0),
      occurredEnd: Date.UTC(2026, 11, 8, 8, 10),
      createdAt: 999_999,
      compressCallId: "call_c1",
      foldEntryId: "f1",
      foldBranchIndex: 3,
      currentRevisionEntryId: "f1",
      revisions: [],
      active: true,
      survivedTurns: 0,
      age: "young" as const,
    };

    const mutated = mutateIntoFoldBlockInPlace(anchor, liveBlock);
    expect(mutated).toBe(anchor); // exact same reference!
    expect((mutated as unknown as Record<symbol, unknown>)[ZYt]).toBe(1); // ZYt preserved!
    expect("extraDirtyField" in mutated).toBe(false);
    expect("toolCallId" in mutated).toBe(false);
    expect(mutated.timestamp).toBe(999_999); // fixed block.createdAt!
    expect(mutated.role).toBe("user");
    expect(mutated.synthetic).toBe(true);

    // Pure carrier whitelist (M2) rejects non-empty text or server tool blocks
    const consumed = new Set(["c1"]);
    expect(
      getPureCompressCarrierCallId(
        {
          role: "assistant",
          content: [
            { type: "thinking", thinking: "hmm" },
            { type: "text", text: "   " },
            { type: "toolCall", id: "c1", name: "compress", arguments: {} },
          ],
        },
        consumed
      )
    ).toBe("c1");
    expect(
      getPureCompressCarrierCallId(
        {
          role: "assistant",
          content: [
            { type: "anthropicServerTool", name: "web_search" },
            { type: "toolCall", id: "c1", name: "compress", arguments: {} },
          ],
        },
        consumed
      )
    ).toBeNull();

    // End-to-end buildFoldedView: folds e2..e3, elides pure carrier (e4, e5), preserves e1 & e6
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "goal", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "step1" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "step2", timestamp: 1002 }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_c1", name: "compress", arguments: { content: "..." } }],
        timestamp: 1003,
      }),
      mkMolt("f1", "e4", { v: 1, op: "fold", blocks: [liveBlock], compressCallId: "call_c1" }),
      mkMsg("e5", "f1", { role: "toolResult", toolCallId: "call_c1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 }),
      mkMsg("e6", "e5", { role: "user", content: "continue", timestamp: 1005 }),
    ];

    const liveMsgs: AgentMessage[] = [
      { role: "user", content: "goal", timestamp: 1000 },
      { role: "assistant", content: [{ type: "text", text: "step1" }], timestamp: 1001 },
      { role: "user", content: "step2", timestamp: 1002 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_c1", name: "compress", arguments: { content: "..." } }],
        timestamp: 1003,
      },
      { role: "toolResult", toolCallId: "call_c1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 },
      { role: "user", content: "continue", timestamp: 1005 },
    ];
    (liveMsgs[1] as unknown as Record<symbol, unknown>)[ZYt] = 1;

    const aligned = alignMessagesWithBranch(liveMsgs, branch);
    const state = replayBranchState(aligned.postResetBranch, aligned.activeNodes, DEFAULT_CONFIG);
    const view = buildFoldedView(liveMsgs, aligned, state);

    expect(view.foldedBlockIds).toEqual(["b1"]);
    expect(view.elidedCarrierCallIds).toEqual(["call_c1"]);
    expect(view.messages.length).toBe(3); // e1, FoldBlock(b1), e6
    expect((view.messages[1] as unknown as Record<symbol, unknown>)[ZYt]).toBe(1);
    expect(view.messages[0]!.content).toBe("[m0001] goal");
    expect(view.messages[2]!.content).toBe("[m0006] continue");
    expect(assertValidToolPairing(view.messages).valid).toBe(true);
  });

  test("fold-view.ts keeps healthy fold blocks when input already has host-originated orphan toolResult/toolCall, and isolates offending blocks surgically (Tier-1.5)", () => {
    const ZYt = Symbol("agent.message.contextHistoryIndex");

    const block1: FoldBlockRecord = {
      blockId: "b1",
      tier: 1,
      startEntryId: "e2",
      endEntryId: "e3",
      startRef: "m0002",
      endRef: "m0003",
      directEntryIds: ["e2", "e3"],
      directBlockIds: [],
      effectiveEntryIds: ["e2", "e3"],
      summary: "Summary b1",
      topic: "b1-topic",
      compressedTokens: 5000,
      sourceTokens: 5000,
      summaryTokens: 100,
      mediaRefs: [],
      occurredStart: 1001,
      occurredEnd: 1002,
      createdAt: 1004,
      compressCallId: "call_c1",
    };

    // Case 1: Pre-existing orphan toolResult (e.g. omp Wp() dropped a `retryRecovery`
    // error assistant `e7` while leaving its synthetic toolResult `e8`) MUST NOT
    // trigger fallback or unfold `b1`!
    const branchWithOrphan: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "goal", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "huge step 1" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "huge step 2", timestamp: 1002 }),
      mkMsg("e4", "e3", {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_c1", name: "compress", arguments: {} }],
        timestamp: 1003,
      }),
      mkMolt("f1", "e4", { v: 1, op: "fold", blocks: [block1], compressCallId: "call_c1" }),
      mkMsg("e5", "f1", { role: "toolResult", toolCallId: "call_c1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 }),
      mkMsg("e6", "e5", { role: "assistant", content: [{ type: "text", text: "continuing" }], timestamp: 1005 }),
      mkMsg("e7", "e6", {
        role: "assistant",
        stopReason: "error",
        retryRecovery: { kind: "auto-retry", status: "recovered" } as unknown as boolean,
        content: [{ type: "toolCall", id: "call_orphan_rr", name: "bash", arguments: {} }],
        timestamp: 1006,
      }),
      mkMsg("e8", "e7", {
        role: "toolResult",
        toolCallId: "call_orphan_rr",
        toolName: "bash",
        isError: true,
        content: [{ type: "text", text: "Tool call was not executed because stream ended with error" }],
        timestamp: 1007,
      }),
      mkMsg("e9", "e8", { role: "user", content: "keep going", timestamp: 1008 }),
    ];

    // Simulate omp Wp(): dropped e7 (retryRecovery), kept e8 (orphan toolResult)!
    const wpMessages: AgentMessage[] = [
      { role: "user", content: "goal", timestamp: 1000 },
      { role: "assistant", content: [{ type: "text", text: "huge step 1" }], timestamp: 1001 },
      { role: "user", content: "huge step 2", timestamp: 1002 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_c1", name: "compress", arguments: {} }],
        timestamp: 1003,
      },
      { role: "toolResult", toolCallId: "call_c1", toolName: "compress", content: [{ type: "text", text: "[Folded b1]" }], timestamp: 1004 },
      { role: "assistant", content: [{ type: "text", text: "continuing" }], timestamp: 1005 },
      {
        role: "toolResult",
        toolCallId: "call_orphan_rr",
        toolName: "bash",
        isError: true,
        content: [{ type: "text", text: "Tool call was not executed because stream ended with error" }],
        timestamp: 1007,
      },
      { role: "user", content: "keep going", timestamp: 1008 },
    ];
    (wpMessages[1] as unknown as Record<symbol, unknown>)[ZYt] = 1;

    const aligned1 = alignMessagesWithBranch(wpMessages, branchWithOrphan);
    const state1 = replayBranchState(aligned1.postResetBranch, aligned1.activeNodes, DEFAULT_CONFIG);
    const view1 = buildFoldedView(wpMessages, aligned1, state1);

    expect(view1.pairingFallbackTriggered).toBe(false);
    expect(view1.foldedBlockIds).toEqual(["b1"]);
    expect(view1.elidedCarrierCallIds).toEqual(["call_c1"]);
    expect(view1.messages.length).toBe(5); // e1, b1, e6, e8(orphan), e9
    expect((view1.messages[1] as unknown as Record<symbol, unknown>)[ZYt]).toBe(1);

    // Case 2: Pre-existing orphan toolResult with MISSING toolCallId (index shifts after folding)
    // and pre-existing unanswered toolCall also MUST NOT trigger fallback!
    const wpWithMissingId: AgentMessage[] = [
      { role: "user", content: "goal", timestamp: 1000 },
      { role: "assistant", content: [{ type: "text", text: "huge step 1" }], timestamp: 1001 },
      { role: "user", content: "huge step 2", timestamp: 1002 },
      { role: "toolResult", toolName: "bash", content: [{ type: "text", text: "missing id" }], timestamp: 1007 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_unanswered_tail", name: "read", arguments: {} }],
        timestamp: 1008,
      },
    ];
    const aligned2 = alignMessagesWithBranch(wpWithMissingId, branchWithOrphan);
    const view2 = buildFoldedView(wpWithMissingId, aligned2, state1);
    expect(view2.pairingFallbackTriggered).toBe(false);
    expect(view2.foldedBlockIds).toEqual(["b1"]);

    // Case 3: Tier-1.5 surgical per-block isolation — b1 is healthy while corrupted b2
    // splits a valid (toolCall, toolResult) pair (e6 assistant toolCall inside b2, e7 toolResult outside).
    // Only b2 must be unfolded; b1 MUST stay folded and b2's anchor ZYt must be restored!
    const badBlock2: FoldBlockRecord = {
      blockId: "b2",
      tier: 1,
      startEntryId: "e6",
      endEntryId: "e6",
      startRef: "m0004",
      endRef: "m0004",
      directEntryIds: ["e6"],
      directBlockIds: [],
      effectiveEntryIds: ["e6"],
      summary: "Bad split b2",
      topic: "bad-b2",
      compressedTokens: 1000,
      sourceTokens: 1000,
      summaryTokens: 100,
      mediaRefs: [],
      occurredStart: 1005,
      occurredEnd: 1005,
      createdAt: 1009,
      compressCallId: "call_c2",
    };
    const branchTwoBlocks: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "goal", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "text", text: "step 1" }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "user", content: "step 2", timestamp: 1002 }),
      mkMolt("f1", "e3", { v: 1, op: "fold", blocks: [block1], compressCallId: "call_c1" }),
      mkMsg("e6", "f1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_valid_split", name: "read", arguments: {} }],
        timestamp: 1005,
      }),
      mkMsg("e7", "e6", {
        role: "toolResult",
        toolCallId: "call_valid_split",
        toolName: "read",
        content: [{ type: "text", text: "file body" }],
        timestamp: 1006,
      }),
      mkMolt("f2", "e7", { v: 1, op: "fold", blocks: [badBlock2], compressCallId: "call_c2" }),
      mkMsg("e8", "f2", { role: "user", content: "done", timestamp: 1010 }),
    ];
    const msgsTwoBlocks: AgentMessage[] = [
      { role: "user", content: "goal", timestamp: 1000 },
      { role: "assistant", content: [{ type: "text", text: "step 1" }], timestamp: 1001 },
      { role: "user", content: "step 2", timestamp: 1002 },
      {
        role: "assistant",
        content: [{ type: "toolCall", id: "call_valid_split", name: "read", arguments: {} }],
        timestamp: 1005,
      },
      {
        role: "toolResult",
        toolCallId: "call_valid_split",
        toolName: "read",
        content: [{ type: "text", text: "file body" }],
        timestamp: 1006,
      },
      { role: "user", content: "done", timestamp: 1010 },
    ];
    (msgsTwoBlocks[1] as unknown as Record<symbol, unknown>)[ZYt] = 1;
    (msgsTwoBlocks[3] as unknown as Record<symbol, unknown>)[ZYt] = 3;

    const aligned3 = alignMessagesWithBranch(msgsTwoBlocks, branchTwoBlocks);
    const state3 = replayBranchState(aligned3.postResetBranch, aligned3.activeNodes, DEFAULT_CONFIG);
    const view3 = buildFoldedView(msgsTwoBlocks, aligned3, state3);

    expect(view3.pairingFallbackTriggered).toBe(true);
    expect(view3.foldedBlockIds).toEqual(["b1"]); // b1 survived, ONLY b2 unfolded!
    expect(view3.messages.length).toBe(5); // e1, FoldBlock(b1), e6(restored), e7, e8
    expect((view3.messages[1] as unknown as Record<symbol, unknown>)[ZYt]).toBe(1);
    expect((view3.messages[2] as unknown as Record<symbol, unknown>)[ZYt]).toBe(3);
    expect(view3.messages[2]!.role).toBe("assistant");
    expect(assertValidToolPairing(view3.messages).valid).toBe(true);
  });
});
