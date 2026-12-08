import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import { extractBranchNodes } from "../../src/branch-align.ts";
import { CacheLedger } from "../../src/cache-ledger.ts";
import { registerMoltCommand } from "../../src/commands.ts";
import { mergeConfigForModel } from "../../src/config.ts";
import { EconomicsEngine } from "../../src/economics.ts";
import moltExtension from "../../src/index.ts";
import { MOLT_CUSTOM_TYPE, replayBranchState } from "../../src/state.ts";
import {
  createCompressTool,
  parseCompressContent,
} from "../../src/tools/compress.ts";
import {
  SecureExportManager,
  createDecompressTool,
  parseReadPathSpec,
} from "../../src/tools/decompress.ts";
import { createSearchFoldedTool } from "../../src/tools/search.ts";
import { createMoltStatusTool } from "../../src/tools/status.ts";
import type {
  AgentMessage,
  CommandDefinition,
  ExtensionAPI,
  ExtensionContext,
  MoltEntryData,
  SessionEntry,
  ToolDefinition,
} from "../../src/types.ts";

function createMockRuntime(initialBranch: SessionEntry[] = []) {
  const entries: SessionEntry[] = [...initialBranch];
  let seq = 100;
  const tools = new Map<string, ToolDefinition>();
  const commands = new Map<string, CommandDefinition>();
  const handlers = new Map<string, Array<(e: Record<string, unknown>, ctx: ExtensionContext) => unknown>>();
  const notifications: Array<{ msg: string; type?: string }> = [];
  const statusUpdates: Array<{ key: string; text?: string }> = [];
  const sentMessages: Array<Record<string, unknown>> = [];

  const pi: ExtensionAPI = {
    typebox: {
      Type: {
        Object: (p) => ({ type: "object", properties: p }),
        String: (o) => ({ type: "string", ...o }),
        Number: (o) => ({ type: "number", ...o }),
        Boolean: (o) => ({ type: "boolean", ...o }),
        Optional: (s) => s,
      },
    },
    on(event, handler) {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    registerTool(def) {
      tools.set(def.name, def);
    },
    registerCommand(name, opts) {
      commands.set(name, opts);
    },
    appendEntry(customType, data) {
      const id = `gen_${++seq}`;
      const parentId = entries.length > 0 ? entries[entries.length - 1]!.id : null;
      entries.push({
        id,
        parentId,
        type: "custom",
        customType,
        timestamp: Date.now(),
        data,
      });
    },
    sendMessage(msg) {
      sentMessages.push(msg);
    },
  };

  const ctx: ExtensionContext = {
    sessionManager: {
      getBranch: () => entries,
      getLeafId: () => (entries.length > 0 ? entries[entries.length - 1]!.id : null),
      getCwd: () => process.cwd(),
    },
    model: {
      provider: "mock-openai",
      id: "mock-gpt-vision",
      api: "openai-completions",
      contextWindow: 200_000,
      cost: { input: 2.5, output: 10, cacheRead: 0.25, cacheWrite: 2.5 },
    },
    ui: {
      notify: (msg, type) => notifications.push({ msg, type }),
      setStatus: (key, text) => statusUpdates.push({ key, text }),
    },
  };

  return { pi, ctx, entries, tools, commands, handlers, notifications, statusUpdates, sentMessages };
}

function mkMsg(id: string, parentId: string | null, message: AgentMessage): SessionEntry {
  return { id, parentId, type: "message", timestamp: message.timestamp ?? 1000, message };
}

describe("tools and /molt commands", () => {
  test("parseCompressContent parses mixed line-form & JSON without splitting summary prose", () => {
    const lineForm = [
      "m0002..m0010 [Auth refactor]",
      "TASK AS OF THIS BLOCK: Auth work done.",
      "b1 was discussed in passing here (must NOT split!).",
      "",
      "b1 [Refined topic]",
      "Refined summary for existing block b1 with over twenty characters.",
    ].join("\n");

    const parsed = parseCompressContent(lineForm);
    expect(parsed.error).toBeUndefined();
    expect(parsed.sections.length).toBe(2);
    expect(parsed.sections[0]!.kind).toBe("range_m");
    expect(parsed.sections[0]!.summary).toContain("b1 was discussed");
    expect(parsed.sections[1]!.kind).toBe("single_b");
    expect(parsed.sections[1]!.topic).toBe("Refined topic");

    const jsonParsed = parseCompressContent(
      JSON.stringify([
        { target: "m0002..m0008", topic: "JSON batch", summary: "A valid json summary of enough length to pass validation." },
      ])
    );
    expect(jsonParsed.sections.length).toBe(1);
    expect(jsonParsed.sections[0]!.kind).toBe("range_m");
  });

  test("compress: batch T1 + rewrite atomic persistence, exact m..m auto-rewrite, V2-H1 internal high-tier rejection, M5 overlap rejection, restrained receipt", async () => {
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "Root task", timestamp: 1000 }),
      mkMsg("e2", "e1", { role: "assistant", content: [{ type: "toolCall", id: "r1", name: "read", arguments: { path: "a.ts" } }], timestamp: 1001 }),
      mkMsg("e3", "e2", { role: "toolResult", toolCallId: "r1", toolName: "read", content: [{ type: "text", text: "A".repeat(4000) + " https://docs.example.com/a" }], timestamp: 1002 }),
      mkMsg("e4", "e3", { role: "assistant", content: [{ type: "toolCall", id: "r2", name: "read", arguments: { path: "b.ts" } }], timestamp: 1003 }),
      mkMsg("e5", "e4", { role: "toolResult", toolCallId: "r2", toolName: "read", content: [{ type: "text", text: "B".repeat(4000) }], timestamp: 1004 }),
      mkMsg("e6", "e5", { role: "assistant", content: [{ type: "toolCall", id: "r3", name: "read", arguments: { path: "c.ts" } }], timestamp: 1005 }),
      mkMsg("e7", "e6", { role: "toolResult", toolCallId: "r3", toolName: "read", content: [{ type: "text", text: "C".repeat(4000) }], timestamp: 1006 }),
      mkMsg("e8", "e7", { role: "assistant", content: [{ type: "text", text: "Recent tail message with plenty of text so it exceeds the ten token budget easily." }], timestamp: 1007 }),
    ];

    const rt = createMockRuntime(branch);
    const cfg = mergeConfigForModel({
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
    });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const compressTool = createCompressTool({
      pi: rt.pi,
      getConfig: () => cfg,
      economics,
      cacheLedger,
      onStateMutated: () => {},
    });

    // 1. M5: post-closure overlap rejection (e2..e2 expands to e2..e3, overlapping e3..e5!)
    const overlapRes = await compressTool.execute(
      "tc_overlap",
      {
        content: [
          "m0002..m0002",
          "Summary one long enough to pass batch item minimum length.",
          "",
          "m0003..m0005",
          "Summary two long enough to pass batch item minimum length.",
        ].join("\n"),
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(overlapRes.isError).toBe(true);
    expect((overlapRes.content[0] as { text: string }).text).toContain("overlap");

    // 2. Valid T1 fold of m0002..m0003 -> creates b1, bakes MEDIA REFS, restrained receipt (no nag!)
    const res1 = await compressTool.execute(
      "tc_fold1",
      {
        content:
          "m0002..m0003 [Module A]\nTASK AS OF THIS BLOCK: Read a.ts and analyzed module A dependencies thoroughly.",
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(res1.isError).toBeUndefined();
    const receipt1 = (res1.content[0] as { text: string }).text;
    expect(receipt1).toContain("Folded b1");
    expect(receipt1).toContain("Continue the user's current task.");
    expect(receipt1).not.toMatch(/remaining|compress more/i);

    // Verify MEDIA REFS baked in
    const state1 = replayBranchState(
      rt.entries,
      extractBranchNodes(rt.entries).activeNodes,
      cfg
    );
    expect(state1.blocks.get("b1")!.mediaRefs).toContain("https://docs.example.com/a");
    expect(state1.blocks.get("b1")!.summary).toContain("MEDIA REFS:");

    // Advance to a new human user turn before cross-turn mixed batch rewrite of b1
    rt.entries.push(
      mkMsg("u_turn2", rt.entries[rt.entries.length - 1]!.id, {
        role: "user",
        content: "Next turn: refine b1 and fold module B.",
        timestamp: 1008,
      })
    );

    // 3. Mixed atomic batch: rewrite b1 + fold m0004..m0005 -> SINGLE custom("molt") entry!
    const entriesBefore = rt.entries.length;
    const resMixed = await compressTool.execute(
      "tc_mixed",
      {
        content: [
          "b1 [Module A refined]",
          "TASK AS OF THIS BLOCK: Refined summary for a.ts after decompressing extra signature.",
          "",
          "m0004..m0005 [Module B]",
          "TASK AS OF THIS BLOCK: Read b.ts and verified handler logic for module B.",
        ].join("\n"),
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(resMixed.isError).toBeUndefined();
    expect(rt.entries.length).toBe(entriesBefore + 1); // SINGLE atomic entry!
    const moltData = rt.entries[rt.entries.length - 1]!.data as Extract<
      MoltEntryData,
      { op: "fold" }
    >;
    expect(moltData.blocks.length).toBe(1);
    expect(moltData.blocks[0]!.blockId).toBe("b2");
    expect(moltData.rewrites?.length).toBe(1);
    expect(moltData.rewrites![0]!.blockId).toBe("b1");

    // Advance to a new human user turn before cross-turn exact m0004..m0005 auto-rewrite of b2
    rt.entries.push(
      mkMsg("u_turn3", rt.entries[rt.entries.length - 1]!.id, {
        role: "user",
        content: "Next turn: update module B summary with extra context.",
        timestamp: 1009,
      })
    );

    // 4. Exact m0004..m0005 auto-converts to rewrite of b2!
    const resAutoRw = await compressTool.execute(
      "tc_autorw",
      {
        content:
          "m0004..m0005 [Module B v2]\nUpdated summary for module B via exact mXXXX..mYYYY match auto-rewrite.",
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(resAutoRw.isError).toBeUndefined();
    expect((resAutoRw.content[0] as { text: string }).text).toContain("Rewritten b2");

    // 5. V2-H1: non-contiguous internal higher-tier block rejection!
    // Fold m0006..m0007 as b3(T1), manually force b2 to Tier 3 in entries to test [b1(T1), b2(T3), b3(T1)]
    const res3 = await compressTool.execute(
      "tc_fold3",
      {
        content:
          "m0006..m0007 [Module C]\nTASK AS OF THIS BLOCK: Read c.ts and validated module C schema rules.",
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(res3.isError).toBeUndefined();
    moltData.blocks[0]!.tier = 3;

    const resHole = await compressTool.execute(
      "tc_hole",
      {
        content:
          "b1..b3 [Attempted cross-hole distill]\nSource: b1+b3 distilled summary attempting to leap over internal Tier 3 block b2.",
      },
      undefined,
      undefined,
      rt.ctx
    );
    expect(resHole.isError).toBe(true);
    expect((resHole.content[0] as { text: string }).text).toContain("Non-contiguous distillation rejected");
  });

  test("decompress: tiered expansion, prunedAt forward read hint (V2-M1), >10KB & image 0700/0600 export, search_folded invalid regex fallback, molt_status", async () => {
    const pngBase64 = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).toString("base64");
    const branch: SessionEntry[] = [
      mkMsg("e1", null, { role: "user", content: "inspect file", timestamp: 1000 }),
      mkMsg("e2", "e1", {
        role: "assistant",
        content: [{ type: "toolCall", id: "rd1", name: "read", arguments: { path: "src/app.ts:10-40" } }],
        timestamp: 1001,
      }),
      mkMsg("e3", "e2", {
        role: "toolResult",
        toolCallId: "rd1",
        toolName: "read",
        prunedAt: 5000,
        content: [{ type: "text", text: "[Superseded by a newer read of this file]" }],
        timestamp: 1002,
      }),
      mkMsg("e4", "e3", {
        role: "user",
        content: [
          { type: "text", text: "error token foo[bar occurred here" },
          { type: "image", mimeType: "image/png", data: pngBase64 },
        ],
        timestamp: 1003,
      }),
      mkMsg("e5", "e4", {
        role: "assistant",
        content: [{ type: "toolCall", id: "rd2", name: "read", arguments: { path: "src/app.ts" } }],
        timestamp: 1004,
      }),
      mkMsg("e6", "e5", {
        role: "toolResult",
        toolCallId: "rd2",
        toolName: "read",
        content: [{ type: "text", text: "FULL FILE CONTENT " + "X".repeat(12_000) }],
        timestamp: 1005,
      }),
      mkMsg("e7", "e6", { role: "assistant", content: [{ type: "text", text: "Completed reading the entire file and ready for next prompt." }], timestamp: 1006 }),
      mkMsg("e8", "e7", { role: "user", content: "Now continue with the next investigation step please.", timestamp: 1007 }),
    ];

    const rt = createMockRuntime(branch);
    const cfg = mergeConfigForModel({ preserveRecentMessages: 1, preserveRecentTokens: 10 });
    const economics = new EconomicsEngine();
    const cacheLedger = new CacheLedger();
    const exportManager = new SecureExportManager();

    try {
      const compress = createCompressTool({
        pi: rt.pi,
        getConfig: () => cfg,
        economics,
        cacheLedger,
        onStateMutated: () => {},
      });
      const decompress = createDecompressTool({
        pi: rt.pi,
        getConfig: () => cfg,
        exportManager,
      });
      const search = createSearchFoldedTool({ pi: rt.pi, getConfig: () => cfg });
      const status = createMoltStatusTool({ pi: rt.pi, getConfig: () => cfg, economics });

      // Fold m0002..m0004 as b1 and m0005..m0006 as b2
      const f1 = await compress.execute(
        "c1",
        { content: "m0002..m0004 [Old read + screenshot]\nSummary of pruned early read of src/app.ts and error screenshot." },
        undefined,
        undefined,
        rt.ctx
      );
      expect(f1.isError).toBeUndefined();

      const f2 = await compress.execute(
        "c2",
        { content: "m0005..m0006 [Full read]\nSummary of full unpruned read of src/app.ts containing complete file." },
        undefined,
        undefined,
        rt.ctx
      );
      expect(f2.isError).toBeUndefined();

      // Distill b1..b2 -> b3 (T2)
      const f3 = await compress.execute(
        "c3",
        { content: "b1..b2 [App inspection]\nSource: b1+b2. Combined Tier 2 distilled summary of src/app.ts inspection." },
        undefined,
        undefined,
        rt.ctx
      );
      expect(f3.isError).toBeUndefined();

      // Tiered decompress: b3 with full=false shows child summaries b1 & b2 (inline)
      const dTiered = await decompress.execute("d1", { target: "b3", full: false }, undefined, undefined, rt.ctx);
      expect(dTiered.isError).toBeUndefined();
      const dTieredText = (dTiered.content[0] as { text: string }).text;
      expect(dTieredText).toContain("[b1 | Tier 1");
      expect(dTieredText).toContain("[b2 | Tier 1");

      // Decompress b1 (raw): MUST show forward hint pointing to m0006 in block b3 AND export PNG with 0700/0600!
      const dRaw1 = await decompress.execute("d2", { target: "b1" }, undefined, undefined, rt.ctx);
      expect(dRaw1.isError).toBeUndefined();
      const dRaw1Text = (dRaw1.content[0] as { text: string }).text;
      expect(dRaw1Text).toContain('[molt note: latest unpruned read of "src/app.ts:10-40" is at m0006 (in block b3; call decompress("m0006"))]');
      expect(dRaw1Text).toContain(".png");

      const exportedImgs = (dRaw1.details as { exportedImages: string[] }).exportedImages;
      expect(exportedImgs.length).toBe(1);
      const dirStat = fs.statSync(exportManager.getExportDir()!);
      expect(dirStat.mode & 0o777).toBe(0o700);
      const imgStat = fs.statSync(exportedImgs[0]!);
      expect(imgStat.mode & 0o777).toBe(0o600);

      // Decompress b2 (>10KB) -> exported to 0600 file with line index!
      const dBig = await decompress.execute("d3", { target: "b2" }, undefined, undefined, rt.ctx);
      expect(dBig.isError).toBeUndefined();
      expect((dBig.details as { mode: string }).mode).toBe("file");
      const outFile = (dBig.details as { filePath: string }).filePath;
      expect(fs.statSync(outFile).mode & 0o777).toBe(0o600);
      expect(fs.readFileSync(outFile, "utf8")).toContain("FULL FILE CONTENT");

      // search_folded with invalid regex `foo[bar` smoothly falls back to literal match!
      const sRes = await search.execute("s1", { query: "foo[bar" }, undefined, undefined, rt.ctx);
      expect(sRes.isError).toBeUndefined();
      expect((sRes.details as { mode: string; count: number }).mode).toBe("literal");
      expect((sRes.details as { count: number }).count).toBeGreaterThanOrEqual(1);
      expect((sRes.content[0] as { text: string }).text).toContain("m0004");

      // molt_status works cleanly
      const stRes = await status.execute("st1", { scope: "all" }, undefined, undefined, rt.ctx);
      expect(stRes.isError).toBeUndefined();
      expect((stRes.content[0] as { text: string }).text).toContain("b3 [T2");

      // parseReadPathSpec checks
      expect(parseReadPathSpec("a/b.ts:10-20")).toEqual({
        rawPath: "a/b.ts:10-20",
        basePath: "a/b.ts",
        startLine: 10,
        endLine: 20,
      });
    } finally {
      const dir = exportManager.getExportDir();
      exportManager.cleanup();
      if (dir) {
        expect(fs.existsSync(dir)).toBe(false);
      }
    }
  });

  test("/molt commands (undo validation, drop, toggle, cache) & session_before_compact auto-vs-manual", async () => {
    const rt = createMockRuntime([
      mkMsg("e1", null, { role: "user", content: "hi", timestamp: 1000 }),
    ]);
    moltExtension(rt.pi);

    // Auto compaction vetoed, manual /compact allowed, NEVER calls abort()
    const onAutoStart = rt.handlers.get("auto_compaction_start")!;
    const onAutoEnd = rt.handlers.get("auto_compaction_end")!;
    const onBeforeCompact = rt.handlers.get("session_before_compact")!;

    // Manual /compact (inAutoCompaction === false) -> returns undefined (allowed)
    expect(onBeforeCompact[0]!({}, rt.ctx)).toBeUndefined();

    // Auto compaction -> vetoed ({ cancel: true })
    onAutoStart[0]!({ reason: "threshold", action: "handoff" }, rt.ctx);
    expect(onBeforeCompact[0]!({}, rt.ctx)).toEqual({ cancel: true });

    // Shake warning notifies without aborting
    onAutoStart[0]!({ reason: "threshold", action: "shake" }, rt.ctx);
    expect(rt.notifications.some((n) => n.msg.includes("shake"))).toBe(true);
    onAutoEnd[0]!({}, rt.ctx);

    // /molt undo on nonexistent block does NOT append an invalid undo entry
    const lenBefore = rt.entries.length;
    const moltCmd = rt.commands.get("molt")!;
    await moltCmd.handler("undo b1", rt.ctx);
    expect(rt.entries.length).toBe(lenBefore);

    // /molt toggle disables and re-enables; single-channel output via sendMessage("molt-notice") without duplicate notify
    const notifCountBeforeCmds = rt.notifications.length;
    await moltCmd.handler("toggle", rt.ctx);
    expect(rt.entries.length).toBe(lenBefore + 1);
    await moltCmd.handler("cache full", rt.ctx);
    expect(
      rt.sentMessages.some(
        (m) =>
          m.customType === "molt-notice" &&
          typeof m.content === "string" &&
          m.content.includes("=== GRAND LEDGER ===")
      )
    ).toBe(true);
    // No duplicate ctx.ui.notify emitted when pi.sendMessage succeeded!
    expect(rt.notifications.length).toBe(notifCountBeforeCmds);
    // All command outputs sent via sendMessage have excludeFromContext: true
    expect(rt.sentMessages.every((m) => m.excludeFromContext === true)).toBe(true);
  });
});
