import * as fs from "node:fs";
import * as path from "node:path";
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import {
  assertProtectedDirsUnchanged,
  buildWhitelistedEnv,
  captureProtectedDirsSnapshot,
  hasStraceBinary,
  makeTinyPngImage,
  OmpRpcSession,
  verifyZeroProtectedDirSyscallsWithStrace,
  type PromptResult,
  type ProtectedDirsSnapshot,
  type SandboxOptions,
} from "./harness";
import {
  assertPrefixByteIdentical,
  computeMessageLcpCount,
  extractMessageText,
  extractWireMessages,
  extractWireSystemText,
  findAnthropicCacheControlIndices,
  MockLLMServer,
  type RecordedRequest,
} from "./mock-llm";

const FIXTURE_MEMORIES_EXT =
  "/home/youngwen/Code/molt/test/e2e/fixtures/memories-ext.ts";
const FIXTURE_TEST_TOOLS_EXT =
  "/home/youngwen/Code/molt/test/e2e/fixtures/test-tools-ext.ts";

let protectedDirsBefore: ProtectedDirsSnapshot;
const mockServer = new MockLLMServer();

beforeAll(() => {
  protectedDirsBefore = captureProtectedDirsSnapshot();
  mockServer.start();
});

afterAll(() => {
  mockServer.stop();
  assertProtectedDirsUnchanged(protectedDirsBefore);
});

// ============================================================================
// Shared E2E Helpers
// ============================================================================

async function withSession<T>(
  opts: Omit<SandboxOptions, "mockServer">,
  fn: (session: OmpRpcSession) => Promise<T>
): Promise<T> {
  mockServer.reset();
  const session = await OmpRpcSession.start({
    ...opts,
    mockServer,
  });
  try {
    return await fn(session);
  } finally {
    await session.cleanup();
  }
}

function makePayload(label: string, approxTokens: number): string {
  const targetChars = Math.max(80, approxTokens * 4);
  const unit = `// [${label}] log entry: module=engine status=ok metric=42 details=alpha-beta-gamma-delta-epsilon\n`;
  const repeats = Math.max(1, Math.ceil(targetChars / unit.length));
  return `${label}_START\n\`\`\`ts\n${unit.repeat(repeats)}\`\`\`\n${label}_END`;
}

function makeSummaryOfTokens(tag: string, approxTokens: number, extra = ""): string {
  const targetChars = Math.max(80, approxTokens * 4);
  const header = `TASK AS OF THIS BLOCK: ${tag}. `;
  const extraPart = extra ? `${extra}\n` : "";
  const unit = `Verified ${tag} decision: chose X over Y because Z in src/${tag}.ts:42. `;
  let out = `${header}\n${extraPart}`;
  while (out.length < targetChars) {
    out += unit;
  }
  return out.trim();
}

interface WireMsgSummary {
  index: number;
  role: string;
  text: string;
  raw: unknown;
}

function inspectWireMessages(req: RecordedRequest): WireMsgSummary[] {
  const msgs = extractWireMessages(req);
  return msgs.map((raw, index) => {
    const rec = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
    const role =
      typeof rec.role === "string"
        ? rec.role
        : typeof rec.type === "string"
          ? rec.type
          : "unknown";
    return {
      index,
      role,
      text: extractMessageText(raw),
      raw,
    };
  });
}

function findNudgeInRequest(req: RecordedRequest): { index: number; text: string } | null {
  const items = inspectWireMessages(req);
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i]!;
    if (item.role === "system" || item.role === "developer") continue;
    if (item.text.includes("<molt-nudge>")) {
      return { index: item.index, text: item.text };
    }
  }
  return null;
}

function findFoldBlockInRequest(
  req: RecordedRequest,
  blockId: string
): { index: number; text: string } | null {
  const marker = `[Folded Context ${blockId} `;
  const items = inspectWireMessages(req);
  for (const item of items) {
    if (item.text.includes(marker)) {
      return { index: item.index, text: item.text };
    }
  }
  return null;
}

function assertAssistantsHaveNoRefStamp(req: RecordedRequest): void {
  const items = inspectWireMessages(req);
  for (const item of items) {
    if (item.role === "assistant") {
      expect(item.text).not.toMatch(/^\[m\d+\]/m);
    }
  }
}

/**
 * Paper §4.5(ii): `<molt-nudge>` MUST NEVER contain context window occupancy percentage `%`,
 * while §4.5(v) candidate range breakdown shares like `89% tool, 7% code, 4% text` are allowed.
 */
function assertNoWindowPercentageInNudge(nudgeText: string): void {
  // Strip candidate composition shares like "89% tool", "7% code", "4% text"
  const stripped = nudgeText.replace(/\b\d+(?:\.\d+)?%\s*(?:tool|code|text)\b/gi, "");
  expect(stripped).not.toContain("%");
}

function extractMoltEntries(entries: Record<string, unknown>[]): Record<string, unknown>[] {
  return entries.filter(
    (e) => e.type === "custom" && e.customType === "molt"
  );
}

function extractSlashText(res: PromptResult): string {
  const parts: string[] = [];
  for (const n of res.notifications) {
    parts.push(n.message);
  }
  for (const c of res.commandOutputs) {
    parts.push(c);
  }
  for (const cm of res.customMessages) {
    parts.push(cm.text);
  }
  return parts.join("\n");
}

function extractRefFromWireMessage(req: RecordedRequest, substring: string): string {
  const items = inspectWireMessages(req);
  for (const item of items) {
    if (item.text.includes(substring)) {
      const m = item.text.match(/\[(m\d+)\]/);
      if (m && m[1]) return m[1];
    }
  }
  throw new Error(
    `Could not find [mXXXX] for "${substring}" in req#${req.seq}.\nMessages:\n` +
      items.map((x) => `[${x.index}] (${x.role}) ${x.text.slice(0, 120)}`).join("\n")
  );
}

// ============================================================================
// Test #0: Kernel-Level Isolation Proof (Zero Syscalls to ~/.omp & bili)
// ============================================================================

describe("molt real omp v19.4.8 E2E & Prompt Cache verification suite", () => {
  test(
    "#0: Strict env whitelist & kernel-level strace zero-leakage into real ~/.omp and billion-context",
    async () => {
      const env = buildWhitelistedEnv("/tmp/molt-e2e-check");
      expect(Object.keys(env).sort()).toEqual([
        "HOME",
        "LANG",
        "NO_PROXY",
        "PATH",
        "TERM",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
      ]);
      expect(env.PI_CODING_AGENT_DIR).toBeUndefined();
      expect(env.BILLION_CONTEXT_PROXY).toBeUndefined();
      expect(() =>
        buildWhitelistedEnv("/tmp/molt-e2e-check", "/home/youngwen/.omp/evil.json")
      ).toThrow();

      if (hasStraceBinary()) {
        mockServer.reset();
        const res = await verifyZeroProtectedDirSyscallsWithStrace(mockServer, {
          loadMoltExtension: true,
        });
        expect(res.straceLines).toBeGreaterThan(50);
        expect(res.violations).toEqual([]);
      }
    },
    30_000
  );

  // ==========================================================================
  // Test #1: Static Doctrine in System Breakpoint + 100% Byte-Identical Growth
  // ==========================================================================
  test(
    "#1: Static doctrine inside system breakpoint + 100% byte-identical multi-turn prefix & zero assistant stamping",
    async () => {
      // Part A: OpenAI Completions multi-turn byte identity
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          workFiles: { "alpha.txt": "alpha file content for test 1\n" },
        },
        async (session) => {
          mockServer.enqueue(
            {
              text: "Turn 1 reply from assistant.",
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "alpha.txt" } }],
              usage: { promptTokens: 2200, cachedTokens: 2000, outputTokens: 25 },
            },
            {
              text: "Turn 2 read alpha.txt successfully.",
              usage: { promptTokens: 2400, cachedTokens: 2200, outputTokens: 20 },
            },
            {
              text: "Turn 3 reply confirming continuity.",
              usage: { promptTokens: 2600, cachedTokens: 2400, outputTokens: 20 },
            }
          );

          await session.prompt("Turn 1: say hello");
          await session.prompt("Turn 2: please read alpha.txt");
          await session.prompt("Turn 3: summarize");

          expect(mockServer.requests.length).toBe(4);
          const [r0, r1, r2, r3] = mockServer.requests as [
            RecordedRequest,
            RecordedRequest,
            RecordedRequest,
            RecordedRequest,
          ];

          // Static doctrine injected exactly once
          for (const req of [r0, r1, r2, r3]) {
            const sysText = extractWireSystemText(req);
            expect(sysText).toContain("<molt-instructions>");
            expect(sysText.split("<molt-instructions>").length - 1).toBe(1);
            assertAssistantsHaveNoRefStamp(req);
          }

          // Inbound user + toolResult stamped monotonically
          const r3Items = inspectWireMessages(r3);
          const userItems = r3Items.filter((m) => m.role === "user");
          expect(userItems.length).toBe(3);
          expect(userItems[0]!.text).toContain("[m0001]");
          expect(userItems[1]!.text).toContain("[m0003]");
          expect(userItems[2]!.text).toContain("[m0007]");

          const toolItems = r3Items.filter((m) => m.role === "tool");
          expect(toolItems.length).toBe(1);
          expect(toolItems[0]!.text).toContain("[m0005]");

          // 100.0% byte-identical prefix across every consecutive request
          assertPrefixByteIdentical(r0, r1, extractWireMessages(r0).length, {
            label: "T1 r0->r1",
          });
          assertPrefixByteIdentical(r1, r2, extractWireMessages(r1).length, {
            label: "T1 r1->r2",
          });
          assertPrefixByteIdentical(r2, r3, extractWireMessages(r2).length, {
            label: "T1 r2->r3",
          });
        }
      );

      // Part B: Anthropic system breakpoint places cache_control on STATIC_MOLT_DOCTRINE BEFORE <project-context> & <memories>
      await withSession(
        {
          model: "mock-anthropic/mock-claude",
          extraExtensionsBefore: [FIXTURE_MEMORIES_EXT],
        },
        async (session) => {
          mockServer.enqueue(
            {
              text: "Anthropic turn 1 reply.",
              usage: { promptTokens: 3000, cachedTokens: 0, cacheWriteTokens: 2800, outputTokens: 20 },
            },
            {
              text: "Anthropic turn 2 reply.",
              usage: { promptTokens: 3200, cachedTokens: 2800, cacheWriteTokens: 200, outputTokens: 20 },
            }
          );

          await session.prompt("Anthropic turn 1");
          await session.prompt("Anthropic turn 2");

          expect(mockServer.requests.length).toBe(2);
          const [a0, a1] = mockServer.requests as [RecordedRequest, RecordedRequest];

          const sys0 = (a0.body.system as Array<{ text: string; cache_control?: unknown }>) ?? [];
          const sys1 = (a1.body.system as Array<{ text: string; cache_control?: unknown }>) ?? [];

          const doctrineIdx0 = sys0.findIndex((b) =>
            b.text.includes("<molt-instructions>")
          );
          const volatileIdx0 = sys0.findIndex(
            (b) =>
              b.text.startsWith("<project-context>") ||
              b.text.startsWith("<memories>")
          );
          expect(doctrineIdx0).toBeGreaterThanOrEqual(0);
          expect(volatileIdx0).toBeGreaterThan(doctrineIdx0);

          // Anthropic Cs() puts system cache_control strictly before <project-context>/<memories>,
          // which lands directly on STATIC_MOLT_DOCTRINE!
          const bp0 = findAnthropicCacheControlIndices(a0);
          expect(bp0.systemBreakpointIndices).toContain(doctrineIdx0);
          expect(bp0.systemBreakpointIndices.every((idx) => idx < volatileIdx0)).toBe(true);

          // Static system prefix [0..doctrineIdx] is 100% byte-identical even though <memories> changed!
          expect(sys0.at(-1)?.text).toContain("#1");
          expect(sys1.at(-1)?.text).toContain("#2");
          for (let i = 0; i <= doctrineIdx0; i++) {
            expect(sys1[i]!.text).toBe(sys0[i]!.text);
          }
          // Messages prefix also 100% byte-identical
          assertPrefixByteIdentical(a0, a1, extractWireMessages(a0).length, {
            checkSystem: false,
            label: "T1-Anthropic a0->a1",
          });
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #2: Break-even Blocking & cost: 0 Zero-Safe Fallback
  // ==========================================================================
  test(
    "#2: Break-even blocks unprofitable folds & cost: 0 falls back safely without NaN/div-by-zero",
    async () => {
      // Part A: High T_tail makes n* > maxBreakevenTurnsNormal -> Nudge blocked
      // Ensure `small-old.txt` (~1.2k tok) IS genuinely unfolded & eligible (`preserveRecentTokens: 5000`
      // is satisfied entirely by `huge-tail.txt` ~7.5k while releasing `small-old.txt`), verified via `molt_status`!
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 800,
            growthFloorTokens: 300,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5000,
            preserveRecentTokensPct: 0.4,
            maxBreakevenTurnsNormal: 8.0,
          },
          workFiles: {
            "small-old.txt": makePayload("SMALL_OLD", 1200),
            "huge-tail.txt": makePayload("HUGE_TAIL", 9000),
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "small-old.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read small-old.txt.",
              usage: { promptTokens: 3500, cachedTokens: 2000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "huge-tail.txt" } }],
              usage: { promptTokens: 4000, cachedTokens: 3500, outputTokens: 20 },
            },
            {
              text: "Read huge-tail.txt.",
              usage: { promptTokens: 14000, cachedTokens: 4000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "molt_status", arguments: { scope: "uncompressed" } }],
              usage: { promptTokens: 14500, cachedTokens: 14000, outputTokens: 20 },
            },
            {
              text: "Checked status and break-even suppression.",
              usage: { promptTokens: 14700, cachedTokens: 14400, outputTokens: 20 },
            }
          );

          await session.prompt("Turn 1: read small-old.txt");
          await session.prompt("Turn 2: read huge-tail.txt");
          const statusPromptRes = await session.prompt("Turn 3: inspect foldable ranges & check break-even");

          // Prove small-old.txt (m0002..m0005, ~1.3k tok >= 800 tok threshold) IS in FOLDABLE UNCOMPRESSED RANGES!
          const statusTR = statusPromptRes.toolResults.find((t) => t.toolName === "molt_status");
          expect(statusTR).toBeDefined();
          expect(statusTR!.isError).toBe(false);
          expect(statusTR!.text).toContain("FOLDABLE UNCOMPRESSED RANGES (1,");
          expect(statusTR!.text).toMatch(/m0002\.\.m000[45]/);

          // Yet S (~1.2k tok) << T_tail (~9k tok), w/r = 10 => n* > 80 >> 8.0 => Nudge genuinely blocked by Break-even!
          const reqTurn3 = mockServer.requests[mockServer.requests.length - 2]!;
          const reqTurn3AfterStatus = mockServer.requests.at(-1)!;
          expect(findNudgeInRequest(reqTurn3)).toBeNull();
          expect(findNudgeInRequest(reqTurn3AfterStatus)).toBeNull();
        }
      );

      // Part B: cost: 0 model (`mock-openai/mock-gpt-text`) safely falls back and fires when S >> T_tail
      await withSession(
        {
          model: "mock-openai/mock-gpt-text",
          moltEnvConfig: {
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 800,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 8.0,
          },
          workFiles: {
            "big-old.txt": makePayload("BIG_OLD_ZERO_COST", 6000),
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "big-old.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read big-old.txt on zero-cost model.",
              usage: { promptTokens: 9000, cachedTokens: 2000, outputTokens: 20 },
            },
            {
              text: "Short follow-up turn.",
              usage: { promptTokens: 9200, cachedTokens: 9000, outputTokens: 20 },
            },
            {
              text: "Final turn after zero-cost nudge.",
              usage: { promptTokens: 9400, cachedTokens: 9200, outputTokens: 20 },
            }
          );

          await session.prompt("Turn 1: read big-old.txt");
          await session.prompt("Turn 2: tiny question");
          await session.prompt("Turn 3: another tiny question");

          // With S (~6000 tok) and tiny T_tail (~150 tok), fallback pricing yields n* < 8.0 -> Nudge fires!
          const nudgeReq = mockServer.requests.find((r) => findNudgeInRequest(r) !== null);
          expect(nudgeReq).toBeDefined();
          const nudge = findNudgeInRequest(nudgeReq!)!;
          expect(nudge.text).toContain("[FOLDABLE RANGES (Tier 1)]");
          assertNoWindowPercentageInNudge(nudge.text);
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #3: Hidden % Rich-Profile Transient Nudge, Anthropic N-2 Breakpoint,
  //          and HTTP 500 One-Shot Rollback & Recovery
  // ==========================================================================
  test(
    "#3: Hidden-% rich-profile transient Nudge, Anthropic N-2 cache_control breakpoint, and 500 single rollback",
    async () => {
      await withSession(
        {
          model: "mock-anthropic/mock-claude",
          moltEnvConfig: {
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 800,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 12.0,
          },
          workFiles: {
            "logs.txt": makePayload("TOOL_LOGS_T3", 5500),
          },
        },
        async (session) => {
          await session.setAutoRetry(false);

          // Turn 1: read big file (establishes old foldable work)
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "logs.txt" } }],
              usage: { promptTokens: 2500, cachedTokens: 0, cacheWriteTokens: 2400, outputTokens: 20 },
            },
            {
              text: "Digested logs.txt.",
              usage: { promptTokens: 8500, cachedTokens: 2400, cacheWriteTokens: 6000, outputTokens: 20 },
            }
          );
          await session.prompt("Turn 1: inspect logs.txt");

          // Turn 2: triggers transient <molt-nudge> on Anthropic, inject HTTP 500!
          mockServer.enqueue({
            status: 500,
            errorMessage: "Simulated upstream HTTP 500 transient failure",
          });
          await session.prompt("Turn 2: proceed (will hit 500)");

          const req500 = mockServer.requests.at(-1)!;
          const nudgeOn500 = findNudgeInRequest(req500);
          expect(nudgeOn500).not.toBeNull();
          const msgs500 = extractWireMessages(req500);
          expect(nudgeOn500!.index).toBe(msgs500.length - 1);

          // Assert hidden window % (Paper §4.5(ii)) + rich profile (§4.5(v))
          assertNoWindowPercentageInNudge(nudgeOn500!.text);
          expect(nudgeOn500!.text).toContain("since last fold");
          expect(nudgeOn500!.text).toContain("[FOLDABLE RANGES (Tier 1)]");
          expect(nudgeOn500!.text).toMatch(/m\d+\.\.m\d+/);
          expect(nudgeOn500!.text).toMatch(/\d+%\s*tool/);

          // Assert Anthropic native cache_control sits on N-2, NOT on N-1 (transient Nudge)
          const bp500 = findAnthropicCacheControlIndices(req500);
          expect(bp500.messageBreakpointIndices).not.toContain(msgs500.length - 1);
          expect(bp500.messageBreakpointIndices).toContain(msgs500.length - 2);

          // Turn 3: While nudgeHoldUntilSuccess === true, next turn MUST NOT re-fire Nudge yet
          mockServer.enqueue({
            text: "Turn 3 succeeded after 500 recovery.",
            usage: { promptTokens: 8700, cachedTokens: 8400, cacheWriteTokens: 200, outputTokens: 20 },
          });
          await session.prompt("Turn 3: retry after 500");
          const reqAfter500 = mockServer.requests.at(-1)!;
          expect(findNudgeInRequest(reqAfter500)).toBeNull();

          // Turn 4: Because 500 rolled back lastShownByTier ONCE and Turn 3 reset nudgeHoldUntilSuccess,
          // Turn 4 fires Nudge again immediately without needing extra growthFloor!
          mockServer.enqueue({
            text: "Turn 4 model declines to fold for now.",
            usage: { promptTokens: 9000, cachedTokens: 8600, cacheWriteTokens: 300, outputTokens: 20 },
          });
          await session.prompt("Turn 4: continue work");
          const reqRecoveryNudge = mockServer.requests.at(-1)!;
          const nudgeRecovered = findNudgeInRequest(reqRecoveryNudge);
          expect(nudgeRecovered).not.toBeNull();
          const bpRec = findAnthropicCacheControlIndices(reqRecoveryNudge);
          expect(bpRec.messageBreakpointIndices).not.toContain(
            extractWireMessages(reqRecoveryNudge).length - 1
          );
          expect(bpRec.messageBreakpointIndices).toContain(
            extractWireMessages(reqRecoveryNudge).length - 2
          );

          // Turn 5: Transient Nudge vanishes cleanly and prefix [0..N_prev-2] stays 100% byte-identical!
          mockServer.enqueue({
            text: "Turn 5 continues cleanly with zero transient residue.",
            usage: { promptTokens: 9100, cachedTokens: 8700, cacheWriteTokens: 200, outputTokens: 20 },
          });
          await session.prompt("Turn 5: keep going");
          const reqTurn5 = mockServer.requests.at(-1)!;
          expect(findNudgeInRequest(reqTurn5)).toBeNull();
          assertPrefixByteIdentical(
            reqRecoveryNudge,
            reqTurn5,
            extractWireMessages(reqRecoveryNudge).length - 1,
            { label: "T3 transient-nudge->clean-turn" }
          );
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #4: Batch T1 Fold + ZYt Turn+2 Clears perCallContext + Pure Carrier
  //          Elision + Restrained Receipt (#7318)
  // ==========================================================================
  test(
    "#4: Batch T1 fold + ZYt Turn+2 clears perCallContext on Anthropic + pure carrier elision + restrained receipt",
    async () => {
      await withSession(
        {
          model: "mock-anthropic/mock-claude",
          moltEnvConfig: {
            nudgeGrowthTokens: 25000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 100,
          },
          workFiles: {
            "part1.txt": makePayload("PART_ONE_DATA", 1500),
            "part2.txt": makePayload("PART_TWO_DATA", 1500),
          },
        },
        async (session) => {
          // Turn 1: pinned first user + read part1
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "part1.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, cacheWriteTokens: 1900, outputTokens: 20 },
            },
            {
              text: "Finished reading part1.",
              usage: { promptTokens: 3800, cachedTokens: 1900, cacheWriteTokens: 1800, outputTokens: 20 },
            }
          );
          await session.prompt("Root task charter: analyze part1 and part2");

          // Turn 2: read part2
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "part2.txt" } }],
              usage: { promptTokens: 3900, cachedTokens: 3700, cacheWriteTokens: 150, outputTokens: 20 },
            },
            {
              text: "Finished reading part2.",
              usage: { promptTokens: 5600, cachedTokens: 3800, cacheWriteTokens: 1700, outputTokens: 20 },
            }
          );
          await session.prompt("Now inspect part2.txt");

          // Turn 3: buffer turn so Turn 1 tool pair & Turn 2 are out of recent protection
          mockServer.enqueue({
            text: "Ready for batch folding.",
            usage: { promptTokens: 5700, cachedTokens: 5500, cacheWriteTokens: 150, outputTokens: 20 },
          });
          await session.prompt("Buffer turn before batch fold");

          const preFoldReq = mockServer.requests.at(-1)!;
          const part1ToolRef = extractRefFromWireMessage(preFoldReq, "PART_ONE_DATA_START");
          const turn2UserRef = extractRefFromWireMessage(preFoldReq, "Now inspect part2.txt");
          const part2ToolRef = extractRefFromWireMessage(preFoldReq, "PART_TWO_DATA_START");

          // Compute exact range numbers from wire messages:
          // m0001 = first user (pinned), m0002 = assistant(read part1), m0003 = toolResult(part1), m0004 = assistant("Finished reading part1")
          // m0005 = user("Now inspect part2.txt"), m0006 = assistant(read part2), m0007 = toolResult(part2), m0008 = assistant("Finished reading part2")
          const p1Num = Number.parseInt(part1ToolRef.slice(1), 10);
          const range1Start = `m${String(p1Num - 1).padStart(4, "0")}`;
          const range1End = `m${String(p1Num + 1).padStart(4, "0")}`;
          const p2Num = Number.parseInt(part2ToolRef.slice(1), 10);
          const range2End = `m${String(p2Num + 1).padStart(4, "0")}`;

          const batchContent = [
            `${range1Start}..${range1End} part1-analysis`,
            "TASK AS OF THIS BLOCK: Read part1.txt with PART_ONE_DATA status ok.",
            "",
            `${turn2UserRef}..${range2End} part2-analysis`,
            "TASK AS OF THIS BLOCK: Read part2.txt with PART_TWO_DATA status ok.",
          ].join("\n");

          // Turn 4: standalone batch compress (creates b1 & b2 in one call) + post-fold reply
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  id: "toolu_batch_t1_fold",
                  name: "compress",
                  arguments: { content: batchContent },
                },
              ],
              usage: { promptTokens: 5800, cachedTokens: 5600, cacheWriteTokens: 150, outputTokens: 60 },
            },
            {
              text: "Batch fold complete; continuing task.",
              usage: { promptTokens: 2800, cachedTokens: 2000, cacheWriteTokens: 700, outputTokens: 20 },
            }
          );
          const foldRes = await session.prompt("Please fold part1 and part2 in a batch");

          // Verify restrained receipt (#7318): confirms b1 & b2, does NOT nag to compress remaining history
          const compressTR = foldRes.toolResults.find((t) => t.toolName === "compress");
          expect(compressTR).toBeDefined();
          expect(compressTR!.isError).toBe(false);
          expect(compressTR!.text).toContain("b1");
          expect(compressTR!.text).toContain("b2");
          expect(compressTR!.text.toLowerCase()).not.toContain("remaining uncompressed");
          expect(compressTR!.text.toLowerCase()).not.toContain("compress more");

          // Turn +1 (immediately after compress returned, still inside Turn 4's second LLM call)
          const postFoldReq1 = mockServer.requests.at(-1)!;
          const b1In1 = findFoldBlockInRequest(postFoldReq1, "b1");
          const b2In1 = findFoldBlockInRequest(postFoldReq1, "b2");
          expect(b1In1).not.toBeNull();
          expect(b2In1).not.toBeNull();
          expect(b1In1!.text).toContain("Occurred:");
          expect(b2In1!.text).toContain("Occurred:");
          // F1: Active-tail `(A_ok, TR_ok)` is retained for THIS single turn so model sees the receipt,
          // with ZYt stripped so Anthropic puts cache_control strictly BEFORE A_ok (not on A_ok / TR_ok)!
          const msgs1 = extractWireMessages(postFoldReq1);
          const raw1 = JSON.stringify(msgs1);
          expect(raw1).toContain("toolu_batch_t1_fold");
          const bp1 = findAnthropicCacheControlIndices(postFoldReq1);
          expect(bp1.messageBreakpointIndices).not.toContain(msgs1.length - 1);
          expect(bp1.messageBreakpointIndices).not.toContain(msgs1.length - 2);
          expect(bp1.messageBreakpointIndices).toContain(msgs1.length - 3);
          // Prefix before b1 (pinned first human user m0001) is 100% byte-identical!
          assertPrefixByteIdentical(preFoldReq, postFoldReq1, b1In1!.index, {
            label: "T4 prefix-before-b1",
          });

          // Turn +2 and Turn +3: verify ZYt cleared perCallContext & pure carrier elided!
          mockServer.enqueue({
            text: "Turn +2 post-fold reply.",
            usage: { promptTokens: 2900, cachedTokens: 2700, cacheWriteTokens: 150, outputTokens: 20 },
          });
          await session.prompt("Turn +2: continue work");
          const postFoldReq2 = mockServer.requests.at(-1)!;

          // F1 prefix-cache proof: after eliding `(A_ok, TR_ok)` on Turn +2, the ENTIRE prefix
          // up to right before `A_ok` (`msgs1.length - 2` messages) is 100% byte-identical to Turn +1!
          assertPrefixByteIdentical(postFoldReq1, postFoldReq2, msgs1.length - 2, {
            label: "T4 postFoldReq1->postFoldReq2-prefix-before-carrier",
          });

          mockServer.enqueue({
            text: "Turn +3 post-fold reply.",
            usage: { promptTokens: 3000, cachedTokens: 2850, cacheWriteTokens: 120, outputTokens: 20 },
          });
          await session.prompt("Turn +3: continue further");
          const postFoldReq3 = mockServer.requests.at(-1)!;

          // Pure compress carrier pair `(A_compress, TR_compress)` is cleanly elided!
          const raw2 = JSON.stringify(postFoldReq2.body.messages);
          expect(raw2).not.toContain("toolu_batch_t1_fold");
          const raw3 = JSON.stringify(postFoldReq3.body.messages);
          expect(raw3).not.toContain("toolu_batch_t1_fold");

          // Prefix including b1 and b2 is 100% byte-identical from Turn +2 -> Turn +3!
          assertPrefixByteIdentical(
            postFoldReq2,
            postFoldReq3,
            extractWireMessages(postFoldReq2).length,
            { label: "T4 postFoldReq2->postFoldReq3" }
          );

          // ZYt verification: on Turn +2 (postFoldReq2) AND Turn +3 (postFoldReq3),
          // Anthropic cache_control breakpoint ALREADY rolls PAST b1 & b2 all the way to the tail
          // (proving ZYt cleared perCallContext immediately on Turn +2)!
          const msgs2 = extractWireMessages(postFoldReq2);
          const bp2 = findAnthropicCacheControlIndices(postFoldReq2);
          const maxBp2 = Math.max(...bp2.messageBreakpointIndices);
          expect(maxBp2).toBe(msgs2.length - 1);
          expect(maxBp2).toBeGreaterThan(b2In1!.index);

          const msgs3 = extractWireMessages(postFoldReq3);
          const bp3 = findAnthropicCacheControlIndices(postFoldReq3);
          const maxBp3 = Math.max(...bp3.messageBreakpointIndices);
          expect(maxBp3).toBe(msgs3.length - 1);
          expect(maxBp3).toBeGreaterThan(b2In1!.index);
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #5: T1 Piggyback Distillation + T1->T2->T3 Tower + Open objectives &
  //          MEDIA REFS Across 3 Generations + Non-Contiguous High-Tier Rejection
  // ==========================================================================
  test(
    "#5: T1 piggyback distillation + T1->T2->T3 tower + Open objectives & MEDIA REFS 3-gen carry + non-contiguous rejection",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 800,
            promotionThreshold: 2,
            tier2TriggerBlocks: 2,
            tier2MinSummaryTokens: 100,
            tier2TriggerTokens: 500,
            tier3TriggerBlocks: 2,
            tier3MinSummaryTokens: 100,
            tier3TriggerTokens: 500,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 20.0,
          },
          workFiles: {
            "m1.txt": `${makePayload("M1_DATA", 1400)}\nRef: https://cdn.example.com/specs/arch-v1.png\nSigned: https://s3.example.com/tmp.png?X-Amz-Signature=deadbeef&Expires=999999\n`,
            "m2.txt": `${makePayload("M2_DATA", 1400)}\nRef: https://cdn.example.com/specs/arch-v2.png\n`,
            "m3.txt": makePayload("M3_PIGGYBACK_DATA", 3500),
            "m4.txt": makePayload("M4_DATA", 1400),
            "m5.txt": makePayload("M5_DATA", 1400),
          },
        },
        async (session) => {
          // Turn 1..3: build m1 & m2 + buffer so we can fold b1 & b2
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "m1.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Analyzed m1.",
              usage: { promptTokens: 3500, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Open objectives: [m0001] Deliver molt v1 with 3-tier hierarchy.");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "m2.txt" } }],
              usage: { promptTokens: 3600, cachedTokens: 3500, outputTokens: 20 },
            },
            {
              text: "Analyzed m2.",
              usage: { promptTokens: 5100, cachedTokens: 3600, outputTokens: 20 },
            }
          );
          await session.prompt("Inspect m2.txt");

          mockServer.enqueue({
            text: "Ready to fold b1 & b2.",
            usage: { promptTokens: 5200, cachedTokens: 5100, outputTokens: 20 },
          });
          await session.prompt("Prepare fold 1");

          const reqBeforeB1B2 = mockServer.requests.at(-1)!;
          const rM1 = extractRefFromWireMessage(reqBeforeB1B2, "M1_DATA_START");
          const rM1Num = Number.parseInt(rM1.slice(1), 10);
          const rU2 = extractRefFromWireMessage(reqBeforeB1B2, "Inspect m2.txt");
          const rM2 = extractRefFromWireMessage(reqBeforeB1B2, "M2_DATA_START");
          const rM2Num = Number.parseInt(rM2.slice(1), 10);

          const b1b2Batch = [
            `m${String(rM1Num - 1).padStart(4, "0")}..m${String(rM1Num + 1).padStart(4, "0")} phase-1`,
            makeSummaryOfTokens(
              "phase1",
              90,
              "Open objectives: [m0001] Deliver molt v1 with 3-tier hierarchy."
            ),
            "",
            `${rU2}..m${String(rM2Num + 1).padStart(4, "0")} phase-2`,
            makeSummaryOfTokens("phase2", 90),
          ].join("\n");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: b1b2Batch } }],
              usage: { promptTokens: 5300, cachedTokens: 5200, outputTokens: 120 },
            },
            {
              text: "Created b1 and b2.",
              usage: { promptTokens: 2500, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Fold phase 1 and 2 into b1 and b2");

          // Verify MEDIA REFS kept durable URL & filtered signed URL
          const afterB1B2Req = mockServer.requests.at(-1)!;
          const b1View = findFoldBlockInRequest(afterB1B2Req, "b1");
          expect(b1View).not.toBeNull();
          expect(b1View!.text).toContain("https://cdn.example.com/specs/arch-v1.png");
          expect(b1View!.text).not.toContain("X-Amz-Signature");

          // Advance >= promotionThreshold (2) assistant turns + read big m3.txt so b1 & b2 become `old`
          // and T1 piggyback distillation fires!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "m3.txt" } }],
              usage: { promptTokens: 2600, cachedTokens: 2500, outputTokens: 20 },
            },
            {
              text: "Read m3.txt (assistant turn 2 after fold).",
              usage: { promptTokens: 6600, cachedTokens: 2600, outputTokens: 20 },
            }
          );
          await session.prompt("Read m3.txt for piggyback test");

          // Next turn should trigger T1 Nudge WITH Piggyback Distillation targeting b1..b2!
          mockServer.enqueue({
            text: "Observed piggyback nudge.",
            usage: { promptTokens: 6800, cachedTokens: 6600, outputTokens: 20 },
          });
          await session.prompt("Check piggyback nudge");

          const piggybackReq = mockServer.requests.at(-1)!;
          const piggyNudge = findNudgeInRequest(piggybackReq);
          expect(piggyNudge).not.toBeNull();
          expect(piggyNudge!.text).toContain("[FOLDABLE RANGES (Tier 1)]");
          expect(piggyNudge!.text).toContain("[DISTILLATION TARGETS");
          expect(piggyNudge!.text).toContain("b1..b2 -> Tier 2");

          // Execute SINGLE batch compress: piggyback distill b1..b2 -> b3 (Tier 2) AND fold m3 -> b4 (Tier 1)!
          const rM3 = extractRefFromWireMessage(piggybackReq, "M3_PIGGYBACK_DATA_START");
          const rM3Num = Number.parseInt(rM3.slice(1), 10);
          const piggyBatch = [
            "b1..b2 phase-1-2-distilled",
            makeSummaryOfTokens(
              "tier2_a",
              90,
              "Source: b1+b2. Open objectives: [m0001] Deliver molt v1 with 3-tier hierarchy."
            ),
            "",
            `m${String(rM3Num - 1).padStart(4, "0")}..m${String(rM3Num + 1).padStart(4, "0")} phase-3`,
            makeSummaryOfTokens("phase3", 90),
          ].join("\n");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: piggyBatch } }],
              usage: { promptTokens: 7000, cachedTokens: 6700, outputTokens: 120 },
            },
            {
              text: "Piggyback T2 b3 + T1 b4 committed.",
              usage: { promptTokens: 2800, cachedTokens: 2100, outputTokens: 20 },
            }
          );
          const piggyRes = await session.prompt("Execute piggyback distillation + T1 fold");
          const piggyTR = piggyRes.toolResults.find((t) => t.toolName === "compress");
          expect(piggyTR?.isError).toBe(false);

          const afterPiggyReq = mockServer.requests.at(-1)!;
          const b3View = findFoldBlockInRequest(afterPiggyReq, "b3");
          expect(b3View).not.toBeNull();
          expect(b3View!.text).toContain("Tier 2");
          expect(b3View!.text).toContain("Open objectives: [m0001]");
          // MEDIA REFS union inherited from BOTH b1 and b2!
          expect(b3View!.text).toContain("https://cdn.example.com/specs/arch-v1.png");
          expect(b3View!.text).toContain("https://cdn.example.com/specs/arch-v2.png");
          expect(findFoldBlockInRequest(afterPiggyReq, "b1")).toBeNull();
          expect(findFoldBlockInRequest(afterPiggyReq, "b2")).toBeNull();

          // Build m4 & m5 -> fold into b5 (T1) & b6 (T1), then test NON-CONTIGUOUS rejection & T2->T3!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "m4.txt" } }],
              usage: { promptTokens: 2900, cachedTokens: 2800, outputTokens: 20 },
            },
            {
              text: "Read m4.",
              usage: { promptTokens: 4400, cachedTokens: 2900, outputTokens: 20 },
            }
          );
          await session.prompt("Read m4.txt");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "m5.txt" } }],
              usage: { promptTokens: 4500, cachedTokens: 4400, outputTokens: 20 },
            },
            {
              text: "Read m5.",
              usage: { promptTokens: 6000, cachedTokens: 4500, outputTokens: 20 },
            }
          );
          await session.prompt("Read m5.txt");

          mockServer.enqueue({
            text: "Ready to fold b5 and b6.",
            usage: { promptTokens: 6100, cachedTokens: 6000, outputTokens: 20 },
          });
          await session.prompt("Buffer before b5/b6");

          const reqBeforeB5B6 = mockServer.requests.at(-1)!;
          const rM4 = extractRefFromWireMessage(reqBeforeB5B6, "M4_DATA_START");
          const rM4Num = Number.parseInt(rM4.slice(1), 10);
          const rM5 = extractRefFromWireMessage(reqBeforeB5B6, "M5_DATA_START");
          const rM5Num = Number.parseInt(rM5.slice(1), 10);

          const b5b6Batch = [
            `m${String(rM4Num - 1).padStart(4, "0")}..m${String(rM4Num + 1).padStart(4, "0")} phase-4`,
            makeSummaryOfTokens("phase4", 90),
            "",
            `m${String(rM5Num - 1).padStart(4, "0")}..m${String(rM5Num + 1).padStart(4, "0")} phase-5`,
            makeSummaryOfTokens("phase5", 90),
          ].join("\n");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: b5b6Batch } }],
              usage: { promptTokens: 6200, cachedTokens: 6100, outputTokens: 100 },
            },
            {
              text: "Created b5 and b6.",
              usage: { promptTokens: 3200, cachedTokens: 2500, outputTokens: 20 },
            }
          );
          await session.prompt("Fold m4 and m5");

          // Distill b4..b5 into Tier 2 `b7` so timeline is [b3(T2), b7(T2), b6(T1)],
          // and first verify non-contiguous internal higher-tier rejection!
          // Wait: let's distill b5..b6 into b7(T2) -> timeline [b3(T2), b4(T1), b7(T2)].
          // Even better: if timeline is [b3(T2), b4(T1), b5(T1), b6(T1)], distill b5..b6 -> b7(T2) gives [b3(T2), b4(T1), b7(T2)].
          // Better yet: distill b4..b5 -> b7(T2) -> timeline is [b3(T2), b7(T2), b6(T1)];
          // To sandwich a higher-tier block BETWEEN two lower-tier blocks:
          // Timeline currently is [b3(T2), b4(T1), b5(T1), b6(T1)].
          // Distill b4..b5 -> b7(T2) -> timeline [b3(T2), b7(T2), b6(T1)].
          // Now distill b3..b7 -> b8(T3)! Wait: let's test BOTH:
          // 1) First distill b5..b6 -> b7(T2), THEN create b8(T1) later?
          // Actually we can distill b4..b5 -> b7(T2) -> timeline [b3(T2), b7(T2), b6(T1)],
          // then distill b3..b7 -> b8(T3) (T2 -> T3!) -> verify 3-gen carry!
          // AND to test non-contiguous internal higher-tier block rejection, let's do:
          // Timeline [b3(T2), b4(T1), b5(T1), b6(T1)]:
          // Step A: distill b5..b5? No, need >=2 blocks. Distill b3..b4? Wait: b3 is T2, b4 is T1!
          // Look at timeline [b3(T2), b4(T1), b5(T1), b6(T1)]:
          // If we first fold b3(T2) + b4(T1) -> wait, stripping outer higher-tier b3 leaves single b4!
          // What if we distill b4..b5 -> b7(T2), so timeline is [b3(T2), b7(T2), b6(T1)] -> then distill b3..b7 -> b8(T3) -> timeline [b8(T3), b6(T1)] -> still outer.
          // What if we first create b7(T1) BEFORE b8? Let's just create 1 more T1 or distill b5..b6 -> b7(T2) AFTER creating one more T1!
          // Wait: right now timeline is [b3(T2), b4(T1), b5(T1), b6(T1)].
          // If we distill b4..b5 -> b7(T2), timeline is [b3(T2), b7(T2), b6(T1)].
          // Wait: b3(T2) and b7(T2) -> distill b3..b7 -> b8(T3)!
          // Let's do T2 -> T3 first!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `b4..b5 phase-3-4-distilled\n${makeSummaryOfTokens("tier2_b", 90, "Source: b4+b5.")}`,
                  },
                },
              ],
              usage: { promptTokens: 3300, cachedTokens: 3200, outputTokens: 80 },
            },
            {
              text: "Distilled b4..b5 into T2 b7.",
              usage: { promptTokens: 2900, cachedTokens: 2400, outputTokens: 20 },
            }
          );
          const t2bRes = await session.prompt("Distill b4..b5 into Tier 2 b7");
          expect(t2bRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

          // Now distill T2 blocks b3..b7 into Tier 3 b8!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `b3..b7 condensed-index\n${makeSummaryOfTokens("tier3_idx", 70, "Open objectives: [m0001] Deliver molt v1 with 3-tier hierarchy.")}`,
                  },
                },
              ],
              usage: { promptTokens: 3000, cachedTokens: 2900, outputTokens: 70 },
            },
            {
              text: "Condensed b3..b7 into Tier 3 b8.",
              usage: { promptTokens: 2600, cachedTokens: 2200, outputTokens: 20 },
            }
          );
          const t3Res = await session.prompt("Condense b3..b7 into Tier 3");
          expect(t3Res.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

          const afterT3Req = mockServer.requests.at(-1)!;
          const b8View = findFoldBlockInRequest(afterT3Req, "b8");
          expect(b8View).not.toBeNull();
          expect(b8View!.text).toContain("Tier 3");
          // 3-generation carry-forward of Open objectives & MEDIA REFS!
          expect(b8View!.text).toContain("Open objectives: [m0001]");
          expect(b8View!.text).toContain("https://cdn.example.com/specs/arch-v1.png");
          expect(b8View!.text).toContain("https://cdn.example.com/specs/arch-v2.png");

          // Non-contiguous internal higher-tier block rejection (V2-H1):
          // Timeline currently has [b8(T3), b6(T1)]. Let's fold a new T1 block b9, then rewrite? No:
          // To put a higher-tier block INSIDE [X..Y] where X and Y are T1:
          // We have b6(T1). Let's fold two more T1 blocks b9, b10, distill b9..b10 -> b11(T2),
          // then fold another T1 block b12 -> timeline becomes [b8(T3), b6(T1), b11(T2), b12(T1)]!
          // Requesting `b6..b12` has outputTier=2? Wait: b6 is T1, b12 is T1, b11 is T2 -> outputTier=2, b11.tier (2) <= 2.
          // To make an internal block strictly HIGHER than outputTier (block.tier > outputTier):
          // We need T3 inside a T1..T1 range! Easy: create a fresh tiny session or fold a T1 BEFORE b8?
          // Better: we already have b8(T3) and b6(T1) right after it! Wait: we can't insert before b8.
          // Let's test non-contiguous internal T3 sandwich in a clean 5-turn sub-session right below!
        }
      );

      // Sub-test: Non-contiguous internal higher-tier block rejection (`[b1(T1), b4(T2)...]` -> `[b1(T1), b_T3_mid, b_T1_right]` or `b1..b_right` crossing T3)
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
        },
        async (session) => {
          // 7 short turns so we can make [b1(T1), b2(T1), b3(T1), b4(T1), b5(T1), b6(T1)]
          for (let i = 1; i <= 7; i++) {
            mockServer.enqueue({
              text: `Reply ${i}: detailed analysis output for segment ${i}.`,
              usage: { promptTokens: 1000 + i * 200, cachedTokens: 1000, outputTokens: 20 },
            });
            await session.prompt(`Segment ${i} prompt payload with distinct content #${i}`);
          }
          const req = mockServer.requests.at(-1)!;
          // m0001 is pinned user 1; m0002 is reply 1;
          // Turn 2: m0003..m0004, Turn 3: m0005..m0006, Turn 4: m0007..m0008, Turn 5: m0009..m0010, Turn 6: m0011..m0012
          const fold5 = [
            "m0002..m0004 seg1",
            makeSummaryOfTokens("s1", 30),
            "",
            "m0005..m0006 seg2",
            makeSummaryOfTokens("s2", 30),
            "",
            "m0007..m0008 seg3",
            makeSummaryOfTokens("s3", 30),
            "",
            "m0009..m0010 seg4",
            makeSummaryOfTokens("s4", 30),
            "",
            "m0011..m0012 seg5",
            makeSummaryOfTokens("s5", 30),
          ].join("\n");
          expect(req.seq).toBe(7);

          // Fold b1..b5 (all T1)
          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: fold5 } }],
              usage: { promptTokens: 2600, cachedTokens: 2400, outputTokens: 120 },
            },
            { text: "Folded b1..b5." }
          );
          await session.prompt("Fold segments 1..5");

          // Distill b2..b3 -> b6(T2) and b4..b4? Wait: need 2 T2s to make T3, OR:
          // Actually for `b1..b5`, b1 is T1, b5 is T1, so outputTier = max(outer endpoints tier) + 1?
          // Let's distill b2..b3 -> b6(T2) AND we want a T3 in the middle!
          // Let's also fold seg6 -> wait: let's distill b2..b3 -> b6(T2), b4..b5 -> wait we need a T1 AFTER the T3!
          // Add one more segment so we have b1(T1), [b2,b3 -> b6(T2)], [b4,b5 -> b7(T2)], then b6..b7 -> b8(T3), and b9(T1) at the end!
          mockServer.enqueue({ text: "Seg 8 reply." });
          await session.prompt("Segment 8 prompt for trailing T1 block");
          mockServer.enqueue({ text: "Seg 9 buffer reply." });
          await session.prompt("Segment 9 buffer");

          const reqS8 = mockServer.requests.at(-1)!;
          const rS8 = extractRefFromWireMessage(reqS8, "Segment 8 prompt");
          const rS8Num = Number.parseInt(rS8.slice(1), 10);

          // Distill b2..b3 -> b6(T2), b4..b5 -> b7(T2), and fold Seg 8 -> b8(T1)
          const batchT2 = [
            "b2..b3 mid-a",
            makeSummaryOfTokens("mida", 30),
            "",
            "b4..b5 mid-b",
            makeSummaryOfTokens("midb", 30),
            "",
            `${rS8}..m${String(rS8Num + 1).padStart(4, "0")} tail-t1`,
            makeSummaryOfTokens("tailt1", 30),
          ].join("\n");
          mockServer.enqueue(
            { toolCalls: [{ name: "compress", arguments: { content: batchT2 } }] },
            { text: "Created b6(T2), b7(T2), b8(T1)." }
          );
          await session.prompt("Distill middle blocks and fold tail");

          // Distill b6..b7 -> b9(T3). Timeline is now: [b1(T1), b9(T3), b8(T1)]!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: { content: `b6..b7 mid-t3\n${makeSummaryOfTokens("midt3", 30)}` },
                },
              ],
            },
            { text: "Created b9(T3) sandwiched between b1(T1) and b8(T1)." }
          );
          await session.prompt("Condense b6..b7 into Tier 3");

          // Now attempt `b1..b8` (T1..T1 with internal T3 block b9 sandwiched inside!) -> MUST BE ATOMICALLY REJECTED!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: { content: `b1..b8 illegal-cross\n${makeSummaryOfTokens("bad", 30)}` },
                },
              ],
            },
            { text: "Handled rejection cleanly." }
          );
          const rejRes = await session.prompt("Attempt illegal cross-T3 distillation b1..b8");
          const rejTR = rejRes.toolResults.find((t) => t.toolName === "compress");
          expect(rejTR).toBeDefined();
          expect(rejTR!.isError).toBe(true);
          expect(rejTR!.text).toContain("Non-contiguous");
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #6: Mixed-Batch / Single Rewrite, blockId@revisionEntryId Cooling
  //          Guard, Multi-Step /molt undo, and 3-Tier Config + 4-Part Prompts
  // ==========================================================================
  test(
    "#6: Mixed-batch & single rewrite, blockId@revisionEntryId cooling guard, multi-step /molt undo, 3-tier config & 4-part prompt overrides",
    async () => {
      // Part A: 3-tier config cascade (XDG < project < MOLT_CONFIG; global -> provider -> model) + 4-part prompt override
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltXdgConfig: {
            nudgeGrowthTokens: 99999,
            prompts: { compressPhilosophy: "XDG_PHILOSOPHY_SHOULD_BE_OVERRIDDEN" },
          },
          moltProjectConfig: {
            nudgeGrowthTokens: 88888,
            prompts: { compressPhilosophy: "PROJECT_PHILOSOPHY_SHOULD_BE_OVERRIDDEN" },
          },
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            prompts: {
              compressPhilosophy: "GLOBAL_PHILOSOPHY_FALLBACK",
              tier1Rules: "CUSTOM_T1_RULE_MARKER_ALPHA",
              tier2DistillRules: "CUSTOM_T2_RULE_MARKER_BETA",
              tier3CondenseRules: "CUSTOM_T3_RULE_MARKER_GAMMA",
            },
            providers: {
              "mock-openai": {
                nudgeGrowthTokens: 30000,
                prompts: {
                  compressPhilosophy: "PROVIDER_PHILOSOPHY_MARKER",
                },
              },
            },
            models: {
              "mock-gpt-vision": {
                nudgeGrowthTokens: 2000,
                growthFloorTokens: 800,
                maxBreakevenTurnsNormal: 15.0,
                prompts: {
                  compressPhilosophy: "MODEL_LEVEL_CUSTOM_PHILOSOPHY_WIN",
                },
              },
            },
          },
          workFiles: {
            "cfg-data.txt": makePayload("CFG_DATA", 4000),
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "cfg-data.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read cfg-data.txt.",
              usage: { promptTokens: 6500, cachedTokens: 2000, outputTokens: 20 },
            },
            {
              text: "Checking overridden prompt nudge.",
              usage: { promptTokens: 6700, cachedTokens: 6500, outputTokens: 20 },
            }
          );
          await session.prompt("Read cfg-data.txt");
          await session.prompt("Next turn to trigger overridden nudge");

          const nudgeReq = mockServer.requests.at(-1)!;
          const nudge = findNudgeInRequest(nudgeReq);
          expect(nudge).not.toBeNull();
          expect(nudge!.text).toContain("MODEL_LEVEL_CUSTOM_PHILOSOPHY_WIN");
          expect(nudge!.text).toContain("CUSTOM_T1_RULE_MARKER_ALPHA");
          expect(nudge!.text).not.toContain("XDG_PHILOSOPHY");
          expect(nudge!.text).not.toContain("PROJECT_PHILOSOPHY");
        }
      );

      // Part B: Mixed-batch fold+rewrite atomic persistence, blockId@revisionEntryId cooling guard, & multi-step /molt undo
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 500,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 15.0,
          },
          workFiles: {
            "rw1.txt": `${makePayload("RW1_DATA", 2500)}\nAsset: https://cdn.example.com/rw-v0.png\n`,
            "rw2.txt": makePayload("RW2_DATA", 2500),
            "rw3.txt": makePayload("RW3_UNFOLDED_COOLING_PROBE", 3000),
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "rw1.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read rw1.",
              usage: { promptTokens: 5000, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Start rewrite test: read rw1.txt");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "rw2.txt" } }],
              usage: { promptTokens: 5200, cachedTokens: 5000, outputTokens: 20 },
            },
            {
              text: "Read rw2.",
              usage: { promptTokens: 8200, cachedTokens: 5200, outputTokens: 20 },
            }
          );
          await session.prompt("Now read rw2.txt");

          mockServer.enqueue({
            text: "Buffer before v0 fold.",
            usage: { promptTokens: 8300, cachedTokens: 8200, outputTokens: 20 },
          });
          await session.prompt("Buffer turn");

          const reqRef = mockServer.requests.at(-1)!;
          const r1 = extractRefFromWireMessage(reqRef, "RW1_DATA_START");
          const r1Num = Number.parseInt(r1.slice(1), 10);
          const r2 = extractRefFromWireMessage(reqRef, "RW2_DATA_START");
          const r2Num = Number.parseInt(r2.slice(1), 10);

          // Step 1: Create b1 (v0)
          const v0Summary = "TASK AS OF THIS BLOCK: V0_INITIAL_SUMMARY for rw1.txt with original baseline findings.";
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m${String(r1Num - 1).padStart(4, "0")}..m${String(r1Num + 1).padStart(4, "0")} topic-v0\n${v0Summary}`,
                  },
                },
              ],
              usage: { promptTokens: 8400, cachedTokens: 8300, outputTokens: 50 },
            },
            {
              text: "b1 v0 created.",
              usage: { promptTokens: 6000, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Fold rw1 into b1 v0");

          // Step 2: Mixed batch in ONE compress call: rewrite b1 -> v1 AND fold rw2 -> b2!
          const v1Summary = "TASK AS OF THIS BLOCK: V1_REWRITTEN_SUMMARY for rw1.txt plus detail added after review.";
          const mixedBatch = [
            `b1 topic-v1`,
            v1Summary,
            "",
            `m${String(r2Num - 1).padStart(4, "0")}..m${String(r2Num + 1).padStart(4, "0")} rw2-block`,
            "TASK AS OF THIS BLOCK: Folded rw2.txt data cleanly in the same atomic mixed batch.",
          ].join("\n");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: mixedBatch } }],
              // High stale promptTokens on the compress turn itself — V2-C2 guarantees
              // awaitingPostFoldUsage is NOT cleared on this turn because blockId@revisionEntryId changed!
              usage: { promptTokens: 15000, cachedTokens: 6000, outputTokens: 80 },
            },
            {
              text: "Mixed batch rewrite b1(v1) + fold b2 complete.",
              usage: { promptTokens: 3200, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          const mixedRes = await session.prompt("Mixed batch: rewrite b1 to v1 and fold rw2 into b2");
          expect(mixedRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

          // Verify cooling guard (V2-C2): the LLM call immediately following compress MUST NOT have a stale Nudge!
          const immediatelyAfterMixedReq = mockServer.requests.at(-1)!;
          expect(findNudgeInRequest(immediatelyAfterMixedReq)).toBeNull();
          const b1V1View = findFoldBlockInRequest(immediatelyAfterMixedReq, "b1");
          expect(b1V1View?.text).toContain("V1_REWRITTEN_SUMMARY");
          expect(b1V1View?.text).toContain("topic-v1");
          expect(b1V1View?.text).toContain("https://cdn.example.com/rw-v0.png");
          expect(findFoldBlockInRequest(immediatelyAfterMixedReq, "b2")).not.toBeNull();

          // Verify single atomic custom("molt") entry persisted BOTH blocks & rewrites!
          const { entries } = await session.getEntries();
          const moltEntries = extractMoltEntries(entries);
          const mixedEntry = moltEntries.find((e) => {
            const d = e.data as Record<string, unknown> | undefined;
            return (
              d?.op === "fold" &&
              Array.isArray(d.blocks) &&
              d.blocks.length === 1 &&
              Array.isArray(d.rewrites) &&
              d.rewrites.length === 1
            );
          });
          expect(mixedEntry).toBeDefined();

          // Step 3: Introduce a large UNFOLDED eligible range (rw3.txt ~3000 tok >= nudgeGrowthTokens 2000)
          // BEFORE doing a pure single rewrite b1 -> v2, so V2-C2 cooling guard is genuinely exercised!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "rw3.txt" } }],
              usage: { promptTokens: 3300, cachedTokens: 3100, outputTokens: 20 },
            },
            {
              text: "Read rw3.txt (kept unfolded to prove V2-C2 cooling guard on pure rewrite).",
              usage: { promptTokens: 6600, cachedTokens: 3300, outputTokens: 20 },
            }
          );
          await session.prompt("Read rw3.txt and leave unfolded");

          // Pure single rewrite b1 -> v2 (adding a new mediaRef while preserving v0 mediaRef union)
          const v2Summary =
            "TASK AS OF THIS BLOCK: V2_SECOND_REWRITE for rw1.txt referencing https://cdn.example.com/rw-v2.png cleanly.";
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: { content: `b1 topic-v2\n${v2Summary}` },
                },
              ],
              // High stale promptTokens on the rewrite turn itself — V2-C2 (`blockId@revisionEntryId`)
              // MUST keep `awaitingPostFoldUsage = true` despite rw3.txt (~3k tok) being eligible!
              usage: { promptTokens: 16000, cachedTokens: 3000, outputTokens: 50 },
            },
            {
              text: "Rewrote b1 to v2.",
              // Completing this post-rewrite turn releases `awaitingPostFoldUsage` and anchors ref=6700
              usage: { promptTokens: 6700, cachedTokens: 3000, outputTokens: 20 },
            }
          );
          const rwV2Res = await session.prompt("Rewrite b1 to v2");
          expect(rwV2Res.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);
          const afterV2Req = mockServer.requests.at(-1)!;
          // Cooling guard V2-C2 held despite rw3.txt (~3k tok) being foldable!
          expect(findNudgeInRequest(afterV2Req)).toBeNull();
          const b1V2View = findFoldBlockInRequest(afterV2Req, "b1");
          expect(b1V2View?.text).toContain("V2_SECOND_REWRITE");
          expect(b1V2View?.text).toContain("topic-v2");
          expect(b1V2View?.text).toContain("https://cdn.example.com/rw-v0.png");
          expect(b1V2View?.text).toContain("https://cdn.example.com/rw-v2.png");

          // Now that post-rewrite turn released awaitingPostFoldUsage (ref=6700), one growth turn
          // (+800 >= growthFloor 500) MUST fire <molt-nudge> targeting the eligible rw3.txt range!
          mockServer.enqueue({
            text: "Post-cooling growth turn #1.",
            usage: { promptTokens: 7600, cachedTokens: 6700, outputTokens: 20 },
          });
          await session.prompt("Post-cooling growth turn 1");
          mockServer.enqueue({
            text: "Post-cooling nudge observed.",
            usage: { promptTokens: 7800, cachedTokens: 7600, outputTokens: 20 },
          });
          await session.prompt("Post-cooling check for rw3.txt nudge");
          const postCoolingNudge = findNudgeInRequest(mockServer.requests.at(-1)!);
          expect(postCoolingNudge).not.toBeNull();
          expect(postCoolingNudge!.text).toContain("[FOLDABLE RANGES (Tier 1)]");

          // Step 4: Multi-step /molt undo b1 (v2 -> v1 -> v0 -> base rejection)
          const undo1 = await session.runSlashCommand("/molt undo b1");
          expect(extractSlashText(undo1)).toContain("b1");

          mockServer.enqueue({ text: "Check after undo #1." });
          await session.prompt("Verify b1 after first undo");
          const afterUndo1 = findFoldBlockInRequest(mockServer.requests.at(-1)!, "b1");
          expect(afterUndo1?.text).toContain("V1_REWRITTEN_SUMMARY");
          expect(afterUndo1?.text).toContain("topic-v1");
          expect(afterUndo1?.text).not.toContain("V2_SECOND_REWRITE");

          const undo2 = await session.runSlashCommand("/molt undo b1");
          expect(extractSlashText(undo2)).toContain("b1");

          mockServer.enqueue({ text: "Check after undo #2." });
          await session.prompt("Verify b1 after second undo");
          const afterUndo2 = findFoldBlockInRequest(mockServer.requests.at(-1)!, "b1");
          expect(afterUndo2?.text).toContain("V0_INITIAL_SUMMARY");
          expect(afterUndo2?.text).toContain("topic-v0");

          // 3rd undo at base revision must NOT append an invalid undo entry!
          const countBeforeUndo3 = extractMoltEntries((await session.getEntries()).entries).length;
          const undo3 = await session.runSlashCommand("/molt undo b1");
          expect(extractSlashText(undo3).length).toBeGreaterThan(0);
          const countAfterUndo3 = extractMoltEntries((await session.getEntries()).entries).length;
          expect(countAfterUndo3).toBe(countBeforeUndo3);
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #7: Tiered decompress (T3->T2->raw, inline + >10KB/image 0700/0600),
  //          search_folded (invalid regex fallback), molt_status, zero JSONL pollution
  // ==========================================================================
  test(
    "#7: Tiered decompress (T3->T2->raw, inline & >10KB/image 0700/0600 export), search_folded regex fallback, molt_status, lossless JSONL",
    async () => {
      const largeContent = makePayload("OVER_10KB_PAYLOAD", 3500); // > 14KB
      expect(largeContent.length).toBeGreaterThan(10_500);

      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
          workFiles: {
            "large.log": largeContent,
          },
        },
        async (session) => {
          // Turn 1: pinned root prompt
          mockServer.enqueue({ text: "Acknowledged root." });
          await session.prompt("Root prompt for Test #7");

          // Turn 2: short text with regex metacharacters + real 1x1 PNG image!
          mockServer.enqueue({ text: "Received error token and screenshot." });
          await session.prompt(
            "Observed crash signature ERR[42](fatal+crash) and attached screenshot.",
            { images: [makeTinyPngImage()] }
          );

          // Turn 3: read >10KB file
          mockServer.enqueue(
            { toolCalls: [{ name: "read", arguments: { path: "large.log" } }] },
            { text: "Read large.log." }
          );
          await session.prompt("Read large.log");

          // Turn 4 & 5: two more turns so we can build a T3 tower (b1, b2 -> b5(T2); b3, b4 -> b6(T2); b5..b6 -> b7(T3))
          mockServer.enqueue({ text: "Phase C result gamma." });
          await session.prompt("Phase C detail");
          mockServer.enqueue({ text: "Phase D result delta." });
          await session.prompt("Phase D detail");
          mockServer.enqueue({ text: "Buffer turn." });
          await session.prompt("Buffer turn for Test #7");

          const req = mockServer.requests.at(-1)!;
          const rImgUser = extractRefFromWireMessage(req, "ERR[42](fatal+crash)");
          const rImgNum = Number.parseInt(rImgUser.slice(1), 10);
          const rLargeTool = extractRefFromWireMessage(req, "OVER_10KB_PAYLOAD_START");
          const rLargeNum = Number.parseInt(rLargeTool.slice(1), 10);
          const rPhaseC = extractRefFromWireMessage(req, "Phase C detail");
          const rPhaseCNum = Number.parseInt(rPhaseC.slice(1), 10);
          const rPhaseD = extractRefFromWireMessage(req, "Phase D detail");
          const rPhaseDNum = Number.parseInt(rPhaseD.slice(1), 10);

          // Fold b1 (short+image), b2 (large >10KB), b3 (phase C), b4 (phase D)
          const fold4 = [
            `${rImgUser}..m${String(rImgNum + 1).padStart(4, "0")} crash-img`,
            makeSummaryOfTokens("crash_img", 35),
            "",
            `m${String(rLargeNum - 1).padStart(4, "0")}..m${String(rLargeNum + 1).padStart(4, "0")} large-log`,
            makeSummaryOfTokens("large_log", 35),
            "",
            `${rPhaseC}..m${String(rPhaseCNum + 1).padStart(4, "0")} phase-c`,
            makeSummaryOfTokens("phase_c", 35),
            "",
            `${rPhaseD}..m${String(rPhaseDNum + 1).padStart(4, "0")} phase-d`,
            makeSummaryOfTokens("phase_d", 35),
          ].join("\n");

          mockServer.enqueue(
            { toolCalls: [{ name: "compress", arguments: { content: fold4 } }] },
            { text: "Folded b1..b4." }
          );
          await session.prompt("Fold b1..b4");

          // Distill b1..b2 -> b5(T2) & b3..b4 -> b6(T2)
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: [
                      `b1..b2 t2-left\n${makeSummaryOfTokens("t2_left", 35)}`,
                      `b3..b4 t2-right\n${makeSummaryOfTokens("t2_right", 35)}`,
                    ].join("\n\n"),
                  },
                },
              ],
            },
            { text: "Distilled T2 b5 & b6." }
          );
          await session.prompt("Distill to T2");

          // Condense b5..b6 -> b7(T3)
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: { content: `b5..b6 t3-top\n${makeSummaryOfTokens("t3_top", 35)}` },
                },
              ],
            },
            { text: "Condensed T3 b7." }
          );
          await session.prompt("Condense to T3");

          // Capture wire request BEFORE calling search_folded / molt_status / decompress
          mockServer.enqueue({ text: "Baseline turn with b7 active." });
          await session.prompt("Baseline check");
          const preInspectReq = mockServer.requests.at(-1)!;
          const b7Before = findFoldBlockInRequest(preInspectReq, "b7");
          expect(b7Before).not.toBeNull();

          // Call search_folded (invalid regex + literal metacharacters), molt_status,
          // tiered decompress(b7, full:false), inline decompress(b3), and full decompress(b7, full:true)!
          mockServer.enqueue(
            {
              toolCalls: [
                { name: "search_folded", arguments: { query: "[unclosed(regex" } },
                { name: "search_folded", arguments: { query: "ERR[42](fatal+crash)" } },
                { name: "molt_status", arguments: { scope: "all" } },
                { name: "decompress", arguments: { target: "b7", full: false } },
                { name: "decompress", arguments: { target: "b3", full: true } },
                { name: "decompress", arguments: { target: "b7", full: true } },
              ],
            },
            { text: "All inspection tools completed." }
          );
          const inspectRes = await session.prompt("Inspect folded blocks");

          const searchBad = inspectRes.toolResults[0]!;
          expect(searchBad.isError).toBe(false);

          const searchLiteral = inspectRes.toolResults[1]!;
          expect(searchLiteral.isError).toBe(false);
          expect(searchLiteral.text).toContain("ERR[42](fatal+crash)");

          const statusRes = inspectRes.toolResults[2]!;
          expect(statusRes.isError).toBe(false);
          expect(statusRes.text).toContain("b7");

          // Tiered decompress(b7, full: false) returns child T2 block summaries (b5 & b6), NOT raw >10KB dump
          const decompTiered = inspectRes.toolResults[3]!;
          expect(decompTiered.isError).toBe(false);
          expect(decompTiered.text).toContain("b5");
          expect(decompTiered.text).toContain("b6");
          expect(decompTiered.text).not.toContain("OVER_10KB_PAYLOAD_START");

          // Short block decompress(b3, full: true) returns inline raw content
          const decompInline = inspectRes.toolResults[4]!;
          expect(decompInline.isError).toBe(false);
          expect(decompInline.text).toContain("Phase C detail");
          expect(decompInline.text).toContain("Phase C result gamma.");

          // Large + image decompress(b7, full: true) exports >10KB & image safely with 0700 dir / 0600 files!
          // Note: omp v19.4.8 may transcode uploaded PNGs to image/webp before persistence, so accept any safe MIME-whitelisted image ext.
          const decompFull = inspectRes.toolResults[5]!;
          expect(decompFull.isError).toBe(false);
          const exportedPaths = decompFull.text.match(/\/[^\s"'`)]+\.(?:txt|md|log|png|jpg|jpeg|webp|gif)/gi) ?? [];
          expect(exportedPaths.length).toBeGreaterThanOrEqual(2);
          const imgExport = exportedPaths.find((p) => /\.(?:png|webp|jpg|jpeg|gif)$/i.test(p));
          expect(imgExport).toBeDefined();

          for (const filePath of exportedPaths) {
            expect(fs.existsSync(filePath)).toBe(true);
            const fileMode = fs.statSync(filePath).mode & 0o777;
            expect(fileMode).toBe(0o600);
            const dirMode = fs.statSync(path.dirname(filePath)).mode & 0o777;
            expect(dirMode).toBe(0o700);
          }

          // Verify exported text file matches raw >10KB content losslessly!
          const txtExport = exportedPaths.find((p) => p.endsWith(".txt"));
          expect(txtExport).toBeDefined();
          const exportedText = fs.readFileSync(txtExport!, "utf-8");
          expect(exportedText).toContain("OVER_10KB_PAYLOAD_START");
          expect(exportedText).toContain("OVER_10KB_PAYLOAD_END");
          expect(exportedText).toContain("ERR[42](fatal+crash)");

          // Verify b7 remains 100% active & 100.0% byte-identical in subsequent wire request!
          const postInspectReq = mockServer.requests.at(-1)!;
          assertPrefixByteIdentical(
            preInspectReq,
            postInspectReq,
            extractWireMessages(preInspectReq).length,
            { label: "T7 b7-unchanged-after-decompress" }
          );

          // Verify JSONL on disk has ZERO pollution ([mXXXX], <molt-nudge>, [Folded Context)
          const jsonlEntries = session.readSessionJsonlEntries();
          const rawMsgEntries = jsonlEntries.filter((e) => e.type === "message");
          expect(rawMsgEntries.length).toBeGreaterThan(5);
          for (const entry of rawMsgEntries) {
            const msg = entry.message as Record<string, unknown> | undefined;
            if (!msg) continue;
            const text = extractMessageText(msg);
            if (msg.role === "user") {
              expect(text).not.toMatch(/^\[m\d+\]/);
              expect(text).not.toContain("<molt-nudge>");
              expect(text).not.toContain("[Folded Context ");
            }
          }
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #8: Cross-Model / Cross-Protocol Switching (Vision -> Text -> Responses -> Anthropic)
  // ==========================================================================
  test(
    "#8: Cross-model & cross-protocol switch (Vision -> Text -> Responses -> Anthropic) with zero anchor drift",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
        },
        async (session) => {
          // 1. Vision model (OpenAI Completions) with multimodal image
          mockServer.enqueue({ text: "Saw image on vision model." });
          await session.prompt("Turn 1 vision with image", {
            images: [makeTinyPngImage()],
          });

          mockServer.enqueue({ text: "Turn 2 work done." });
          await session.prompt("Turn 2 text work");

          mockServer.enqueue({ text: "Turn 3 buffer." });
          await session.prompt("Turn 3 buffer");

          // Fold Turn 2 (m0003..m0004) into b1
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m0003..m0004 vision-fold\n${makeSummaryOfTokens("cross_proto_b1", 30)}`,
                  },
                },
              ],
            },
            { text: "Folded b1 on Vision." }
          );
          const fold8b1 = await session.prompt("Fold Turn 2 on Vision");
          expect(fold8b1.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

          // 2. Switch to Text-Only model (triggers omp vision-guard downstream of context hook!)
          await session.setModel("mock-openai", "mock-gpt-text");
          mockServer.enqueue({ text: "Turn 5 on text-only model." });
          await session.prompt("Turn 5 after vision->text switch");
          const reqTextOnly = mockServer.requests.at(-1)!;
          expect(reqTextOnly.protocol).toBe("openai-completions");
          expect(findFoldBlockInRequest(reqTextOnly, "b1")).not.toBeNull();
          expect(extractRefFromWireMessage(reqTextOnly, "Turn 5 after vision->text switch")).toMatch(
            /^m\d+$/
          );

          // 3. Switch to OpenAI Responses protocol & fold b2
          await session.setModel("mock-responses", "mock-gpt-responses");
          mockServer.enqueue({ text: "Turn 6 on OpenAI Responses." });
          await session.prompt("Turn 6 on Responses");

          const reqResp1 = mockServer.requests.at(-1)!;
          expect(reqResp1.protocol).toBe("openai-responses");
          expect(findFoldBlockInRequest(reqResp1, "b1")).not.toBeNull();
          const rT5 = extractRefFromWireMessage(reqResp1, "Turn 5 after vision->text switch");
          const rT5Num = Number.parseInt(rT5.slice(1), 10);

          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `${rT5}..m${String(rT5Num + 1).padStart(4, "0")} resp-fold\n${makeSummaryOfTokens("cross_proto_b2", 30)}`,
                  },
                },
              ],
            },
            { text: "Folded b2 on Responses." }
          );
          await session.prompt("Fold Turn 5 on Responses");
          const reqResp2 = mockServer.requests.at(-1)!;
          expect(findFoldBlockInRequest(reqResp2, "b1")).not.toBeNull();
          expect(findFoldBlockInRequest(reqResp2, "b2")).not.toBeNull();

          // 4. Switch to Anthropic Messages protocol
          await session.setModel("mock-anthropic", "mock-claude");
          mockServer.enqueue({ text: "Turn 8 on Anthropic." });
          await session.prompt("Turn 8 on Anthropic after 4-model tour");

          const reqAnth = mockServer.requests.at(-1)!;
          expect(reqAnth.protocol).toBe("anthropic-messages");
          expect(findFoldBlockInRequest(reqAnth, "b1")).not.toBeNull();
          expect(findFoldBlockInRequest(reqAnth, "b2")).not.toBeNull();
          assertAssistantsHaveNoRefStamp(reqAnth);
          const bp = findAnthropicCacheControlIndices(reqAnth);
          expect(bp.messageBreakpointIndices.length).toBeGreaterThanOrEqual(1);
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #9: Session Tree /rewind (navigate_tree / branch) & --resume Cold Start
  // ==========================================================================
  test(
    "#9: Session tree navigate_tree / branch rewind & --resume cold restart with 100% zero-drift recovery",
    async () => {
      mockServer.reset();
      let session = await OmpRpcSession.start({
        mockServer,
        model: "mock-openai/mock-gpt-vision",
        moltEnvConfig: {
          nudgeGrowthTokens: 50000,
          preserveRecentMessages: 1,
          preserveRecentTokens: 5,
        },
      });

      try {
        // Turn 1..3
        mockServer.enqueue({ text: "Reply 1." });
        await session.prompt("Tree Turn 1");
        mockServer.enqueue({ text: "Reply 2 alpha-raw." });
        await session.prompt("Tree Turn 2 alpha-raw");
        mockServer.enqueue({ text: "Reply 3." });
        await session.prompt("Tree Turn 3");

        const beforeFold1Leaf = (await session.getEntries()).leafId!;
        expect(beforeFold1Leaf).toBeTruthy();

        // Fold b1 (Turn 2)
        mockServer.enqueue(
          {
            toolCalls: [
              {
                name: "compress",
                arguments: {
                  content: `m0003..m0004 tree-b1\n${makeSummaryOfTokens("tree_b1", 30)}`,
                },
              },
            ],
          },
          { text: "Folded b1." }
        );
        const fold9b1 = await session.prompt("Fold tree b1");
        expect(fold9b1.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

        const afterFold1Leaf = (await session.getEntries()).leafId!;

        // Turn 5..6 + Fold b2
        mockServer.enqueue({ text: "Reply 5 beta-raw." });
        await session.prompt("Tree Turn 5 beta-raw");
        mockServer.enqueue({ text: "Reply 6." });
        await session.prompt("Tree Turn 6");

        const reqPreB2 = mockServer.requests.at(-1)!;
        const rT5 = extractRefFromWireMessage(reqPreB2, "Tree Turn 5 beta-raw");
        const rT5Num = Number.parseInt(rT5.slice(1), 10);

        mockServer.enqueue(
          {
            toolCalls: [
              {
                name: "compress",
                arguments: {
                  content: `${rT5}..m${String(rT5Num + 1).padStart(4, "0")} tree-b2\n${makeSummaryOfTokens("tree_b2", 30)}`,
                },
              },
            ],
          },
          { text: "Folded b2." }
        );
        await session.prompt("Fold tree b2");
        const latestLeaf = (await session.getEntries()).leafId!;

        // 1. navigateTree back to beforeFold1Leaf -> BOTH b1 & b2 gone, alpha-raw restored!
        await session.navigateTree(beforeFold1Leaf, false);
        mockServer.enqueue({ text: "Reply on rewound pre-b1 branch." });
        await session.prompt("Check rewound pre-b1");
        const reqRewound0 = mockServer.requests.at(-1)!;
        expect(findFoldBlockInRequest(reqRewound0, "b1")).toBeNull();
        expect(findFoldBlockInRequest(reqRewound0, "b2")).toBeNull();
        expect(
          inspectWireMessages(reqRewound0).some((m) => m.text.includes("Tree Turn 2 alpha-raw"))
        ).toBe(true);

        // 2. navigateTree to afterFold1Leaf -> b1 ACTIVE, b2 GONE!
        await session.navigateTree(afterFold1Leaf, false);
        mockServer.enqueue({ text: "Reply on after-b1 branch." });
        await session.prompt("Check after-b1");
        const reqRewound1 = mockServer.requests.at(-1)!;
        expect(findFoldBlockInRequest(reqRewound1, "b1")).not.toBeNull();
        expect(findFoldBlockInRequest(reqRewound1, "b2")).toBeNull();

        // 3. navigateTree forward to latestLeaf -> BOTH b1 & b2 ACTIVE!
        await session.navigateTree(latestLeaf, false);
        mockServer.enqueue({ text: "Reply on restored latest branch." });
        await session.prompt("Check latest branch");
        const reqLatest = mockServer.requests.at(-1)!;
        expect(findFoldBlockInRequest(reqLatest, "b1")).not.toBeNull();
        expect(findFoldBlockInRequest(reqLatest, "b2")).not.toBeNull();

        // 4. Cold-start --resume with brand new omp process!
        session = await session.restartWithResume({ omitModel: false });
        mockServer.enqueue({ text: "Reply after cold --resume." });
        await session.prompt("Check after cold --resume");
        const reqResumed = mockServer.requests.at(-1)!;
        const b1Resumed = findFoldBlockInRequest(reqResumed, "b1");
        const b2Resumed = findFoldBlockInRequest(reqResumed, "b2");
        expect(b1Resumed).not.toBeNull();
        expect(b2Resumed).not.toBeNull();
        expect(b1Resumed!.text).toBe(findFoldBlockInRequest(reqLatest, "b1")!.text);
        expect(b2Resumed!.text).toBe(findFoldBlockInRequest(reqLatest, "b2")!.text);

        // 5. branch(afterFold1Leaf) into new branched session file -> inherits b1, drops b2!
        const branchEntries = (await session.getEntries()).entries;
        const userEntryAfterB1 = branchEntries.find(
          (e) =>
            e.type === "message" &&
            (e.message as Record<string, unknown> | undefined)?.role === "user" &&
            extractMessageText(e.message).includes("Tree Turn 5 beta-raw")
        );
        expect(userEntryAfterB1).toBeDefined();
        await session.branch(String(userEntryAfterB1!.id));
        mockServer.enqueue({ text: "Reply in branched session." });
        await session.prompt("Check branched session");
        const reqBranched = mockServer.requests.at(-1)!;
        expect(findFoldBlockInRequest(reqBranched, "b1")).not.toBeNull();
        expect(findFoldBlockInRequest(reqBranched, "b2")).toBeNull();
      } finally {
        await session.cleanup();
      }
    },
    60_000
  );

  // ==========================================================================
  // Test #10: omp compaction Interception + supersedeReads / dropUseless All-ON
  // ==========================================================================
  test(
    "#10: omp compaction veto (no ctx.abort) + supersedeReads & dropUseless all-ON synergy + decompress forward pointer",
    async () => {
      const targetContent = makePayload("TARGET_FILE_BODY", 400);

      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          compaction: {
            enabled: true,
            supersedeReads: true,
            dropUseless: true,
            thresholdTokens: 12_000,
            keepRecentTokens: 2_000,
          },
          extraExtensionsAfter: [FIXTURE_TEST_TOOLS_EXT],
          tools: [
            "read",
            "bash",
            "grep",
            "compress",
            "decompress",
            "search_folded",
            "molt_status",
            "useless_probe",
          ],
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 50,
          },
          workFiles: {
            "target.ts": targetContent,
          },
        },
        async (session) => {
          // Turn 1: Read target.ts (old read) + useless_probe (marked useless: true)
          mockServer.enqueue(
            {
              toolCalls: [
                { name: "read", arguments: { path: "target.ts" } },
                { name: "useless_probe", arguments: { query: "nonexistent" } },
              ],
              usage: { promptTokens: 4000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Completed initial read of target.ts and probe.",
              // Report 185k / 200k (> 85% threshold) so omp's REAL auto_compaction_start fires and gets vetoed!
              usage: { promptTokens: 185000, cachedTokens: 4000, outputTokens: 20 },
            }
          );
          const turn1Res = await session.prompt("Turn 1: read target.ts and run useless_probe");
          expect(turn1Res.assistantMessages.length).toBeGreaterThanOrEqual(2);
          // Must NOT be aborted by ctx.abort()!
          expect(turn1Res.assistantMessages.at(-1)?.stopReason).not.toBe("aborted");

          // Verify real omp auto_compaction_start fired AND was cleanly vetoed by session_before_compact!
          const autoCompStart = session.allEvents.find((e) => e.type === "auto_compaction_start");
          const autoCompEnd = session.allEvents.find((e) => e.type === "auto_compaction_end");
          expect(autoCompStart).toBeDefined();
          expect(autoCompEnd).toBeDefined();
          expect(autoCompEnd!.aborted).toBe(true);
          const entriesAfterT1 = (await session.getEntries()).entries;
          expect(entriesAfterT1.some((e) => e.type === "compaction")).toBe(false);

          // Turn 2: Read target.ts AGAIN (with ~22k System+Tools overhead: billed=27k vs rendered~1.5k)
          // so omp's real supersedeReads prunes Turn 1's read and dropUseless prunes Turn 1's useless_probe!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "target.ts" } }],
              usage: { promptTokens: 26000, cachedTokens: 20000, outputTokens: 20 },
            },
            {
              text: "Re-read target.ts successfully.",
              usage: { promptTokens: 27000, cachedTokens: 25000, outputTokens: 20 },
            }
          );
          await session.prompt("Turn 2: re-read target.ts");

          // Turn 3: buffer turn (runs context watermark calibration with newly pruned entry IDs!)
          mockServer.enqueue({
            text: "Turn 3 buffer.",
            usage: { promptTokens: 27200, cachedTokens: 26500, outputTokens: 20 },
          });
          await session.prompt("Turn 3: check after pruning");

          // V2-H3 Watermark overhead compensation check:
          // Even though supersedeReads + dropUseless pruned Turn 1, `/molt status` Watermark MUST retain
          // System+Tools overhead (~25k), NOT cliff-drop down to raw renderedEstimate (~1-2k)!
          const statusAfterPrune = extractSlashText(
            await session.runSlashCommand("/molt status")
          );
          const wmMatch = statusAfterPrune.match(/Watermark:\s*~(\d+(?:\.\d+)?)([KM]?)\s*tok/i);
          expect(wmMatch).not.toBeNull();
          const wmVal =
            Number.parseFloat(wmMatch![1]!) *
            (wmMatch![2]?.toUpperCase() === "M"
              ? 1_000_000
              : wmMatch![2]?.toUpperCase() === "K"
                ? 1_000
                : 1);
          expect(wmVal).toBeGreaterThanOrEqual(20_000);

          // Verify BOTH real omp supersedeReads AND dropUseless pruning occurred on Turn 1!
          const entriesAfterT3 = (await session.getEntries()).entries;
          const readResults = entriesAfterT3.filter(
            (e) =>
              e.type === "message" &&
              (e.message as Record<string, unknown> | undefined)?.role === "toolResult" &&
              (e.message as Record<string, unknown> | undefined)?.toolName === "read"
          );
          expect(readResults.length).toBe(2);
          const firstReadMsg = readResults[0]!.message as Record<string, unknown>;
          const secondReadMsg = readResults[1]!.message as Record<string, unknown>;
          expect(firstReadMsg.prunedAt).toBeDefined();
          expect(extractMessageText(firstReadMsg)).toContain("Superseded");
          expect(secondReadMsg.prunedAt).toBeUndefined();

          const uselessResults = entriesAfterT3.filter(
            (e) =>
              e.type === "message" &&
              (e.message as Record<string, unknown> | undefined)?.role === "toolResult" &&
              (e.message as Record<string, unknown> | undefined)?.toolName === "useless_probe"
          );
          expect(uselessResults.length).toBe(1);
          const uselessMsg = uselessResults[0]!.message as Record<string, unknown>;
          expect(uselessMsg.useless).toBe(true);
          expect(uselessMsg.prunedAt).toBeDefined();
          expect(extractMessageText(uselessMsg)).toContain("Uneventful result elided");

          // Still zero omp compaction entries!
          expect(entriesAfterT3.some((e) => e.type === "compaction")).toBe(false);

          // Fold Turn 1 (containing pruned old read) into b1, AND fold Turn 2 (containing latest unpruned read) into b2!
          const reqBeforeFold = mockServer.requests.at(-1)!;
          const rNewRead = extractRefFromWireMessage(reqBeforeFold, "TARGET_FILE_BODY_START");
          const rNewReadNum = Number.parseInt(rNewRead.slice(1), 10);
          // Turn 1 tool group starts at m0002 (after pinned m0001) and covers assistant + 2 toolResults + assistant reply (m0002..m0005)
          const rTurn2User = extractRefFromWireMessage(reqBeforeFold, "Turn 2: re-read target.ts");
          const rTurn2Num = Number.parseInt(rTurn2User.slice(1), 10);

          const foldBatch = [
            `m0002..m${String(rTurn2Num - 1).padStart(4, "0")} old-pruned-read`,
            makeSummaryOfTokens("pruned_old", 30),
            "",
            `${rTurn2User}..m${String(rNewReadNum + 1).padStart(4, "0")} newer-unpruned-read`,
            makeSummaryOfTokens("unpruned_new", 30),
          ].join("\n");

          mockServer.enqueue(
            {
              toolCalls: [{ name: "compress", arguments: { content: foldBatch } }],
              usage: { promptTokens: 27300, cachedTokens: 26500, outputTokens: 80 },
            },
            {
              text: "Folded b1 (with pruned read) and b2 (with latest read).",
              usage: { promptTokens: 5000, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          const foldRes = await session.prompt("Fold pruned turn 1 into b1 and turn 2 into b2");
          expect(foldRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

          // Now decompress("b1", full: true) -> MUST detect prunedAt on Turn 1's read, parse toolCall.arguments.path ("target.ts"),
          // and append forward pointer note pointing to latest unpruned read (rNewRead) inside block b2!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "decompress", arguments: { target: "b1", full: true } }],
              usage: { promptTokens: 5200, cachedTokens: 4800, outputTokens: 30 },
            },
            {
              text: "Inspected b1 with forward pointer.",
              usage: { promptTokens: 5600, cachedTokens: 5100, outputTokens: 20 },
            }
          );
          const decRes = await session.prompt("Decompress b1 to check forward pointer");
          const decTR = decRes.toolResults.find((t) => t.toolName === "decompress");
          expect(decTR).toBeDefined();
          expect(decTR!.isError).toBe(false);
          expect(decTR!.text).toContain("molt note");
          expect(decTR!.text).toContain("target.ts");
          expect(decTR!.text).toContain(rNewRead);
          expect(decTR!.text).toContain("b2");

          // Manual `/compact` (via RPC `compact`) MUST be allowed through `session_before_compact`!
          mockServer.enqueue({ text: "Manual compaction summary allowed by molt." });
          const manualCompactResp = await session.compact("preserve key facts");
          expect(manualCompactResp.success).toBe(true);
          const entriesAfterManualCompact = (await session.getEntries()).entries;
          expect(entriesAfterManualCompact.some((e) => e.type === "compaction")).toBe(true);
        }
      );

      // Part B: Custom `methodOrder: ["shake"]` emits one-time warning notification and NEVER calls ctx.abort()!
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          enableRpcUi: true,
          compaction: {
            enabled: true,
            supersedeReads: false,
            dropUseless: false,
            thresholdTokens: 12_000,
            keepRecentTokens: 200,
            methodOrder: ["shake"],
          },
          workFiles: {
            "shake-file.txt": makePayload("SHAKE_DATA", 600),
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "shake-file.txt" } }],
              usage: { promptTokens: 5000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read shake-file.txt without abort.",
              usage: { promptTokens: 185000, cachedTokens: 180000, outputTokens: 20 },
            },
            {
              text: "Second turn also succeeds without abort or duplicate warning.",
              usage: { promptTokens: 186000, cachedTokens: 180000, outputTokens: 20 },
            }
          );
          const r1 = await session.prompt("Turn 1 under shake methodOrder");
          const r2 = await session.prompt("Turn 2 under shake methodOrder");
          expect(r1.assistantMessages.at(-1)?.stopReason).not.toBe("aborted");
          expect(r2.assistantMessages.at(-1)?.stopReason).not.toBe("aborted");

          const shakeStarts = session.allEvents.filter(
            (e) => e.type === "auto_compaction_start" && e.action === "shake"
          );
          expect(shakeStarts.length).toBeGreaterThanOrEqual(1);

          const shakeWarnings = session.allEvents.filter(
            (e) =>
              e.type === "extension_ui_request" &&
              e.method === "notify" &&
              typeof e.message === "string" &&
              e.message.includes('"shake"')
          );
          // Emitted ONCE (deduplicated via shakeWarned) with warning severity!
          expect(shakeWarnings.length).toBe(1);
          expect(shakeWarnings[0]!.notifyType).toBe("warning");
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #11: Overflow HTTP 400 Passthrough + Malformed Range Rejection +
  //           3-Strike Circuit Breaker (and Emergency Rescue / Unlock)
  // ==========================================================================
  test(
    "#11: Context overflow HTTP 400 passthrough + malformed compress atomic rejection + 3-strike circuit breaker",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            contextWindowOverride: 20_000,
            nudgeGrowthTokens: 1500,
            growthFloorTokens: 500,
            minPressureBenefitTokens: 1000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 100,
            maxBreakevenTurnsNormal: 20.0,
            requireUsageSampleForPressure: false,
          },
          workFiles: {
            "overflow-data.txt": makePayload("CB_PAYLOAD", 3000),
          },
        },
        async (session) => {
          await session.setAutoRetry(false);

          // Build foldable work first
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "overflow-data.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read overflow-data.txt.",
              usage: { promptTokens: 5500, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Read overflow-data.txt");

          // Part A: Upstream HTTP 400 context overflow -> passes straight through cleanly!
          mockServer.enqueue({
            status: 400,
            errorBody: {
              error: {
                type: "invalid_request_error",
                code: "context_length_exceeded",
                message: "This model's maximum context length is 20000 tokens.",
              },
            },
          });
          const err400Res = await session.prompt("Trigger overflow 400");
          const errMsg = err400Res.assistantMessages.at(-1);
          expect(errMsg?.stopReason).toBe("error");
          expect(String(errMsg?.errorMessage ?? JSON.stringify(err400Res.events))).toContain(
            "maximum context length"
          );

          // Recover with a normal success turn (clears nudgeHoldUntilSuccess)
          mockServer.enqueue({
            text: "Recovered from 400.",
            usage: { promptTokens: 6000, cachedTokens: 5000, outputTokens: 20 },
          });
          await session.prompt("Continue after 400");

          // Part B: 3 consecutive malformed compress calls -> all atomically rejected, ZERO molt entries written, trips circuit breaker!
          const moltBefore = extractMoltEntries((await session.getEntries()).entries).length;
          mockServer.enqueue(
            {
              toolCalls: [
                { name: "compress", arguments: { content: "m9999..m0001 reversed\nInvalid reversed range summary text over fifty characters long." } },
              ],
              usage: { promptTokens: 6200, cachedTokens: 5500, outputTokens: 30 },
            },
            {
              toolCalls: [
                { name: "compress", arguments: { content: "m0001..m0002 pinned\nTargeting pinned first human message m0001 which must fail atomically." } },
              ],
              usage: { promptTokens: 6400, cachedTokens: 5500, outputTokens: 30 },
            },
            {
              toolCalls: [
                { name: "compress", arguments: { content: "m0002..m0004 too-short\ntiny" } },
              ],
              usage: { promptTokens: 6600, cachedTokens: 5500, outputTokens: 30 },
            },
            {
              text: "Three bad compress calls rejected.",
              usage: { promptTokens: 8000, cachedTokens: 5500, outputTokens: 20 },
            }
          );
          const badRes = await session.prompt("Issue 3 malformed compress attempts");
          expect(badRes.toolResults.length).toBe(3);
          expect(badRes.toolResults.every((t) => t.isError === true)).toBe(true);
          expect(extractMoltEntries((await session.getEntries()).entries).length).toBe(moltBefore);

          // Circuit breaker is now TRIPPED -> normal growth turn MUST NOT emit <molt-nudge>!
          mockServer.enqueue({
            text: "Normal growth turn while CB tripped.",
            usage: { promptTokens: 12000, cachedTokens: 8000, outputTokens: 20 },
          });
          await session.prompt("Normal turn while breaker tripped");
          expect(findNudgeInRequest(mockServer.requests.at(-1)!)).toBeNull();

          // Emergency rescue (>= 95% of 20k = 19k+): grants ONE single emergency rescue Nudge!
          mockServer.enqueue({
            text: "Escalating usage to 96%.",
            usage: { promptTokens: 19300, cachedTokens: 12000, outputTokens: 20 },
          });
          await session.prompt("Push to 96% usage");

          mockServer.enqueue({
            text: "Received single emergency rescue nudge.",
            usage: { promptTokens: 19400, cachedTokens: 19000, outputTokens: 20 },
          });
          await session.prompt("Check emergency rescue nudge");
          const rescueNudge = findNudgeInRequest(mockServer.requests.at(-1)!);
          expect(rescueNudge).not.toBeNull();
          expect(rescueNudge!.text).toContain("very close to the model limit");
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #12: Single-Prompt Long Tool Chain Folding + Assistant-Turn Aging +
  //           Anti-Double-Fire Nudge Protection (Genuine Pressure Cooling Guard)
  // ==========================================================================
  test(
    "#12: Single-prompt long tool chain folds mid-run, ages b1 from young->old, and prevents double-firing Nudge",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            contextWindowOverride: 20_000,
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 800,
            minPressureBenefitTokens: 2000,
            maxContextLimitPct: 0.85,
            requireUsageSampleForPressure: false,
            promotionThreshold: 5,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 20.0,
            maxBreakevenTurnsPressure: 25.0,
          },
          workFiles: {
            "step1.txt": makePayload("CHAIN_STEP_1", 3500),
            "step1b.txt": makePayload("CHAIN_STEP_1B", 3500),
            "step2.txt": "step2 small result\n",
            "step3.txt": "step3 small result\n",
            "step4.txt": "step4 small result\n",
            "step5.txt": "step5 small result\n",
            "step6.txt": "step6 small result\n",
          },
        },
        async (session) => {
          // ONE single user prompt driving a 10-step autonomous tool chain!
          // Turn 0: read step1.txt (3.5k tok)
          // Turn 1: read step1b.txt (3.5k tok) -> pushes usage into 88% pressure zone!
          // Turn 2: read step2.txt -> pressure Nudge FIRES (both step1 & step1b eligible = 7k tok >= 2k!)
          // Turn 3: compress ONLY step1.txt (m0002..m0003) -> b1, leaving step1b.txt (~3.5k tok >= 2k)
          //         STILL unfolded while compress turn reports 18.2k (91% pressure)!
          // Turn 4 (Request 4): awaitingPostFoldUsage cooling guard MUST block double-firing Nudge
          //         even though 3.5k tok of step1b.txt is still eligible at 91% pressure!
          // Turn 4..8: 5 sequential read calls (5 non-pure-compress assistant turns!)
          // Turn 9: molt_status -> verify b1 aged from young -> old within the SAME single prompt!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "step1.txt" } }],
              usage: { promptTokens: 5000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step1b.txt" } }],
              usage: { promptTokens: 17_600, cachedTokens: 5000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step2.txt" } }],
              usage: { promptTokens: 18_000, cachedTokens: 17_000, outputTokens: 20 },
            },
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m0002..m0003 step1-fold\n${makeSummaryOfTokens("chain_b1", 35)}`,
                  },
                },
              ],
              // Stale high pressure usage on the compress turn itself -> C2-bis MUST hold cooling guard!
              usage: { promptTokens: 18_200, cachedTokens: 17_500, outputTokens: 50 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step3.txt" } }],
              usage: { promptTokens: 14_000, cachedTokens: 5000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step4.txt" } }],
              usage: { promptTokens: 14_100, cachedTokens: 13_800, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step5.txt" } }],
              usage: { promptTokens: 14_200, cachedTokens: 13_900, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step6.txt" } }],
              usage: { promptTokens: 14_300, cachedTokens: 14_000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "step2.txt" } }],
              usage: { promptTokens: 14_400, cachedTokens: 14_100, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "molt_status", arguments: { scope: "blocks" } }],
              usage: { promptTokens: 14_500, cachedTokens: 14_200, outputTokens: 20 },
            },
            {
              text: "Single-prompt autonomous tool chain complete.",
              usage: { promptTokens: 14_600, cachedTokens: 14_300, outputTokens: 20 },
            }
          );

          const res = await session.prompt("Execute full 10-step autonomous chain in a single prompt");
          const compressTR = res.toolResults.find((t) => t.toolName === "compress");
          expect(compressTR?.isError).toBe(false);

          // Confirm pressure Nudge DID fire before compress (Request 2 or Request 3)
          const preCompressNudge =
            findNudgeInRequest(mockServer.requests[2]!) ??
            findNudgeInRequest(mockServer.requests[3]!);
          expect(preCompressNudge).not.toBeNull();

          // Request 4 is the immediate post-compress request while step1b.txt (~3.5k tok) is STILL eligible
          // and compress turn reported 18.2k (91% pressure): C2-bis cooling guard MUST suppress double-fire!
          expect(findNudgeInRequest(mockServer.requests[4]!)).toBeNull();

          // Verify b1 aged to `old` within the SAME single human prompt!
          const statusTR = res.toolResults.find((t) => t.toolName === "molt_status");
          expect(statusTR).toBeDefined();
          expect(statusTR!.isError).toBe(false);
          expect(statusTR!.text).toContain("b1");
          expect(statusTR!.text.toLowerCase()).toContain("old");
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #13: Old Pure Compress Carriers Never Resurrect After Distillation or /molt drop
  // ==========================================================================
  test(
    "#13: Historical pure compress carriers never resurrect after cross-tier distillation or /molt drop",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
        },
        async (session) => {
          for (let i = 1; i <= 4; i++) {
            mockServer.enqueue({ text: `Turn ${i} answer.` });
            await session.prompt(`Turn ${i} question payload`);
          }

          // Fold b1 via pure compress call_carrier_b1 (outside b1's span!)
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  id: "call_carrier_b1",
                  name: "compress",
                  arguments: {
                    content: `m0003..m0004 carrier-b1\n${makeSummaryOfTokens("cb1", 30)}`,
                  },
                },
              ],
            },
            { text: "b1 folded." }
          );
          await session.prompt("Fold b1");

          // Fold b2 via pure compress call_carrier_b2
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  id: "call_carrier_b2",
                  name: "compress",
                  arguments: {
                    content: `m0005..m0006 carrier-b2\n${makeSummaryOfTokens("cb2", 30)}`,
                  },
                },
              ],
            },
            { text: "b2 folded." }
          );
          await session.prompt("Fold b2");

          // Distill b1..b2 -> b3 (Tier 2) via call_carrier_b3
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  id: "call_carrier_b3",
                  name: "compress",
                  arguments: {
                    content: `b1..b2 carrier-b3\n${makeSummaryOfTokens("cb3", 30)}`,
                  },
                },
              ],
            },
            { text: "Distilled b1..b2 into b3." }
          );
          await session.prompt("Distill b1..b2");

          // Check next turn: NONE of call_carrier_b1, call_carrier_b2, call_carrier_b3 appear!
          mockServer.enqueue({ text: "Post-distill turn." });
          await session.prompt("Verify carriers after distillation");
          const rawAfterDistill = JSON.stringify(mockServer.requests.at(-1)!.body.messages);
          expect(rawAfterDistill).not.toContain("call_carrier_b1");
          expect(rawAfterDistill).not.toContain("call_carrier_b2");
          expect(rawAfterDistill).not.toContain("call_carrier_b3");

          // Now manually retire b3 via /molt drop b3!
          const dropRes = await session.runSlashCommand("/molt drop b3");
          expect(extractSlashText(dropRes)).toContain("b3");

          mockServer.enqueue({ text: "Post-drop turn." });
          await session.prompt("Verify carriers NEVER resurrect after /molt drop b3");
          const postDropReq = mockServer.requests.at(-1)!;
          // Raw messages restored
          expect(
            inspectWireMessages(postDropReq).some((m) => m.text.includes("Turn 2 question payload"))
          ).toBe(true);
          // Yet historical pure compress carriers STILL NEVER resurrect!
          const rawAfterDrop = JSON.stringify(postDropReq.body.messages);
          expect(rawAfterDrop).not.toContain("call_carrier_b1");
          expect(rawAfterDrop).not.toContain("call_carrier_b2");
          expect(rawAfterDrop).not.toContain("call_carrier_b3");
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #14: 80%-85% escalationBand / t1HarvestStall Upgrade to T2 & Refusal Cooldown
  // ==========================================================================
  test(
    "#14: 80%-85% escalationBand & t1HarvestStall upgrade to T2 + refusal cooldown prevents Nudge spam",
    async () => {
      // Part A: 80%-85% escalationBand upgrades to T2 & holds cooldown after refusal
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            contextWindowOverride: 100_000,
            nudgeGrowthTokens: 40_000,
            growthFloorTokens: 18_000,
            minPressureBenefitTokens: 30_000,
            promotionThreshold: 1,
            tier2TriggerBlocks: 2,
            tier2MinSummaryTokens: 100,
            tier2TriggerTokens: 500,
            preserveRecentMessages: 1,
            preserveRecentTokens: 100,
          },
        },
        async (session) => {
          // Build 4 turns & fold b1, b2 with >= 100 tok combined summaries
          for (let i = 1; i <= 4; i++) {
            mockServer.enqueue({
              text: `Esc turn ${i} answer.`,
              usage: { promptTokens: 5000 + i * 500, cachedTokens: 4000, outputTokens: 20 },
            });
            await session.prompt(`Esc turn ${i} prompt`);
          }

          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: [
                      `m0003..m0004 esc-b1\n${makeSummaryOfTokens("esc_b1", 80)}`,
                      `m0005..m0006 esc-b2\n${makeSummaryOfTokens("esc_b2", 80)}`,
                    ].join("\n\n"),
                  },
                },
              ],
              usage: { promptTokens: 8000, cachedTokens: 6000, outputTokens: 100 },
            },
            {
              text: "Folded b1 & b2.",
              // Put billed watermark at 82,000 (82% of 100k = inside 80%-85% escalationBand!)
              usage: { promptTokens: 82_000, cachedTokens: 78_000, outputTokens: 20 },
            }
          );
          await session.prompt("Fold b1 and b2");

          // Turn A at 82%: escalationBand MUST fire Tier 2 distillation nudge for b1..b2!
          mockServer.enqueue({
            text: "Model exercises refusal right and declines to distill.",
            usage: { promptTokens: 82_300, cachedTokens: 81_500, outputTokens: 20 },
          });
          await session.prompt("Continue at 82% (expect escalation T2 nudge)");
          const escNudge = findNudgeInRequest(mockServer.requests.at(-1)!);
          expect(escNudge).not.toBeNull();
          expect(escNudge!.text).toContain("[DISTILLATION TARGETS]");
          expect(escNudge!.text).toContain("b1..b2 -> Tier 2");
          assertNoWindowPercentageInNudge(escNudge!.text);

          // Turns B & C at 82.5% and 82.8% (< 5% cooldown growth AND < 3 turns): MUST NOT spam Nudge!
          mockServer.enqueue({
            text: "Cooldown turn 1.",
            usage: { promptTokens: 82_500, cachedTokens: 82_000, outputTokens: 20 },
          });
          await session.prompt("Next turn 1 after refusal");
          expect(findNudgeInRequest(mockServer.requests.at(-1)!)).toBeNull();

          mockServer.enqueue({
            text: "Cooldown turn 2.",
            usage: { promptTokens: 82_800, cachedTokens: 82_300, outputTokens: 20 },
          });
          await session.prompt("Next turn 2 after refusal");
          expect(findNudgeInRequest(mockServer.requests.at(-1)!)).toBeNull();
        }
      );

      // Part B: t1HarvestStall (<50% harvested on T1 fire) escalates to T2 across intermediate molt_status turn!
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            contextWindowOverride: 200_000,
            nudgeGrowthTokens: 2500,
            growthFloorTokens: 800,
            promotionThreshold: 1,
            tier2TriggerBlocks: 2,
            tier2MinSummaryTokens: 100,
            tier2TriggerTokens: 500,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 20.0,
          },
          workFiles: {
            "stall-a.txt": makePayload("STALL_A", 500),
            "stall-b.txt": makePayload("STALL_B", 4500),
          },
        },
        async (session) => {
          // Build & fold b1, b2 first
          for (let i = 1; i <= 3; i++) {
            mockServer.enqueue({
              text: `Seed ${i}.`,
              usage: { promptTokens: 1000 + i * 200, cachedTokens: 1000, outputTokens: 20 },
            });
            await session.prompt(`Seed ${i}`);
          }
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: [
                      `m0002..m0003 stall-b1\n${makeSummaryOfTokens("sb1", 80)}`,
                      `m0004..m0005 stall-b2\n${makeSummaryOfTokens("sb2", 80)}`,
                    ].join("\n\n"),
                  },
                },
              ],
              usage: { promptTokens: 2000, cachedTokens: 1500, outputTokens: 80 },
            },
            {
              text: "Seeded b1 & b2.",
              usage: { promptTokens: 2000, cachedTokens: 1500, outputTokens: 20 },
            }
          );
          await session.prompt("Fold seed b1 & b2");

          // Add small stall-a (500 tok) AND huge stall-b (4500 tok) -> total pending ~5000 tok!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "stall-a.txt" } }],
              usage: { promptTokens: 2200, cachedTokens: 2000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "stall-b.txt" } }],
              usage: { promptTokens: 2800, cachedTokens: 2200, outputTokens: 20 },
            },
            {
              text: "Read both stall files.",
              usage: { promptTokens: 7600, cachedTokens: 2800, outputTokens: 20 },
            }
          );
          await session.prompt("Read stall-a and stall-b");

          // Next turn fires T1 Nudge (lastT1FirePending ~ 5000 tok).
          // Model calls molt_status first (V2-H4: preserves lastT1FirePending across molt_status!),
          // then folds ONLY small stall-a (~500 tok < 50% of 5000 tok) -> arms t1HarvestStall = true!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "molt_status", arguments: {} }],
              usage: { promptTokens: 8000, cachedTokens: 7500, outputTokens: 20 },
            },
            {
              text: "Checked status.",
              usage: { promptTokens: 8200, cachedTokens: 7900, outputTokens: 20 },
            }
          );
          await session.prompt("Inspect status on T1 nudge");
          const t1NudgeReq = mockServer.requests[mockServer.requests.length - 2]!;
          expect(findNudgeInRequest(t1NudgeReq)).not.toBeNull();
          const rStallA = extractRefFromWireMessage(t1NudgeReq, "STALL_A_START");
          const rStallANum = Number.parseInt(rStallA.slice(1), 10);

          // Now fold ONLY stall-a (way below 50% harvest!) -> triggers t1HarvestStall
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m${String(rStallANum - 1).padStart(4, "0")}..${rStallA} tiny-harvest\n${makeSummaryOfTokens("tiny_h", 25)}`,
                  },
                },
              ],
              usage: { promptTokens: 8300, cachedTokens: 8000, outputTokens: 50 },
            },
            {
              text: "Tiny harvest done.",
              usage: { promptTokens: 7800, cachedTokens: 3000, outputTokens: 20 },
            }
          );
          await session.prompt("Fold only small stall-a");

          // Next turn -> t1HarvestStall automatically escalates to Tier 2 distillation!
          mockServer.enqueue({
            text: "Saw stall escalation to Tier 2.",
            usage: { promptTokens: 7900, cachedTokens: 7600, outputTokens: 20 },
          });
          await session.prompt("Check stall escalation");
          const stallEscalationNudge = findNudgeInRequest(mockServer.requests.at(-1)!);
          expect(stallEscalationNudge).not.toBeNull();
          expect(stallEscalationNudge!.text).toContain("harvested little space");
          expect(stallEscalationNudge!.text).toMatch(/b1\.\.b[23] -> Tier 2/);
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #15: /molt cache [full] Four-Section Ledger & protectedLatestTools
  //           (only latest valid todo_write protected; zero cache break on unseal)
  // ==========================================================================
  test(
    "#15: /molt cache [full] 4-section attribution ledger & protectedLatestTools (todo_write latest valid snapshot)",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          extraExtensionsAfter: [FIXTURE_TEST_TOOLS_EXT],
          tools: [
            "read",
            "bash",
            "grep",
            "compress",
            "decompress",
            "search_folded",
            "molt_status",
            "todo_write",
          ],
          moltEnvConfig: {
            nudgeGrowthTokens: 50000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 50,
            protectedLatestTools: ["todo_write", "todowrite"],
          },
          workFiles: {
            "ledger-work.txt": makePayload("LEDGER_DATA", 2500),
          },
        },
        async (session) => {
          // Turn 1: valid todo_write #1 + read ledger-work.txt (Cold Start -> modelSwitch miss)
          mockServer.enqueue(
            {
              toolCalls: [
                { name: "todo_write", arguments: { items: "v1-checklist-alpha" } },
                { name: "read", arguments: { path: "ledger-work.txt" } },
              ],
              usage: { promptTokens: 10_000, cachedTokens: 0, outputTokens: 30 },
            },
            {
              text: "Recorded todo v1.",
              // Turn 2: normal growth (newContent miss)
              usage: { promptTokens: 13_000, cachedTokens: 9_800, outputTokens: 20 },
            }
          );
          await session.prompt("Turn 1: write todo v1 and read ledger-work.txt");

          // Turn 2: FAILED todo_write (isError: true) -> MUST NOT revoke protection of todo v1!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "todo_write", arguments: { items: "bad-todo", fail: true } }],
              usage: { promptTokens: 13_500, cachedTokens: 12_800, outputTokens: 20 },
            },
            {
              text: "Failed todo_write handled.",
              usage: { promptTokens: 13_800, cachedTokens: 13_200, outputTokens: 20 },
            }
          );
          await session.prompt("Turn 2: attempt failing todo_write");

          // Capture wire request BEFORE todo v2 arrives (to prove zero-byte change on unseal!)
          const reqBeforeTodoV2 = mockServer.requests.at(-1)!;
          const rTodoV1 = extractRefFromWireMessage(reqBeforeTodoV2, "v1-checklist-alpha");
          const rTodoV1Num = Number.parseInt(rTodoV1.slice(1), 10);

          // Try compressing todo v1 right now -> MUST BE REJECTED because failed todo_write did NOT steal protection!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m${String(rTodoV1Num - 1).padStart(4, "0")}..m${String(rTodoV1Num + 1).padStart(4, "0")} illegal-todo-fold\n${makeSummaryOfTokens("bad_todo_fold", 30)}`,
                  },
                },
              ],
              usage: { promptTokens: 14_000, cachedTokens: 13_500, outputTokens: 40 },
            },
            {
              text: "Confirmed todo v1 is still protected.",
              usage: { promptTokens: 14_200, cachedTokens: 13_800, outputTokens: 20 },
            }
          );
          const protectedRes = await session.prompt("Try folding todo v1 while still latest valid");
          expect(protectedRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(
            true
          );

          // Turn 4: VALID todo_write #2 -> takes over protection, unsealing todo v1 with 0 bytes changed!
          mockServer.enqueue(
            {
              toolCalls: [{ name: "todo_write", arguments: { items: "v2-checklist-beta" } }],
              usage: { promptTokens: 14_500, cachedTokens: 14_000, outputTokens: 25 },
            },
            {
              text: "Recorded todo v2.",
              usage: { promptTokens: 15_000, cachedTokens: 14_300, outputTokens: 20 },
            }
          );
          await session.prompt("Turn 4: write valid todo v2");

          const reqAfterTodoV2 = mockServer.requests.at(-1)!;
          // ZERO cache break on unsealing todo v1: full prefix up through reqBeforeTodoV2 is 100.0% byte-identical!
          assertPrefixByteIdentical(
            reqBeforeTodoV2,
            reqAfterTodoV2,
            extractWireMessages(reqBeforeTodoV2).length,
            { label: "T15 zero-cache-break-on-todo-unseal" }
          );

          // Now folding todo v1 SUCCEEDS (creates b1!), while todo v2 remains protected!
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m${String(rTodoV1Num - 1).padStart(4, "0")}..m${String(rTodoV1Num + 1).padStart(4, "0")} old-todo-v1\n${makeSummaryOfTokens("todo_v1_folded", 35)}`,
                  },
                },
              ],
              usage: { promptTokens: 15_200, cachedTokens: 14_800, outputTokens: 50 },
            },
            {
              text: "Folded old todo v1 into b1.",
              // Post-fold turn inside 4-turn cooling window -> triggers Fold Re-pay attribution!
              usage: { promptTokens: 11_000, cachedTokens: 5_000, outputTokens: 20 },
            }
          );
          const foldTodoV1Res = await session.prompt("Fold unsealed todo v1 into b1");
          expect(foldTodoV1Res.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(
            false
          );

          // Advance 4 more turns to exit fold cooling window, then simulate an Upstream TTL miss (hit < 85% & missed >= 5k),
          // then switch model to trigger Model Switch miss!
          for (let i = 1; i <= 4; i++) {
            mockServer.enqueue({
              text: `Warm post-fold turn ${i}.`,
              usage: { promptTokens: 11_000 + i * 200, cachedTokens: 10_600 + i * 200, outputTokens: 20 },
            });
            await session.prompt(`Warm turn ${i}`);
          }

          // Simulate Upstream TTL miss (same model, outside 4-turn fold cooling window, low cacheRead!)
          mockServer.enqueue({
            text: "TTL miss turn.",
            usage: { promptTokens: 12_000, cachedTokens: 2_000, outputTokens: 20 },
          });
          await session.prompt("Simulate upstream TTL expiry");

          // Switch model -> Model Switch attribution
          await session.setModel("mock-anthropic", "mock-claude");
          mockServer.enqueue({
            text: "After model switch.",
            usage: { promptTokens: 12_500, cachedTokens: 0, cacheWriteTokens: 12_000, outputTokens: 20 },
          });
          await session.prompt("Turn after model switch");

          // Run `/molt cache` (3 summary sections) and `/molt cache full` (4 sections incl. ALL TURN LINE ITEMS)
          const cacheSummaryRes = await session.runSlashCommand("/molt cache");
          const summaryText = extractSlashText(cacheSummaryRes);
          expect(summaryText).toContain("=== GRAND LEDGER ===");
          expect(summaryText).toContain("New Content");
          expect(summaryText).toContain("Fold Re-pay");
          expect(summaryText).toContain("Model Switch");
          expect(summaryText).toContain("Upstream TTL / Host Prune");
          expect(summaryText).toContain("=== FOLD ECONOMICS ===");
          expect(summaryText).toContain("b1 [T1]");
          expect(summaryText).toContain("=== ANOMALY LINE ITEMS ===");
          expect(summaryText).toContain("Upstream TTL / Host Prune");
          expect(summaryText).toContain("Model Switch");
          expect(summaryText).not.toContain("=== ALL TURN LINE ITEMS ===");

          // Strictly verify Fold Re-pay (GRAND LEDGER) and T_repay (FOLD ECONOMICS) are NON-ZERO numbers!
          const foldRepayMatch = summaryText.match(/Fold Re-pay\s+(\d+(?:\.\d+)?)([KM]?)/i);
          expect(foldRepayMatch).not.toBeNull();
          expect(Number.parseFloat(foldRepayMatch![1]!)).toBeGreaterThan(0);

          const tRepayMatch = summaryText.match(/b1 \[T1\][^\n]*T_repay=(\d+(?:\.\d+)?)([KM]?)/i);
          expect(tRepayMatch).not.toBeNull();
          expect(Number.parseFloat(tRepayMatch![1]!)).toBeGreaterThan(0);

          const cacheFullRes = await session.runSlashCommand("/molt cache full");
          const fullText = extractSlashText(cacheFullRes);
          expect(fullText).toContain("=== GRAND LEDGER ===");
          expect(fullText).toContain("=== FOLD ECONOMICS ===");
          expect(fullText).toContain("=== ANOMALY LINE ITEMS ===");
          expect(fullText).toContain("=== ALL TURN LINE ITEMS ===");
        }
      );
    },
    60_000
  );

  // ==========================================================================
  // Test #16: Multi-Cycle Nudge-Driven Fold Regression (Critical Bug #1 Guard)
  //           1st normal Nudge at 28k/40k (70%) -> fold drops watermark to 12k ->
  //           2nd growth to 26k (< 28k, still < 80% normal zone) MUST fire 2nd normal T1 Nudge
  //           under the default maxBreakevenTurnsNormal = 8.0!
  // ==========================================================================
  test(
    "#16: Multi-cycle Nudge-driven fold loop (28k -> fold 12k -> 26k) triggers 2nd normal T1 Nudge without cooldown deadlock",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            contextWindowOverride: 40_000,
            nudgeGrowthTokens: 5000,
            growthFloorTokens: 2000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 8.0,
          },
          workFiles: {
            "cycle1.txt": makePayload("CYCLE1_DATA", 8500),
            "cycle2.txt": makePayload("CYCLE2_DATA", 8500),
          },
        },
        async (session) => {
          // Cycle 1: read cycle1.txt and reach 28,000 promptTokens (70% of 40k = normal zone!)
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "cycle1.txt" } }],
              usage: { promptTokens: 10_000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read cycle1.txt.",
              usage: { promptTokens: 28_000, cachedTokens: 10_000, outputTokens: 20 },
            }
          );
          await session.prompt("Cycle 1: read cycle1.txt");

          // Turn 2: 1st normal-zone T1 Nudge MUST fire at 28,000! Model folds cycle1.txt -> b1!
          const reqPreC1 = mockServer.requests.at(-1)!;
          const rC1 = extractRefFromWireMessage(reqPreC1, "CYCLE1_DATA_START");
          const rC1Num = Number.parseInt(rC1.slice(1), 10);

          mockServer.enqueue(
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m${String(rC1Num - 1).padStart(4, "0")}..m${String(rC1Num + 1).padStart(4, "0")} cycle1-done\n${makeSummaryOfTokens("cycle1_sum", 35)}`,
                  },
                },
              ],
              usage: { promptTokens: 28_200, cachedTokens: 28_000, outputTokens: 50 },
            },
            {
              text: "Folded cycle1 into b1.",
              // Post-fold billed watermark drops dramatically to 12,000!
              usage: { promptTokens: 12_000, cachedTokens: 8_000, outputTokens: 20 },
            }
          );
          const c1FoldRes = await session.prompt("Cycle 1: respond to 1st normal T1 nudge");
          expect(c1FoldRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);
          const firstNudgeReq = mockServer.requests[mockServer.requests.length - 2]!;
          const firstNudge = findNudgeInRequest(firstNudgeReq);
          expect(firstNudge).not.toBeNull();
          expect(firstNudge!.text).toContain("[FOLDABLE RANGES (Tier 1)]");

          // Cycle 2: read cycle2.txt and grow to 26,000 (65% of 40k = normal zone,
          // STRICTLY LESS than Cycle 1's 28,000, yet +14,000 above post-fold ref 12,000!)
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "cycle2.txt" } }],
              usage: { promptTokens: 12_500, cachedTokens: 12_000, outputTokens: 20 },
            },
            {
              text: "Read cycle2.txt.",
              usage: { promptTokens: 26_000, cachedTokens: 12_500, outputTokens: 20 },
            }
          );
          await session.prompt("Cycle 2: read cycle2.txt");

          // Next turn MUST fire the 2nd normal-zone T1 Nudge (proves lastShownByTier[1] reset after Cycle 1 fold)!
          mockServer.enqueue({
            text: "Observed 2nd normal-zone T1 nudge at 26k.",
            usage: { promptTokens: 26_200, cachedTokens: 26_000, outputTokens: 20 },
          });
          await session.prompt("Cycle 2: verify 2nd normal T1 nudge fires at 26k");
          const secondNudge = findNudgeInRequest(mockServer.requests.at(-1)!);
          expect(secondNudge).not.toBeNull();
          expect(secondNudge!.text).toContain("[FOLDABLE RANGES (Tier 1)]");
          assertNoWindowPercentageInNudge(secondNudge!.text);
        }
      );
    },
    45_000
  );

  // ==========================================================================
  // Test #17: Live-Fix E2E Regressions (F1 retry co-elision & same-turn guard,
  //           F3 openai-completions inline toolResult nudge, F7 single-line
  //           compress, F8 local:// mediaRef, F9 /molt status Nudge Gate)
  // ==========================================================================
  test(
    "#17: F1 retry co-elision & same-turn guard, F3 inline toolResult nudge, F7 single-line, F8 local://, F9 Nudge Gate",
    async () => {
      // Part A: F1 failed-retry co-elision + same-turn guard + F7 single-line + F8 local://
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          moltEnvConfig: {
            nudgeGrowthTokens: 50_000,
            preserveRecentMessages: 1,
            preserveRecentTokens: 10,
          },
          workFiles: {
            "img-note.txt":
              `${makePayload("IMG_NOTE", 1200)}\nAttachment: local://image-2a1f83eb9b44c622.webp\n`,
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "img-note.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Read img-note.txt.",
              usage: { promptTokens: 3500, cachedTokens: 2000, outputTokens: 20 },
            }
          );
          await session.prompt("Inspect img-note.txt");

          mockServer.enqueue({
            text: "Buffer reply.",
            usage: { promptTokens: 3600, cachedTokens: 3500, outputTokens: 20 },
          });
          await session.prompt("Buffer turn");

          const reqBefore = mockServer.requests.at(-1)!;
          const rImg = extractRefFromWireMessage(reqBefore, "IMG_NOTE_START");
          const rImgNum = Number.parseInt(rImg.slice(1), 10);
          const rStart = `m${String(rImgNum - 1).padStart(4, "0")}`;
          const rEnd = `m${String(rImgNum + 1).padStart(4, "0")}`;

          // Turn 3: 1) failed compress (hits protected m0001), 2) retry succeeds via F7 single-line format,
          // 3) spin attempt in same turn gets F1 Part 3 non-fatal stop notice, 4) final assistant reply.
          mockServer.enqueue(
            {
              toolCalls: [
                {
                  id: "tc_f1_err",
                  name: "compress",
                  arguments: { content: "m0001..m0004 [bad] Summary attempting to fold pinned m0001 which must fail cleanly." },
                },
              ],
              usage: { promptTokens: 3700, cachedTokens: 3600, outputTokens: 40 },
            },
            {
              toolCalls: [
                {
                  id: "tc_f1_ok",
                  name: "compress",
                  arguments: {
                    content: `[${rStart}]..[${rEnd}] [Image note audit] TASK AS OF THIS BLOCK: Audited img-note.txt thoroughly with over fifty chars of detail.`,
                  },
                },
              ],
              usage: { promptTokens: 3800, cachedTokens: 3700, outputTokens: 40 },
            },
            {
              toolCalls: [
                {
                  id: "tc_f1_spin",
                  name: "compress",
                  arguments: {
                    content: `${rStart}..${rEnd} [Duplicate spin] Attempting duplicate rewrite of b1 in the exact same turn without decompress.`,
                  },
                },
              ],
              usage: { promptTokens: 2500, cachedTokens: 1900, outputTokens: 40 },
            },
            {
              text: "Completed turn cleanly after guard.",
              usage: { promptTokens: 2600, cachedTokens: 2400, outputTokens: 20 },
            }
          );
          const turnRes = await session.prompt("Fold img-note.txt now");

          const trErr = turnRes.toolResults.find((t) => t.toolCallId === "tc_f1_err");
          const trOk = turnRes.toolResults.find((t) => t.toolCallId === "tc_f1_ok");
          const trSpin = turnRes.toolResults.find((t) => t.toolCallId === "tc_f1_spin");
          expect(trErr?.isError).toBe(true);
          expect(trOk?.isError).toBe(false);
          expect(trOk?.text).toContain("Do NOT call compress again");
          expect(trSpin?.isError).toBe(false);
          expect(trSpin?.text).toBe(
            "[Already folded in b1 in this turn — do NOT call compress again; proceed directly with the user's task.]"
          );

          // On the request immediately after tc_f1_ok succeeded (request index -2),
          // tc_f1_err was IMMEDIATELY co-elided while tc_f1_ok was retained for 1 turn!
          const reqAfterOk = mockServer.requests[mockServer.requests.length - 2]!;
          const rawAfterOk = JSON.stringify(reqAfterOk.body.messages);
          expect(rawAfterOk).not.toContain("tc_f1_err");
          expect(rawAfterOk).toContain("tc_f1_ok");
          // F8: local:// image ref automatically baked into b1!
          const b1AfterOk = findFoldBlockInRequest(reqAfterOk, "b1");
          expect(b1AfterOk?.text).toContain("local://image-2a1f83eb9b44c622.webp");

          // Next human turn: tc_f1_ok is now cleanly elided too!
          mockServer.enqueue({
            text: "Next turn clean.",
            usage: { promptTokens: 2700, cachedTokens: 2500, outputTokens: 20 },
          });
          await session.prompt("Verify post-settle elision");
          const rawSettled = JSON.stringify(mockServer.requests.at(-1)!.body.messages);
          expect(rawSettled).not.toContain("tc_f1_err");
          expect(rawSettled).not.toContain("tc_f1_ok");
        }
      );

      // Part B: F3 inline toolResult nudge on openai-completions (zero extra role:"user") + F9 /molt status Nudge Gate
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          enableRpcUi: true,
          moltEnvConfig: {
            contextWindowOverride: 20_000,
            nudgeGrowthTokens: 2000,
            growthFloorTokens: 800,
            minPressureBenefitTokens: 2000,
            maxContextLimitPct: 0.85,
            requireUsageSampleForPressure: false,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
            maxBreakevenTurnsNormal: 20.0,
            maxBreakevenTurnsPressure: 25.0,
          },
          workFiles: {
            "f1.txt": makePayload("INLINE_F1", 3500),
            "f2.txt": makePayload("INLINE_F2", 3500),
            "f3.txt": "small f3\n",
          },
        },
        async (session) => {
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "f1.txt" } }],
              usage: { promptTokens: 5000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f2.txt" } }],
              usage: { promptTokens: 17_600, cachedTokens: 5000, outputTokens: 20 },
            },
            {
              // Model skips inline nudge and reads f3.txt
              toolCalls: [{ name: "read", arguments: { path: "f3.txt" } }],
              usage: { promptTokens: 18_000, cachedTokens: 17_000, outputTokens: 20 },
            },
            {
              text: "Finished reading all 3 files.",
              usage: { promptTokens: 18_200, cachedTokens: 17_600, outputTokens: 20 },
            }
          );
          await session.prompt("Read f1.txt, f2.txt, and f3.txt");

          // Request #2 (pressure mid-tool-loop on openai-completions) MUST inline <molt-nudge> inside trailing role:"tool"
          // WITHOUT adding any extra role:"user" message!
          const nudgeReq = mockServer.requests.find((r) => findNudgeInRequest(r) !== null)!;
          expect(nudgeReq).toBeDefined();
          const wireMsgs = inspectWireMessages(nudgeReq);
          const lastWire = wireMsgs[wireMsgs.length - 1]!;
          expect(lastWire.role).toBe("tool");
          expect(lastWire.text).toContain("<molt-nudge>");
          expect(lastWire.text).toContain("without narrating compression");
          // Only 1 user message in the entire request (the original prompt)!
          expect(wireMsgs.filter((m) => m.role === "user").length).toBe(1);

          // Following turn cleanly strips inline <molt-nudge> from the tool message!
          const afterNudgeReq = mockServer.requests[nudgeReq.seq]!;
          expect(findNudgeInRequest(afterNudgeReq)).toBeNull();
          const prevToolCount = wireMsgs.length;
          // Prefix before the nudged tool message is 100% byte-identical!
          assertPrefixByteIdentical(nudgeReq, afterNudgeReq, prevToolCount - 1, {
            label: "T17 F3 inline-nudge prefix-before-tool",
          });

          // F9: /molt status emits Nudge Gate via single-channel molt-notice (no duplicate notify!)
          const statusRes = await session.runSlashCommand("/molt status");
          const statusText = extractSlashText(statusRes);
          expect(statusText).toContain("Nudge Gate:");
          expect(statusText).toContain("r_gate=");
          expect(statusRes.customMessages.some((m) => m.customType === "molt-notice")).toBe(true);
          expect(
            statusRes.notifications.filter((n) => n.message.includes("Nudge Gate:")).length
          ).toBe(0);
        }
      );
    },
    60_000
  );

  // =========================================================================
  // T18: omp unexpected-stop-retry (unpersisted developer injection) prefix stability
  // =========================================================================
  test(
    "T18: unpersisted omp unexpected-stop-retry developer injection never mutates prefix across subsequent turns",
    async () => {
      await withSession(
        {
          model: "mock-openai/deepseek-mock-reasoner",
          workFiles: {
            "a.txt": "alpha\n",
            "b.txt": "beta\n",
            "c.txt": "gamma\n",
          },
        },
        async (session) => {
          // Turn 1: read a.txt -> thinking-only stop (triggers omp unexpected-stop-retry,
          // which appends an unpersisted role:"developer" message in memory!) -> read b.txt -> read c.txt -> final text.
          mockServer.enqueue(
            {
              reasoningContent: "start reading a.txt",
              toolCalls: [{ name: "read", arguments: { path: "a.txt" } }],
              usage: { promptTokens: 2000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              // Empty thinking-only stop! Triggers omp's unexpected-stop-retry injection!
              reasoningContent: "[reasoning unavailable]",
              usage: { promptTokens: 2200, cachedTokens: 2000, outputTokens: 5 },
            },
            {
              reasoningContent: "The user wants me to continue.",
              toolCalls: [{ name: "read", arguments: { path: "b.txt" } }],
              usage: { promptTokens: 2300, cachedTokens: 2200, outputTokens: 20 },
            },
            {
              reasoningContent: "Now reading c.txt.",
              toolCalls: [{ name: "read", arguments: { path: "c.txt" } }],
              usage: { promptTokens: 2500, cachedTokens: 2300, outputTokens: 20 },
            },
            {
              text: "Finished reading a, b, c.",
              usage: { promptTokens: 2700, cachedTokens: 2500, outputTokens: 20 },
            }
          );

          await session.prompt("Read a.txt, b.txt, and c.txt");

          // Verify unexpected-stop-retry actually fired and injected <system-injection>
          expect(mockServer.requests.length).toBeGreaterThanOrEqual(5);
          const reqRetry = mockServer.requests[2]!;
          const reqAfter1 = mockServer.requests[3]!;
          const reqAfter2 = mockServer.requests[4]!;

          const retryMsgs = inspectWireMessages(reqRetry);
          const injectionIdx = retryMsgs.findIndex((m) =>
            m.text.includes("<system-injection>")
          );
          expect(injectionIdx).toBeGreaterThan(0);
          // Unpersisted developer injection MUST NOT be stamped with [mXXXX]!
          expect(retryMsgs[injectionIdx]!.text).not.toMatch(/^\[m\d+\]/);

          // Prefix through the unpersisted injection MUST stay 100% byte-identical across turns!
          assertPrefixByteIdentical(reqRetry, reqAfter1, retryMsgs.length, {
            label: "T18 retry -> after1",
          });
          assertPrefixByteIdentical(
            reqAfter1,
            reqAfter2,
            inspectWireMessages(reqAfter1).length,
            { label: "T18 after1 -> after2" }
          );

          // Turn 2: new human prompt + tool call -> new human prompt's ref MUST also match Turn 0 -> Turn 1!
          mockServer.enqueue(
            {
              reasoningContent: "second prompt",
              toolCalls: [{ name: "read", arguments: { path: "a.txt" } }],
              usage: { promptTokens: 2900, cachedTokens: 2700, outputTokens: 20 },
            },
            {
              text: "Second turn done.",
              usage: { promptTokens: 3100, cachedTokens: 2900, outputTokens: 20 },
            }
          );
          await session.prompt("Follow-up check");

          const reqUserT0 = mockServer.requests[5]!;
          const reqUserT1 = mockServer.requests[6]!;
          assertPrefixByteIdentical(
            reqUserT0,
            reqUserT1,
            inspectWireMessages(reqUserT0).length,
            { label: "T18 new-user T0 -> T1 with prior unpersisted dev injection" }
          );
        }
      );
    },
    60_000
  );

  // =========================================================================
  // T19: Active cache-health guard (status bar warning + one-shot notify + auto-recovery)
  // =========================================================================
  test(
    "T19: sustained frozen cacheRead surfaces status-bar warning, one-shot toast, /molt cache ALERT, and auto-clears on recovery",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          enableRpcUi: true,
          workFiles: {
            "f1.txt": "line1\n",
            "f2.txt": "line2\n",
            "f3.txt": "line3\n",
            "f4.txt": "line4\n",
            "f5.txt": "line5\n",
          },
        },
        async (session) => {
          // Turn 1..5 in a single tool loop:
          // - Req 1: cold start (60K prompt, 0 cached)
          // - Req 2: baseline cached (62K prompt, 58,240 cached)
          // - Req 3: frozen #1 (64K prompt, 58,240 cached)
          // - Req 4: frozen #2 (66K prompt, 58,240 cached)
          // - Req 5: frozen #3 (68K prompt, 58,240 cached -> ALERT fires!)
          // - Req 6: frozen #4 (70K prompt, 58,240 cached -> status updates to 4t, NO 2nd toast!)
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "f1.txt" } }],
              usage: { promptTokens: 60_000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f2.txt" } }],
              usage: { promptTokens: 62_000, cachedTokens: 58_240, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f3.txt" } }],
              usage: { promptTokens: 64_000, cachedTokens: 58_240, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f4.txt" } }],
              usage: { promptTokens: 66_000, cachedTokens: 58_240, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f5.txt" } }],
              usage: { promptTokens: 68_000, cachedTokens: 58_240, outputTokens: 20 },
            },
            {
              text: "Done reading all files.",
              usage: { promptTokens: 70_000, cachedTokens: 58_240, outputTokens: 20 },
            }
          );

          const res = await session.prompt("Read f1..f5");

          // Exactly ONE one-shot warning toast (not spammed on 4th frozen turn!)
          const cacheWarnings = res.notifications.filter(
            (n) => n.notifyType === "warning" && n.message.includes("frozen at 58.2K")
          );
          expect(cacheWarnings.length).toBe(1);
          expect(cacheWarnings[0]!.message).toContain("/molt cache");

          // Status bar reflects the active cache frozen warning
          const moltStatuses = res.statusUpdates
            .filter((s) => s.statusKey === "molt")
            .map((s) => s.statusText ?? "");
          expect(moltStatuses.some((t) => t.includes("cache frozen 58.2K (3t)"))).toBe(true);
          expect(moltStatuses.at(-1)).toContain("cache frozen 58.2K (4t)");

          // /molt cache surfaces the ALERT line at the top of GRAND LEDGER
          const cacheRes = await session.runSlashCommand("/molt cache");
          const cacheText = extractSlashText(cacheRes);
          expect(cacheText).toContain("ALERT:");
          expect(cacheText).toContain("frozen at 58.2K");

          // Recovery turn: cacheRead climbs to 69,500 / 71,000 -> warning clears automatically!
          mockServer.enqueue({
            text: "Recovered cleanly.",
            usage: { promptTokens: 71_000, cachedTokens: 69_500, outputTokens: 20 },
          });
          const recRes = await session.prompt("Verify recovery");
          const postStatuses = recRes.statusUpdates
            .filter((s) => s.statusKey === "molt")
            .map((s) => s.statusText ?? "");
          expect(postStatuses.at(-1)).toContain("molt: ready");
          expect(postStatuses.at(-1)).not.toContain("cache frozen");

          const cacheAfter = await session.runSlashCommand("/molt cache");
          expect(extractSlashText(cacheAfter)).not.toContain("ALERT:");
        }
      );
    },
    60_000
  );

  // =========================================================================
  // T20: 95% Emergency Notify + Pause Session Guard (No Built-in Auto-Compaction)
  // =========================================================================
  test(
    "T20: >= 95% notifies & pauses tool loop without host auto-compaction, allows manual molt_status->compress recovery, and re-pauses non-molt loops",
    async () => {
      await withSession(
        {
          model: "mock-openai/mock-gpt-vision",
          contextWindow: 20_000,
          enableRpcUi: true,
          compaction: {
            enabled: true,
            supersedeReads: false,
            dropUseless: false,
          },
          moltEnvConfig: {
            contextWindowOverride: 20_000,
            emergencyThresholdPct: 0.95,
            requireNudge: false,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
          workFiles: {
            "f1.txt": makePayload("F1_DATA", 1500),
            "f2.txt": "small f2 content\n",
            "f3.txt": "small f3 should not be read\n",
          },
        },
        async (session) => {
          // Setup prompt: create a clean foldable range m0002..m0004 below 95%
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "f1.txt" } }],
              usage: { promptTokens: 8_000, cachedTokens: 0, outputTokens: 20 },
            },
            {
              text: "Finished reading f1.",
              usage: { promptTokens: 10_000, cachedTokens: 7_500, outputTokens: 20 },
            }
          );
          const setupRes = await session.prompt("Read f1 first");
          expect(setupRes.assistantMessages.at(-1)?.stopReason).toBe("stop");
          expect(mockServer.requests.length).toBe(2);

          // Part A: Unattended tool loop crosses 95% (19,300 / 20,000 = 96.5%)
          // Turn 2 (read f3.txt) MUST NOT execute and host auto-compaction MUST stay vetoed!
          const reqBeforeA = mockServer.requests.length;
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "f2.txt" } }],
              usage: { promptTokens: 19_300, cachedTokens: 10_000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f3.txt" } }],
              usage: { promptTokens: 19_700, cachedTokens: 19_000, outputTokens: 20 },
            },
            {
              text: "Should never reach turn 3.",
              usage: { promptTokens: 19_800, cachedTokens: 19_500, outputTokens: 20 },
            }
          );
          const pauseRes = await session.prompt("Read f2 and then f3");

          // Exactly 1 LLM request executed for Part A (Turn 2 was aborted before model call!)
          expect(mockServer.requests.length - reqBeforeA).toBe(1);
          expect(pauseRes.toolResults.map((t) => t.toolName)).toEqual(["read"]);

          // Warning notification surfaced + status bar shows 97% paused
          const pauseNotices = pauseRes.notifications.filter(
            (n) => n.notifyType === "warning" && n.message.includes("Session paused")
          );
          expect(pauseNotices.length).toBe(1);
          expect(pauseNotices[0]!.message).toContain("96.5%");

          const pauseStatuses = pauseRes.statusUpdates
            .filter((s) => s.statusKey === "molt")
            .map((s) => s.statusText ?? "");
          expect(pauseStatuses.at(-1)).toContain("97% paused");

          // Zero host compaction entries (omp built-in auto-compaction remains vetoed!)
          const entriesAfterA = (await session.getEntries()).entries;
          expect(entriesAfterA.some((e) => e.type === "compaction")).toBe(false);

          // /molt status shows Emergency Pause: ACTIVE with zero window-%
          const statusPausedText = extractSlashText(
            await session.runSlashCommand("/molt status")
          );
          const pauseLine = statusPausedText
            .split("\n")
            .find((l) => l.startsWith("Emergency Pause:"));
          expect(pauseLine).toBeDefined();
          expect(pauseLine!).toContain("ACTIVE (19.3K / 20.0K");
          expect(pauseLine!).not.toContain("%");

          // Part B: Manual human rescue via molt_status (1-turn grace) -> compress -> < 95% recovery
          // Clear unused enqueued responses from Part A first
          mockServer.clearQueue();
          const reqBeforeB = mockServer.requests.length;
          mockServer.enqueue(
            {
              toolCalls: [{ name: "molt_status", arguments: { scope: "uncompressed" } }],
              usage: { promptTokens: 19_400, cachedTokens: 19_000, outputTokens: 20 },
            },
            {
              toolCalls: [
                {
                  name: "compress",
                  arguments: {
                    content: `m0002..m0004 read-f1\n${makeSummaryOfTokens("F1_DATA", 100)}`,
                  },
                },
              ],
              usage: { promptTokens: 19_500, cachedTokens: 19_200, outputTokens: 80 },
            },
            {
              text: "Compressed b1 and context is healthy again.",
              usage: { promptTokens: 8_500, cachedTokens: 4_000, outputTokens: 25 },
            }
          );
          const rescueRes = await session.prompt(
            "Inspect molt_status then call compress on earlier f1 read"
          );

          expect(mockServer.requests.length - reqBeforeB).toBe(3);
          expect(rescueRes.assistantMessages.at(-1)?.stopReason).toBe("stop");
          expect(rescueRes.toolResults.map((t) => t.toolName)).toEqual([
            "molt_status",
            "compress",
          ]);
          expect(rescueRes.toolResults.every((t) => t.isError !== true)).toBe(true);

          const entriesAfterB = (await session.getEntries()).entries;
          expect(extractMoltEntries(entriesAfterB).length).toBeGreaterThanOrEqual(1);

          // Pause badge & /molt status ACTIVE banner cleared automatically
          const rescueStatuses = rescueRes.statusUpdates
            .filter((s) => s.statusKey === "molt")
            .map((s) => s.statusText ?? "");
          expect(rescueStatuses.at(-1)).toContain("molt: 1b (T1:1)");
          expect(rescueStatuses.at(-1)).not.toContain("paused");

          const statusRecoveredText = extractSlashText(
            await session.runSlashCommand("/molt status")
          );
          expect(statusRecoveredText).not.toContain("Emergency Pause: ACTIVE");

          // Part C: Re-hit >= 95% on a stop turn, then verify a manual prompt starting a non-molt
          // tool loop while still >= 95% gets re-paused after Turn 1 (cannot spiral to 100%).
          mockServer.enqueue({
            text: "Context grew back to 96%.",
            usage: { promptTokens: 19_200, cachedTokens: 8_500, outputTokens: 20 },
          });
          const stopPauseRes = await session.prompt("Do more work until 96%");
          expect(stopPauseRes.assistantMessages.at(-1)?.stopReason).toBe("stop");
          expect(
            stopPauseRes.notifications.some(
              (n) => n.notifyType === "warning" && n.message.includes("96.0%")
            )
          ).toBe(true);

          const reqBeforeC = mockServer.requests.length;
          mockServer.enqueue(
            {
              toolCalls: [{ name: "read", arguments: { path: "f2.txt" } }],
              usage: { promptTokens: 19_400, cachedTokens: 19_000, outputTokens: 20 },
            },
            {
              toolCalls: [{ name: "read", arguments: { path: "f3.txt" } }],
              usage: { promptTokens: 19_900, cachedTokens: 19_200, outputTokens: 20 },
            }
          );
          const nonMoltRes = await session.prompt("Read f2 then f3 without compressing");

          // Turn 1 of manual prompt ran, non-molt tool loop re-paused immediately -> Turn 2 (read f3.txt) NEVER ran!
          expect(mockServer.requests.length - reqBeforeC).toBe(1);
          expect(
            nonMoltRes.notifications.some(
              (n) => n.notifyType === "warning" && n.message.includes("97.0%")
            )
          ).toBe(true);
          const rePauseStatuses = nonMoltRes.statusUpdates
            .filter((s) => s.statusKey === "molt")
            .map((s) => s.statusText ?? "");
          expect(rePauseStatuses.at(-1)).toContain("97% paused");
        }
      );
    },
    60_000
  );

  // =========================================================================
  // T21: Pre-existing host orphan toolResult from omp `retryRecovery` on --resume
  //      MUST NOT trigger Tier-2 panic-unfold of active fold blocks!
  // =========================================================================
  test(
    "T21: --resume with omp retryRecovery error-assistant + orphan synthetic toolResult keeps all fold blocks intact",
    async () => {
      mockServer.reset();
      let session = await OmpRpcSession.start({
        mockServer,
        model: "mock-openai/mock-gpt-vision",
        enableRpcUi: true,
        moltEnvConfig: {
          nudgeGrowthTokens: 50_000,
          requireNudge: false,
          preserveRecentMessages: 1,
          preserveRecentTokens: 5,
        },
        workFiles: {
          "large.txt": makePayload("SECRET_FOLDED_RAW_TOKEN_T21", 1200),
        },
      });

      try {
        // 1. Read large.txt and fold m0002..m0004 into b1
        mockServer.enqueue(
          {
            toolCalls: [{ name: "read", arguments: { path: "large.txt" } }],
            usage: { promptTokens: 3000, cachedTokens: 0, outputTokens: 20 },
          },
          {
            text: "Read large.txt done.",
            usage: { promptTokens: 4500, cachedTokens: 2500, outputTokens: 20 },
          }
        );
        await session.prompt("Read large.txt first");

        mockServer.enqueue(
          {
            toolCalls: [
              {
                name: "compress",
                arguments: {
                  content: `m0002..m0004 fold-large\n${makeSummaryOfTokens("T21_FOLDED_SUMMARY", 60)}`,
                },
              },
            ],
            usage: { promptTokens: 4800, cachedTokens: 4200, outputTokens: 60 },
          },
          {
            text: "Folded b1 cleanly.",
            usage: { promptTokens: 2200, cachedTokens: 1000, outputTokens: 20 },
          }
        );
        const foldRes = await session.prompt("Compress m0002..m0004 into b1");
        expect(foldRes.toolResults.find((t) => t.toolName === "compress")?.isError).toBe(false);

        const preResumeState = await session.getState();
        const sessionFile =
          typeof preResumeState.sessionFile === "string"
            ? preResumeState.sessionFile
            : session.getSessionJsonlPaths()[0]!;
        const leafBefore = (await session.getEntries()).leafId!;
        expect(sessionFile).toBeTruthy();
        expect(leafBefore).toBeTruthy();

        await session.close();

        // 2. Append the exact omp 19.4.9 JSONL pattern that produced the 3.29M-token explosion:
        //    an `assistant(stopReason: "error", retryRecovery: {...})` with a `toolCall`
        //    followed by its synthetic `toolResult(source: "assistant_stop_error")`.
        //    On --resume, omp's Wp() skips the `retryRecovery` assistant and passes the
        //    orphan `toolResult` directly to molt's `context` hook!
        const errAssistantId = "t21err01";
        const orphanResultId = "t21tr001";
        const recoveredReplyId = "t21ok001";
        const orphanCallId = "call_t21_retry_recovery_orphan";
        const nowIso = new Date().toISOString();
        const nowMs = Date.now();
        const extraEntries = [
          {
            type: "message",
            id: errAssistantId,
            parentId: leafBefore,
            timestamp: nowIso,
            message: {
              role: "assistant",
              content: [
                {
                  type: "toolCall",
                  id: orphanCallId,
                  name: "bash",
                  arguments: { __parseError: "Unterminated string" },
                },
              ],
              api: "openai-completions",
              provider: "mock-openai",
              model: "mock-gpt-vision",
              usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 },
              stopReason: "error",
              errorMessage: "ECONNRESET",
              retryRecovery: {
                kind: "auto-retry",
                status: "recovered",
                attempt: 1,
                recoveredAt: nowIso,
                recovery: "plain",
                note: "error; retried",
              },
              timestamp: nowMs,
            },
          },
          {
            type: "message",
            id: orphanResultId,
            parentId: errAssistantId,
            timestamp: nowIso,
            message: {
              role: "toolResult",
              toolCallId: orphanCallId,
              toolName: "bash",
              content: [
                {
                  type: "text",
                  text: "Tool call was not executed because the provider stream ended with an error before the tool could run.",
                },
              ],
              details: {
                __synthetic: true,
                source: "assistant_stop_error",
                executed: false,
              },
              isError: true,
              timestamp: nowMs + 1,
            },
          },
          {
            type: "message",
            id: recoveredReplyId,
            parentId: orphanResultId,
            timestamp: nowIso,
            message: {
              role: "assistant",
              content: [{ type: "text", text: "Recovered after auto-retry." }],
              api: "openai-completions",
              provider: "mock-openai",
              model: "mock-gpt-vision",
              usage: { input: 2300, output: 15, cacheRead: 2000, cacheWrite: 0, totalTokens: 2315 },
              stopReason: "stop",
              timestamp: nowMs + 2,
            },
          },
        ];
        fs.appendFileSync(
          sessionFile,
          extraEntries.map((e) => JSON.stringify(e)).join("\n") + "\n",
          "utf8"
        );

        // 3. Cold-start --resume via real omp 19.4.9 -> Wp() drops errAssistantId and leaves orphanResultId!
        session = await OmpRpcSession.start({
          mockServer,
          model: "mock-openai/mock-gpt-vision",
          enableRpcUi: true,
          existingTmpDir: session.tmpDir,
          resumeSessionFile: sessionFile,
          omitModel: false,
          moltEnvConfig: {
            nudgeGrowthTokens: 50_000,
            requireNudge: false,
            preserveRecentMessages: 1,
            preserveRecentTokens: 5,
          },
        });

        mockServer.enqueue({
          text: "Resumed with b1 still folded!",
          usage: { promptTokens: 2500, cachedTokens: 2000, outputTokens: 20 },
        });
        const resumedRes = await session.prompt("Continue after --resume");
        expect(resumedRes.assistantMessages.at(-1)?.stopReason).toBe("stop");

        const reqResumed = mockServer.requests.at(-1)!;
        const wireMsgs = inspectWireMessages(reqResumed);

        // b1 MUST remain folded (NEVER unfolded by pre-existing orphan toolResult!)
        expect(findFoldBlockInRequest(reqResumed, "b1")).not.toBeNull();
        expect(
          wireMsgs.some((m) => m.text.includes("SECRET_FOLDED_RAW_TOKEN_T21"))
        ).toBe(false);

        // Verify omp really passed the orphan toolResult through (convertToLlm renders <stale-tool-result>)
        expect(
          wireMsgs.some(
            (m) =>
              m.text.includes("<stale-tool-result") &&
              m.text.includes(orphanCallId)
          )
        ).toBe(true);

        // Zero tool-pairing fallback warning notifications!
        expect(
          resumedRes.notifications.some((n) =>
            n.message.includes("tool-pairing guard bypassed")
          )
        ).toBe(false);
      } finally {
        await session.cleanup();
      }
    },
    60_000
  );
});
