import { extractBranchNodes } from "../branch-align.ts";
import {
  buildToolTurnGroups,
  getElidedCarrierNodeIndices,
  replayBranchState,
} from "../state.ts";
import { extractPlainTextFromContent } from "../tokens.ts";
import type {
  AgentMessage,
  ExtensionAPI,
  ExtensionContext,
  MoltConfig,
  ToolDefinition,
  ToolExecuteResult,
} from "../types.ts";

export const MAX_SEARCH_QUERY_LEN = 256;

export interface SearchMatch {
  source: "active_block" | "child_block" | "folded_message";
  blockId: string;
  tier?: number;
  ref?: string;
  snippet: string;
}

function getSearchableText(msg: AgentMessage): string {
  const parts: string[] = [];
  if (typeof msg.content === "string") {
    parts.push(msg.content);
  } else if (Array.isArray(msg.content)) {
    parts.push(extractPlainTextFromContent(msg.content));
  }
  if (typeof msg.command === "string") parts.push(msg.command);
  if (typeof msg.output === "string") parts.push(msg.output);
  if (typeof msg.summary === "string") parts.push(msg.summary);
  return parts.join("\n");
}

function makeSnippet(text: string, matchIdx: number, matchLen: number): string {
  const start = Math.max(0, matchIdx - 80);
  const end = Math.min(text.length, matchIdx + Math.max(matchLen, 1) + 120);
  const prefix = start > 0 ? "..." : "";
  const suffix = end < text.length ? "..." : "";
  return `${prefix}${text.slice(start, end).replace(/\s+/g, " ")}${suffix}`;
}

export function buildSafeMatcher(query: string): {
  mode: "regex" | "literal";
  findMatch: (text: string) => { index: number; length: number } | null;
} {
  try {
    const re = new RegExp(query, "i");
    return {
      mode: "regex",
      findMatch: (text: string) => {
        const m = re.exec(text);
        if (!m || m.index === undefined) return null;
        return { index: m.index, length: m[0]?.length ?? 0 };
      },
    };
  } catch {
    const needle = query.toLowerCase();
    return {
      mode: "literal",
      findMatch: (text: string) => {
        const idx = text.toLowerCase().indexOf(needle);
        if (idx === -1) return null;
        return { index: idx, length: needle.length };
      },
    };
  }
}

export interface SearchToolDeps {
  pi: ExtensionAPI;
  getConfig: (ctx: ExtensionContext) => MoltConfig;
}

export function createSearchFoldedTool(deps: SearchToolDeps): ToolDefinition {
  const { Type } = deps.pi.typebox;

  return {
    name: "search_folded",
    label: "Search Folded Context",
    description:
      "Search across active fold blocks, superseded child block summaries, and raw folded messages in the current branch (after last reset_boundary). Supports regex with automatic case-insensitive literal fallback on invalid regex.",
    parameters: Type.Object({
      query: Type.String({
        description:
          "Regex or literal search pattern (max 256 characters, case-insensitive).",
      }),
      limit: Type.Optional(
        Type.Number({
          description: "Maximum number of matches to return (default 20, max 100).",
        })
      ),
    }),
    execute(_toolCallId, params, _signal, _onUpdate, ctx): ToolExecuteResult {
      const rawQuery = typeof params.query === "string" ? params.query.trim() : "";
      if (!rawQuery) {
        return {
          content: [{ type: "text", text: "[search_folded error] query must be non-empty." }],
          isError: true,
        };
      }
      if (rawQuery.length > MAX_SEARCH_QUERY_LEN) {
        return {
          content: [
            {
              type: "text",
              text: `[search_folded error] query exceeds maximum length of ${MAX_SEARCH_QUERY_LEN} characters.`,
            },
          ],
          isError: true,
        };
      }

      const limit =
        typeof params.limit === "number" && Number.isFinite(params.limit)
          ? Math.min(100, Math.max(1, Math.round(params.limit)))
          : 20;

      const config = deps.getConfig(ctx);
      const branch = ctx.sessionManager.getBranch();
      const { postResetBranch, activeNodes, nodeByEntryId } =
        extractBranchNodes(branch);
      const branchState = replayBranchState(postResetBranch, activeNodes, config);

      const matcher = buildSafeMatcher(rawQuery);
      const matches: SearchMatch[] = [];

      // 1. Search active blocks
      for (const b of branchState.activeBlocks) {
        if (matches.length >= limit) break;
        const text = `${b.topic ?? ""}\n${b.summary}\n${b.mediaRefs.join(" ")}`;
        const hit = matcher.findMatch(text);
        if (hit) {
          matches.push({
            source: "active_block",
            blockId: b.blockId,
            tier: b.tier,
            snippet: makeSnippet(text, hit.index, hit.length),
          });
        }
      }

      // 2. Search superseded/historical child blocks in current branch
      for (const b of branchState.blocks.values()) {
        if (matches.length >= limit) break;
        if (b.active) continue;
        const text = `${b.topic ?? ""}\n${b.summary}\n${b.mediaRefs.join(" ")}`;
        const hit = matcher.findMatch(text);
        if (hit) {
          matches.push({
            source: "child_block",
            blockId: b.blockId,
            tier: b.tier,
            snippet: makeSnippet(text, hit.index, hit.length),
          });
        }
      }

      // 3. Search raw messages covered by currently active blocks (excluding elided pure compress carriers)
      const { resultByCallId } = buildToolTurnGroups(activeNodes);
      const elidedIndices = getElidedCarrierNodeIndices(
        activeNodes,
        branchState.consumedCompressCallIds,
        resultByCallId
      );
      const elidedEntryIds = new Set<string>();
      for (const idx of elidedIndices) {
        const n = activeNodes[idx];
        if (n) elidedEntryIds.add(n.entryId);
      }

      const seenEntryIds = new Set<string>();
      for (const b of branchState.activeBlocks) {
        if (matches.length >= limit) break;
        for (const eid of b.effectiveEntryIds) {
          if (matches.length >= limit) break;
          if (elidedEntryIds.has(eid)) continue;
          if (seenEntryIds.has(eid)) continue;
          seenEntryIds.add(eid);
          const node = nodeByEntryId.get(eid);
          if (!node) continue;
          const text = getSearchableText(node.message);
          const hit = matcher.findMatch(text);
          if (hit) {
            matches.push({
              source: "folded_message",
              blockId: b.blockId,
              tier: b.tier,
              ref: node.ref,
              snippet: makeSnippet(text, hit.index, hit.length),
            });
          }
        }
      }

      const modeNote =
        matcher.mode === "literal"
          ? " (invalid regex fell back to case-insensitive literal search)"
          : "";

      if (matches.length === 0) {
        return {
          content: [
            {
              type: "text",
              text: `No matches found for "${rawQuery}"${modeNote} across ${branchState.activeBlocks.length} active fold block(s).`,
            },
          ],
          details: { mode: matcher.mode, count: 0 },
        };
      }

      const lines = [
        `Found ${matches.length} match(es) for "${rawQuery}"${modeNote}:`,
      ];
      for (const m of matches) {
        if (m.source === "folded_message") {
          lines.push(
            `- [${m.blockId} / ${m.ref}] ${m.snippet}`
          );
        } else {
          lines.push(
            `- [${m.blockId} T${m.tier} ${m.source === "active_block" ? "active" : "child"}] ${m.snippet}`
          );
        }
      }
      lines.push(
        'Use decompress("bN") or decompress("mXXXX") to inspect a specific match.'
      );

      return {
        content: [{ type: "text", text: lines.join("\n") }],
        details: { mode: matcher.mode, count: matches.length },
      };
    },
  };
}
