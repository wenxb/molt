import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { extractBranchNodes, parseRefNumber } from "../branch-align.ts";
import { mimeToSafeExtension } from "../media.ts";
import {
  buildBlockSpanMap,
  buildToolTurnGroups,
  getElidedCarrierNodeIndices,
  replayBranchState,
} from "../state.ts";
import { formatOccurredRange, formatTokens } from "../tokens.ts";
import type {
  AgentMessage,
  BranchMessageNode,
  ContentBlock,
  ExportedFileRecord,
  ExtensionAPI,
  ExtensionContext,
  ImageContentBlock,
  LiveFoldBlock,
  MoltConfig,
  ToolCallContentBlock,
  ToolDefinition,
  ToolExecuteResult,
} from "../types.ts";

export const INLINE_MAX_CHARS = 10_000;
export const MAX_EXPORTED_FILES_LRU = 32;

/**
 * Manages secure session-scoped temp exports (`0700` dir, `0600` files, LRU 32, shutdown cleanup).
 */
export class SecureExportManager {
  private tempDir: string | null = null;
  private files: ExportedFileRecord[] = [];
  private seq = 0;

  public ensureDir(): string {
    if (this.tempDir && fs.existsSync(this.tempDir)) {
      return this.tempDir;
    }
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "molt-"));
    fs.chmodSync(dir, 0o700);
    this.tempDir = dir;
    return dir;
  }

  public writeSecureFile(
    baseName: string,
    data: string | Uint8Array
  ): string {
    const dir = this.ensureDir();
    this.seq += 1;
    const safeName = baseName.replace(/[^A-Za-z0-9._-]/g, "_");
    const filePath = path.join(dir, `${String(this.seq).padStart(3, "0")}-${safeName}`);
    fs.writeFileSync(filePath, data, { mode: 0o600 });
    fs.chmodSync(filePath, 0o600);

    const bytes = typeof data === "string" ? Buffer.byteLength(data, "utf8") : data.byteLength;
    this.files.push({ filePath, createdAt: Date.now(), bytes });

    // Enforce LRU 32 limit
    while (this.files.length > MAX_EXPORTED_FILES_LRU) {
      const oldest = this.files.shift();
      if (oldest) {
        try {
          fs.unlinkSync(oldest.filePath);
        } catch {
          // ignore already removed
        }
      }
    }

    return filePath;
  }

  public getExportDir(): string | null {
    return this.tempDir;
  }

  public getFileCount(): number {
    return this.files.length;
  }

  public cleanup(): void {
    const dir = this.tempDir;
    this.tempDir = null;
    this.files = [];
    if (dir) {
      try {
        fs.rmSync(dir, { recursive: true, force: true });
      } catch {
        // ignore cleanup error
      }
    }
  }
}

interface ParsedReadPathSpec {
  rawPath: string;
  basePath: string;
  startLine?: number;
  endLine?: number;
}

function normalizeReadBasePath(p: string): string {
  return p.trim().replace(/^(?:\.\/)+/, "");
}

/**
 * Parse omp `read` tool `path` argument (compatible with optional `:start-end` or `:line` selector).
 */
export function parseReadPathSpec(rawPath: string): ParsedReadPathSpec {
  const trimmed = rawPath.trim();
  const rangeMatch = /^(.*):(\d+)-(\d+)$/.exec(trimmed);
  if (rangeMatch && rangeMatch[1]!.length > 0) {
    return {
      rawPath: trimmed,
      basePath: normalizeReadBasePath(rangeMatch[1]!),
      startLine: Number.parseInt(rangeMatch[2]!, 10),
      endLine: Number.parseInt(rangeMatch[3]!, 10),
    };
  }
  const singleMatch = /^(.*):(\d+)$/.exec(trimmed);
  if (singleMatch && singleMatch[1]!.length > 0) {
    const line = Number.parseInt(singleMatch[2]!, 10);
    return {
      rawPath: trimmed,
      basePath: normalizeReadBasePath(singleMatch[1]!),
      startLine: line,
      endLine: line,
    };
  }
  return { rawPath: trimmed, basePath: normalizeReadBasePath(trimmed) };
}

function readSpecCovers(
  newer: ParsedReadPathSpec,
  older: ParsedReadPathSpec
): boolean {
  if (newer.basePath !== older.basePath) return false;
  // Full-file read covers any slice or full-file read
  if (newer.startLine === undefined) return true;
  if (older.startLine === undefined) return false;
  const nEnd = newer.endLine ?? newer.startLine;
  const oEnd = older.endLine ?? older.startLine;
  return newer.startLine <= older.startLine && nEnd >= oEnd;
}

function parseToolArgs(
  rawArgs: Record<string, unknown> | string | undefined
): Record<string, unknown> | null {
  if (!rawArgs) return null;
  if (typeof rawArgs === "object") return rawArgs;
  if (typeof rawArgs === "string") {
    try {
      const parsed: unknown = JSON.parse(rawArgs);
      return parsed && typeof parsed === "object"
        ? (parsed as Record<string, unknown>)
        : null;
    } catch {
      return null;
    }
  }
  return null;
}

function findReadSpecForToolCallId(
  allNodes: readonly BranchMessageNode[],
  toolCallId: string,
  searchLimitIdx: number
): ParsedReadPathSpec | null {
  for (let i = searchLimitIdx - 1; i >= 0; i--) {
    const m = allNodes[i]!.message;
    if (m.role !== "assistant" || !Array.isArray(m.content)) continue;
    for (const b of m.content) {
      if (!b || typeof b !== "object" || b.type !== "toolCall") continue;
      const tc = b as ToolCallContentBlock;
      if (tc.id !== toolCallId) continue;
      if (tc.name.toLowerCase() !== "read") return null;
      const args = parseToolArgs(tc.arguments);
      const rawPath =
        typeof args?.path === "string"
          ? args.path
          : typeof args?.file_path === "string"
            ? args.file_path
            : null;
      if (!rawPath) return null;
      const spec = parseReadPathSpec(rawPath);
      // Also honor explicit offset/limit combinations if path has no inline line selector
      if (spec.startLine === undefined) {
        const hasOffset =
          typeof args?.offset === "number" && Number.isFinite(args.offset);
        const hasLimit =
          typeof args?.limit === "number" && Number.isFinite(args.limit);
        if (hasOffset && hasLimit) {
          spec.startLine = args!.offset as number;
          spec.endLine = (args!.offset as number) + (args!.limit as number) - 1;
        } else if (hasOffset) {
          spec.startLine = args!.offset as number;
          spec.endLine = Number.POSITIVE_INFINITY;
        } else if (hasLimit) {
          spec.startLine = 1;
          spec.endLine = args!.limit as number;
        }
      }
      return spec;
    }
  }
  return null;
}

/**
 * V2-M1: When a raw `read` toolResult carries `m.prunedAt !== undefined && m.useless !== true`,
 * locate the latest unpruned `read` of the same file forward on the branch (noting active block bN if inside one).
 */
export function findForwardUnprunedReadHint(
  node: BranchMessageNode,
  nodeIndexInAll: number,
  allNodes: readonly BranchMessageNode[],
  activeBlockByEntryId: ReadonlyMap<string, LiveFoldBlock>
): string | null {
  const m = node.message;
  if (m.role !== "toolResult") return null;
  if (m.prunedAt === undefined || m.useless === true) return null;
  if (typeof m.toolCallId !== "string" || m.toolCallId.length === 0) return null;

  const origSpec = findReadSpecForToolCallId(
    allNodes,
    m.toolCallId,
    nodeIndexInAll
  );
  if (!origSpec) return null;

  let latestMatch: BranchMessageNode | null = null;
  for (let k = nodeIndexInAll + 1; k < allNodes.length; k++) {
    const cand = allNodes[k]!;
    const cm = cand.message;
    if (cm.role !== "toolResult") continue;
    if (cm.prunedAt !== undefined || cm.isError === true) continue;
    if (typeof cm.toolCallId !== "string") continue;

    const candSpec = findReadSpecForToolCallId(allNodes, cm.toolCallId, k);
    if (!candSpec) continue;
    if (readSpecCovers(candSpec, origSpec)) {
      latestMatch = cand;
    }
  }

  if (!latestMatch) return null;
  const hostBlock = activeBlockByEntryId.get(latestMatch.entryId);
  if (hostBlock) {
    return `[molt note: latest unpruned read of "${origSpec.rawPath}" is at ${latestMatch.ref} (in block ${hostBlock.blockId}; call decompress("${latestMatch.ref}"))]`;
  }
  return `[molt note: latest unpruned read of "${origSpec.rawPath}" is at ${latestMatch.ref}]`;
}

function renderRawMessageForDecompress(
  node: BranchMessageNode,
  nodeIndexInAll: number,
  allNodes: readonly BranchMessageNode[],
  activeBlockByEntryId: ReadonlyMap<string, LiveFoldBlock>,
  exportManager: SecureExportManager
): { text: string; exportedImages: string[] } {
  const m: AgentMessage = node.message;
  const exportedImages: string[] = [];
  const headerParts = [`[${node.ref}] role=${m.role}`];
  if (m.role === "toolResult" && m.toolName) {
    headerParts.push(`tool=${m.toolName}`);
  }
  if (m.isError === true) headerParts.push("isError=true");
  if (m.prunedAt !== undefined) headerParts.push("pruned=true");

  const bodyLines: string[] = [];

  if (m.role === "bashExecution" || m.role === "pythonExecution") {
    bodyLines.push(`Command: ${String(m.command ?? "")}`);
    bodyLines.push(String(m.output ?? "(no output)"));
  } else if (m.role === "branchSummary" || m.role === "compactionSummary") {
    bodyLines.push(String(m.summary ?? ""));
  } else if (typeof m.content === "string") {
    bodyLines.push(m.content);
  } else if (Array.isArray(m.content)) {
    for (let idx = 0; idx < m.content.length; idx++) {
      const b = m.content[idx] as ContentBlock | undefined;
      if (!b || typeof b !== "object") continue;
      if (b.type === "text" && typeof b.text === "string") {
        bodyLines.push(b.text);
      } else if (b.type === "thinking") {
        const t =
          typeof b.thinking === "string"
            ? b.thinking
            : typeof b.text === "string"
              ? b.text
              : "";
        if (t) bodyLines.push(`[thinking]\n${t}`);
      } else if (b.type === "toolCall") {
        const tc = b as ToolCallContentBlock;
        const argsStr =
          typeof tc.arguments === "string"
            ? tc.arguments
            : JSON.stringify(tc.arguments ?? {});
        bodyLines.push(`[toolCall ${tc.name} id=${tc.id}] ${argsStr}`);
      } else if (b.type === "image") {
        const img = b as ImageContentBlock;
        const mime =
          (typeof img.mimeType === "string" && img.mimeType) ||
          (typeof img.mediaType === "string" && img.mediaType) ||
          (typeof img.source?.media_type === "string" && img.source.media_type) ||
          "application/octet-stream";
        const b64 =
          typeof img.data === "string"
            ? img.data
            : typeof img.source?.data === "string"
              ? img.source.data
              : null;
        if (b64) {
          const ext = mimeToSafeExtension(mime);
          const buf = Buffer.from(b64, "base64");
          const outPath = exportManager.writeSecureFile(
            `image-${node.ref}-${idx}${ext}`,
            buf
          );
          exportedImages.push(outPath);
          bodyLines.push(
            `[image exported (${mime}, ${buf.byteLength} bytes): ${outPath}]`
          );
        } else {
          const url = img.url ?? img.source?.url ?? "unknown";
          bodyLines.push(`[image (${mime}): ${url}]`);
        }
      } else {
        bodyLines.push(JSON.stringify(b));
      }
    }
  }

  const forwardHint = findForwardUnprunedReadHint(
    node,
    nodeIndexInAll,
    allNodes,
    activeBlockByEntryId
  );
  if (forwardHint) {
    bodyLines.push(forwardHint);
  }

  return {
    text: `${headerParts.join(" | ")}\n${bodyLines.join("\n")}`,
    exportedImages,
  };
}

export interface DecompressToolDeps {
  pi: ExtensionAPI;
  getConfig: (ctx: ExtensionContext) => MoltConfig;
  exportManager: SecureExportManager;
}

export function createDecompressTool(deps: DecompressToolDeps): ToolDefinition {
  const { Type } = deps.pi.typebox;

  return {
    name: "decompress",
    label: "Decompress Folded Context",
    description:
      'Read-only expansion of a folded block ("b1"), message ref ("m0012"), or range ("m0010..m0015"). Never modifies active fold blocks or breaks prompt cache. For Tier 2/3 blocks, full=false expands child summaries while full=true reads underlying raw messages. Outputs >10KB or images are written to secure temp files.',
    parameters: Type.Object({
      target: Type.String({
        description:
          'Target block ID ("b1"), single message ref ("m0012"), or ref range ("m0010..m0015").',
      }),
      full: Type.Optional(
        Type.Boolean({
          description:
            "For Tier 2/3 blocks, set true to expand all underlying raw messages instead of child block summaries.",
        })
      ),
      to_file: Type.Optional(
        Type.Boolean({
          description:
            "Force exporting expanded output to a secure temp file with line index.",
        })
      ),
    }),
    execute(_toolCallId, params, _signal, _onUpdate, ctx): ToolExecuteResult {
      const target = typeof params.target === "string" ? params.target.trim() : "";
      const full = params.full === true;
      const toFile = params.to_file === true;

      if (!target) {
        return {
          content: [{ type: "text", text: "[decompress error] target is required." }],
          isError: true,
        };
      }

      const config = deps.getConfig(ctx);
      const branch = ctx.sessionManager.getBranch();
      const { postResetBranch, allNodes, activeNodes, nodeByEntryId } =
        extractBranchNodes(branch);
      const branchState = replayBranchState(postResetBranch, activeNodes, config);

      // Build map of entryId -> active block (for V2-M1 forward read hint)
      const activeBlockByEntryId = new Map<string, LiveFoldBlock>();
      const { spanByBlockId } = buildBlockSpanMap(
        activeNodes,
        branchState.activeBlocks
      );
      for (const b of branchState.activeBlocks) {
        const sp = spanByBlockId.get(b.blockId);
        if (sp) {
          for (let i = sp.startIdx; i <= sp.endIdx; i++) {
            activeBlockByEntryId.set(activeNodes[i]!.entryId, b);
          }
        }
      }

      const allNodeIdxByEntryId = new Map<string, number>();
      for (let i = 0; i < allNodes.length; i++) {
        allNodeIdxByEntryId.set(allNodes[i]!.entryId, i);
      }
      const { resultByCallId: allResultByCallId } = buildToolTurnGroups(allNodes);
      const elidedAllNodeIndices = getElidedCarrierNodeIndices(
        allNodes,
        branchState.consumedCompressCallIds,
        allResultByCallId
      );
      const elidedEntryIds = new Set<string>();
      for (const idx of elidedAllNodeIndices) {
        const n = allNodes[idx];
        if (n) elidedEntryIds.add(n.entryId);
      }

      let renderedText = "";
      let sectionLineIndex: Array<{ label: string; startLine: number }> = [];
      const allExportedImages: string[] = [];

      // Case 1: Block target `bN`
      const blockMatch = /^b(\d+)$/i.exec(target);
      if (blockMatch) {
        const blockId = `b${blockMatch[1]}`;
        const block = branchState.blocks.get(blockId);
        if (!block) {
          return {
            content: [
              {
                type: "text",
                text: `[decompress error] Block "${blockId}" not found in current branch.`,
              },
            ],
            isError: true,
          };
        }

        // Tiered expansion: T2/T3 with full=false expands direct child block summaries + direct gap entries in timeline order
        if (block.tier > 1 && !full && block.directBlockIds.length > 0) {
          const chunks: string[] = [
            `=== Decompressed ${block.blockId} (Tier ${block.tier} -> child blocks; pass full=true for raw messages) ===`,
          ];
          const orderedItems: Array<
            | { seq: number; kind: "block"; child: LiveFoldBlock }
            | { seq: number; kind: "entry"; node: BranchMessageNode; nIdx: number }
          > = [];
          for (const childId of block.directBlockIds) {
            const child = branchState.blocks.get(childId);
            if (!child) continue;
            orderedItems.push({
              seq: parseRefNumber(child.startRef) ?? 0,
              kind: "block",
              child,
            });
          }
          for (const eid of block.directEntryIds) {
            if (elidedEntryIds.has(eid)) continue;
            const node = nodeByEntryId.get(eid);
            const nIdx = allNodeIdxByEntryId.get(eid);
            if (!node || nIdx === undefined) continue;
            orderedItems.push({ seq: node.seq, kind: "entry", node, nIdx });
          }
          orderedItems.sort((a, b) => a.seq - b.seq);

          let currentLine = 3;
          for (const item of orderedItems) {
            if (item.kind === "block") {
              const child = item.child;
              const occurred = formatOccurredRange(
                child.occurredStart,
                child.occurredEnd
              );
              const childText = `[${child.blockId} | Tier ${child.tier} | ${child.startRef}..${child.endRef}${child.topic ? ` | ${child.topic}` : ""} | Occurred: ${occurred} | ${formatTokens(child.compressedTokens)} -> ${formatTokens(child.summaryTokens)} tok]\n${child.summary}`;
              sectionLineIndex.push({ label: child.blockId, startLine: currentLine });
              chunks.push(childText);
              currentLine += childText.split("\n").length + 1;
            } else {
              const r = renderRawMessageForDecompress(
                item.node,
                item.nIdx,
                allNodes,
                activeBlockByEntryId,
                deps.exportManager
              );
              allExportedImages.push(...r.exportedImages);
              sectionLineIndex.push({ label: item.node.ref, startLine: currentLine });
              chunks.push(r.text);
              currentLine += r.text.split("\n").length + 1;
            }
          }
          renderedText = chunks.join("\n\n");
        } else {
          // Raw expansion (T1 or full=true)
          const chunks: string[] = [
            `=== Decompressed ${block.blockId} (Tier ${block.tier}, ${block.startRef}..${block.endRef}, raw messages) ===`,
          ];
          let currentLine = 3;
          for (const eid of block.effectiveEntryIds) {
            if (elidedEntryIds.has(eid)) continue;
            const node = nodeByEntryId.get(eid);
            const nIdx = allNodeIdxByEntryId.get(eid);
            if (!node || nIdx === undefined) continue;
            const r = renderRawMessageForDecompress(
              node,
              nIdx,
              allNodes,
              activeBlockByEntryId,
              deps.exportManager
            );
            allExportedImages.push(...r.exportedImages);
            sectionLineIndex.push({ label: node.ref, startLine: currentLine });
            chunks.push(r.text);
            currentLine += r.text.split("\n").length + 1;
          }
          renderedText = chunks.join("\n\n");
        }
      } else {
        // Case 2: Message ref (`mXXXX`) or range (`mXXXX..mYYYY`)
        const rangeMatch = /^(m\d+)\.\.(m\d+)$/i.exec(target);
        const singleMatch = /^(m\d+)$/i.exec(target);
        if (!rangeMatch && !singleMatch) {
          return {
            content: [
              {
                type: "text",
                text: `[decompress error] Invalid target "${target}". Expected "bN", "mXXXX", or "mXXXX..mYYYY".`,
              },
            ],
            isError: true,
          };
        }

        const startSeq = parseRefNumber(rangeMatch ? rangeMatch[1]! : singleMatch![1]!);
        const endSeq = parseRefNumber(rangeMatch ? rangeMatch[2]! : singleMatch![1]!);
        if (startSeq === null || endSeq === null || startSeq > endSeq) {
          return {
            content: [
              {
                type: "text",
                text: `[decompress error] Invalid or reversed ref range "${target}".`,
              },
            ],
            isError: true,
          };
        }

        const matchedNodes = allNodes.filter(
          (n) => n.seq >= startSeq && n.seq <= endSeq
        );
        if (matchedNodes.length === 0) {
          return {
            content: [
              {
                type: "text",
                text: `[decompress error] No messages found for "${target}" in current branch.`,
              },
            ],
            isError: true,
          };
        }

        const chunks: string[] = [`=== Decompressed ${target} ===`];
        let currentLine = 3;
        for (const node of matchedNodes) {
          const nIdx = allNodeIdxByEntryId.get(node.entryId) ?? 0;
          const r = renderRawMessageForDecompress(
            node,
            nIdx,
            allNodes,
            activeBlockByEntryId,
            deps.exportManager
          );
          allExportedImages.push(...r.exportedImages);
          sectionLineIndex.push({ label: node.ref, startLine: currentLine });
          chunks.push(r.text);
          currentLine += r.text.split("\n").length + 1;
        }
        renderedText = chunks.join("\n\n");
      }

      // Route inline (<= 10KB and !toFile) vs secure temp file (> 10KB or toFile)
      if (!toFile && renderedText.length <= INLINE_MAX_CHARS) {
        return {
          content: [{ type: "text", text: renderedText }],
          details: {
            mode: "inline",
            chars: renderedText.length,
            exportedImages: allExportedImages,
          },
        };
      }

      const safeTarget = target.replace(/[^A-Za-z0-9_-]/g, "_");
      const filePath = deps.exportManager.writeSecureFile(
        `decompress-${safeTarget}.txt`,
        renderedText
      );
      const totalLines = renderedText.split("\n").length;
      const bytes = Buffer.byteLength(renderedText, "utf8");
      const indexLines = sectionLineIndex
        .slice(0, 60)
        .map((s) => `  - ${s.label}: line ${s.startLine}`);
      if (sectionLineIndex.length > 60) {
        indexLines.push(`  ... (${sectionLineIndex.length - 60} more entries)`);
      }

      const summaryLines = [
        `Decompressed "${target}" exported to secure file: ${filePath}`,
        `Size: ${bytes} bytes, ${totalLines} lines (read only the lines you need).`,
        "Index:",
        ...indexLines,
      ];
      if (allExportedImages.length > 0) {
        summaryLines.push(`Exported images: ${allExportedImages.join(", ")}`);
      }

      return {
        content: [{ type: "text", text: summaryLines.join("\n") }],
        details: {
          mode: "file",
          filePath,
          bytes,
          totalLines,
          exportedImages: allExportedImages,
        },
      };
    },
  };
}
