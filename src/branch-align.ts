import type {
  AgentMessage,
  AlignedSlot,
  AlignmentResult,
  BranchMessageNode,
  ContentBlock,
  SessionEntry,
  ToolCallContentBlock,
} from "./types.ts";

export const HIDDEN_CUSTOM_TYPES = new Set([
  "prewalk-plan",
  "vibe-mode-context",
  "plan-mode-context",
]);

export const SYNTHETIC_HEADER_CUSTOM_TYPES = new Set([
  "experimental_context_notes",
]);

const REF_PREFIX_RE = /^\[m\d+\]\s*/;

export function formatRef(seq: number): string {
  return `m${String(seq).padStart(4, "0")}`;
}

export function parseRefNumber(ref: string): number | null {
  const m = /^m(\d+)$/i.exec(ref.trim());
  if (!m) return null;
  const n = Number.parseInt(m[1]!, 10);
  return Number.isFinite(n) && n >= 1 ? n : null;
}

export function toEpochMs(ts: unknown): number {
  if (typeof ts === "number" && Number.isFinite(ts)) {
    return ts;
  }
  if (typeof ts === "string" && ts.length > 0) {
    const parsed = Date.parse(ts);
    if (Number.isFinite(parsed)) return parsed;
  }
  return 0;
}

/**
 * Matches omp `messages.ts` `yie()`: true human user message (not synthetic / agent).
 */
export function isHumanUserMessage(msg: AgentMessage): boolean {
  return (
    msg.role === "user" &&
    msg.attribution !== "agent" &&
    msg.synthetic !== true
  );
}

/**
 * Matches omp `session-context.ts` `qA(content)` non-empty check.
 */
export function hasNonEmptyContent(content: unknown): boolean {
  if (typeof content === "string") {
    return content.trim().length > 0;
  }
  if (Array.isArray(content)) {
    for (const block of content) {
      if (!block || typeof block !== "object") continue;
      const b = block as ContentBlock;
      if (b.type === "text") {
        if (typeof b.text === "string" && b.text.trim().length > 0) {
          return true;
        }
      } else if (b.type === "thinking") {
        const t =
          typeof b.thinking === "string"
            ? b.thinking
            : typeof b.text === "string"
              ? b.text
              : "";
        if (t.trim().length > 0) return true;
      } else {
        // image, toolCall, redactedThinking, etc.
        return true;
      }
    }
    return false;
  }
  return false;
}

/**
 * Matches omp `session-context.ts` `j0` empty error assistant check.
 */
export function isEmptyAssistantError(msg: AgentMessage): boolean {
  if (msg.role !== "assistant") return false;
  if (msg.stopReason !== "error" && msg.stopReason !== "aborted") return false;
  return !hasNonEmptyContent(msg.content);
}

export function fnv1a32(str: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

function stripLeadingRefPrefix(text: string): string {
  return text.replace(REF_PREFIX_RE, "");
}

function extractRawTextForSig(msg: AgentMessage): string {
  if (typeof msg.content === "string") {
    return stripLeadingRefPrefix(msg.content);
  }
  if (Array.isArray(msg.content)) {
    const parts: string[] = [];
    let strippedFirst = false;
    for (const block of msg.content) {
      if (!block || typeof block !== "object") continue;
      if (block.type === "text" && typeof block.text === "string") {
        if (!strippedFirst) {
          strippedFirst = true;
          const cleaned = stripLeadingRefPrefix(block.text);
          if (cleaned.length > 0) parts.push(cleaned);
        } else {
          parts.push(block.text);
        }
      } else if (block.type === "image") {
        parts.push(`[img:${String(block.mimeType ?? block.mediaType ?? "")}]`);
      } else if (block.type === "toolCall") {
        const tc = block as ToolCallContentBlock;
        parts.push(`[tc:${tc.id}:${tc.name}]`);
      }
    }
    return parts.join("\n");
  }
  if (typeof msg.summary === "string") {
    return stripLeadingRefPrefix(msg.summary);
  }
  return "";
}

function makeContentSig(text: string): string {
  const head = text.slice(0, 32);
  const tail = text.length > 32 ? text.slice(-32) : "";
  return `${text.length}:${fnv1a32(head)}:${fnv1a32(tail)}`;
}

/**
 * Compute collision-resistant composite fingerprint for an AgentMessage.
 * - `toolResult`: `tr:${toolCallId}:${timestamp}` (100% immune to omp supersedeReads/dropUseless!)
 * - others: role + timestamp + stripped contentSig (or toolCallIds / file paths / customType)
 */
export function computeMessageFingerprint(msg: AgentMessage): string {
  const ts = toEpochMs(msg.timestamp);
  if (msg.role === "toolResult") {
    return `tr:${msg.toolCallId ?? ""}:${ts}`;
  }
  if (msg.role === "assistant") {
    const tcIds: string[] = [];
    if (Array.isArray(msg.content)) {
      for (const b of msg.content) {
        if (b && typeof b === "object" && b.type === "toolCall") {
          tcIds.push(String((b as ToolCallContentBlock).id ?? ""));
        }
      }
    }
    const bodySig =
      tcIds.length > 0
        ? `tc:${tcIds.join(",")}`
        : makeContentSig(extractRawTextForSig(msg));
    return `asst:${ts}:${msg.provider ?? ""}:${msg.model ?? ""}:${msg.stopReason ?? ""}:${bodySig}`;
  }
  if (msg.role === "user" || msg.role === "developer") {
    const contentSig = makeContentSig(extractRawTextForSig(msg));
    return `${msg.role}:${ts}:${msg.attribution ?? ""}:${contentSig}`;
  }
  if (msg.role === "custom" || msg.role === "hookMessage") {
    const contentSig = makeContentSig(extractRawTextForSig(msg));
    return `custom:${msg.customType ?? ""}:${ts}:${contentSig}`;
  }
  if (msg.role === "fileMention") {
    const filesSig = Array.isArray(msg.files)
      ? fnv1a32(JSON.stringify(msg.files))
      : "0";
    const contentSig = makeContentSig(extractRawTextForSig(msg));
    return `fileMention:${ts}:${filesSig}:${contentSig}`;
  }
  if (msg.role === "bashExecution" || msg.role === "pythonExecution") {
    const cmdSig = fnv1a32(String(msg.command ?? ""));
    const outSig = makeContentSig(String(msg.output ?? ""));
    return `${msg.role}:${ts}:${cmdSig}:${outSig}`;
  }
  if (msg.role === "branchSummary" || msg.role === "compactionSummary") {
    const sumSig = makeContentSig(stripLeadingRefPrefix(String(msg.summary ?? "")));
    return `${msg.role}:${ts}:${sumSig}`;
  }
  return `${msg.role}:${ts}:${makeContentSig(extractRawTextForSig(msg))}`;
}

export function getPostResetBranch(branch: readonly SessionEntry[]): SessionEntry[] {
  let lastResetIdx = -1;
  for (let i = 0; i < branch.length; i++) {
    if (branch[i]?.type === "reset_boundary") {
      lastResetIdx = i;
    }
  }
  return lastResetIdx >= 0 ? branch.slice(lastResetIdx + 1) : [...branch];
}

function isBranchSummarySuppressedByRewindReport(
  postResetBranch: readonly SessionEntry[],
  idx: number
): boolean {
  for (let k = idx + 1; k < postResetBranch.length; k++) {
    const next = postResetBranch[k];
    if (!next) continue;
    if (next.type === "custom_message") {
      return next.customType === "rewind-report";
    }
    if (next.type === "message" || next.type === "branch_summary") {
      return false;
    }
  }
  return false;
}

function entryToAgentMessage(
  entry: SessionEntry,
  postResetBranch: readonly SessionEntry[],
  idx: number
): AgentMessage | null {
  if (entry.type === "message") {
    const m = entry.message;
    if (!m || typeof m !== "object") return null;
    if (m.excludeFromContext === true) return null;
    if (
      m.role === "assistant" &&
      (m.retryRecovery === true || isEmptyAssistantError(m))
    ) {
      return null;
    }
    return m;
  }

  if (entry.type === "custom_message") {
    if (entry.excludeFromContext === true) return null;
    if (
      typeof entry.customType === "string" &&
      HIDDEN_CUSTOM_TYPES.has(entry.customType)
    ) {
      return null;
    }
    if (!hasNonEmptyContent(entry.content)) return null;
    return {
      role: "custom",
      customType: entry.customType,
      content: entry.content,
      display: entry.display,
      details: entry.details,
      attribution: entry.attribution,
      timestamp: toEpochMs(entry.timestamp),
    };
  }

  if (entry.type === "branch_summary") {
    if (typeof entry.summary !== "string" || entry.summary.trim().length === 0) {
      return null;
    }
    if (isBranchSummarySuppressedByRewindReport(postResetBranch, idx)) {
      return null;
    }
    return {
      role: "branchSummary",
      summary: entry.summary,
      timestamp: toEpochMs(entry.timestamp),
    };
  }

  return null;
}

function isEventMessageExcluded(msg: AgentMessage): boolean {
  if (msg.excludeFromContext === true) return true;
  if (msg.role === "custom" || msg.role === "hookMessage") {
    if (
      typeof msg.customType === "string" &&
      HIDDEN_CUSTOM_TYPES.has(msg.customType)
    ) {
      return true;
    }
    if (!hasNonEmptyContent(msg.content)) return true;
  }
  if (
    msg.role === "assistant" &&
    (msg.retryRecovery === true || isEmptyAssistantError(msg))
  ) {
    return true;
  }
  return false;
}

function isSyntheticHeaderMessage(msg: AgentMessage): boolean {
  if (msg.role === "compactionSummary") return true;
  if (
    (msg.role === "custom" || msg.role === "hookMessage") &&
    typeof msg.customType === "string" &&
    SYNTHETIC_HEADER_CUSTOM_TYPES.has(msg.customType)
  ) {
    return true;
  }
  return false;
}

/**
 * Extract all monotonic `m0001..mNNNN` message-producing nodes from a session branch.
 */
export function extractBranchNodes(branch: readonly SessionEntry[]): {
  postResetBranch: SessionEntry[];
  allNodes: BranchMessageNode[];
  activeNodes: BranchMessageNode[];
  compactionFirstKeptIndex: number;
  nodeByEntryId: Map<string, BranchMessageNode>;
  nodeByRef: Map<string, BranchMessageNode>;
} {
  const postResetBranch = getPostResetBranch(branch);

  // Locate latest active compaction boundary
  let compactionFirstKeptIndex = -1;
  for (let i = postResetBranch.length - 1; i >= 0; i--) {
    const e = postResetBranch[i];
    if (
      e?.type === "compaction" &&
      typeof e.firstKeptEntryId === "string" &&
      e.firstKeptEntryId.length > 0
    ) {
      const keptIdx = postResetBranch.findIndex(
        (x) => x.id === e.firstKeptEntryId
      );
      if (keptIdx >= 0) {
        compactionFirstKeptIndex = keptIdx;
      }
      break;
    }
  }

  const allNodes: BranchMessageNode[] = [];
  const activeNodes: BranchMessageNode[] = [];
  const nodeByEntryId = new Map<string, BranchMessageNode>();
  const nodeByRef = new Map<string, BranchMessageNode>();
  const fpCounts = new Map<string, number>();

  let seq = 0;
  for (let idx = 0; idx < postResetBranch.length; idx++) {
    const entry = postResetBranch[idx]!;
    const msg = entryToAgentMessage(entry, postResetBranch, idx);
    if (!msg) continue;

    seq += 1;
    const ref = formatRef(seq);
    const fingerprint = computeMessageFingerprint(msg);
    const occ = fpCounts.get(fingerprint) ?? 0;
    fpCounts.set(fingerprint, occ + 1);
    const occurrenceKey = `${fingerprint}#${occ}`;

    // M6: >= compactionFirstKeptIndex (inclusive of firstKeptEntryId itself)
    const inActiveWindow =
      compactionFirstKeptIndex === -1 || idx >= compactionFirstKeptIndex;

    const node: BranchMessageNode = {
      entryId: entry.id,
      entry,
      message: msg,
      branchIndex: idx,
      seq,
      ref,
      fingerprint,
      occurrenceKey,
      inActiveWindow,
      isHumanUser: isHumanUserMessage(msg),
      timestamp: toEpochMs(msg.timestamp ?? entry.timestamp),
    };

    allNodes.push(node);
    nodeByEntryId.set(entry.id, node);
    nodeByRef.set(ref, node);
    if (inActiveWindow) {
      activeNodes.push(node);
    }
  }

  return {
    postResetBranch,
    allNodes,
    activeNodes,
    compactionFirstKeptIndex,
    nodeByEntryId,
    nodeByRef,
  };
}

function isNodeStrippableByJp(
  node: BranchMessageNode,
  activeNodes: readonly BranchMessageNode[],
  idx: number
): boolean {
  const m = node.message;
  if (m.role === "assistant") {
    if (m.stopReason === "aborted" || m.stopReason === "error") {
      return true;
    }
    // Check orphan toolCall-only assistant (no matching toolResult ahead)
    if (Array.isArray(m.content)) {
      const toolCalls = m.content.filter(
        (b): b is ToolCallContentBlock =>
          Boolean(b && typeof b === "object" && b.type === "toolCall")
      );
      if (toolCalls.length > 0) {
        const hasAnyResult = toolCalls.some((tc) => {
          for (let k = idx + 1; k < activeNodes.length; k++) {
            const candidate = activeNodes[k]?.message;
            if (
              candidate?.role === "toolResult" &&
              candidate.toolCallId === tc.id
            ) {
              return true;
            }
          }
          return false;
        });
        if (!hasAnyResult) return true;
      }
    }
  }
  if (m.role === "toolResult" && m.toolCallId) {
    // Check if paired with an aborted/error assistant
    for (let k = idx - 1; k >= 0; k--) {
      const prev = activeNodes[k]?.message;
      if (prev?.role === "assistant" && Array.isArray(prev.content)) {
        const matched = prev.content.some(
          (b) =>
            b &&
            typeof b === "object" &&
            b.type === "toolCall" &&
            (b as ToolCallContentBlock).id === m.toolCallId
        );
        if (matched) {
          return prev.stopReason === "aborted" || prev.stopReason === "error";
        }
      }
    }
  }
  return false;
}

function messagesMatchNode(
  msg: AgentMessage,
  msgFp: string,
  msgOccKey: string,
  node: BranchMessageNode,
  strictOcc: boolean
): boolean {
  if (msg.role === "toolResult" && node.message.role === "toolResult") {
    if (
      typeof msg.toolCallId === "string" &&
      msg.toolCallId.length > 0 &&
      msg.toolCallId === node.message.toolCallId
    ) {
      return true;
    }
  }
  if (strictOcc && msgOccKey === node.occurrenceKey) {
    return true;
  }
  if (msgFp === node.fingerprint) {
    return true;
  }
  // Tolerate minor timestamp serialization difference on custom_message / branch_summary
  if (
    (msg.role === "custom" || msg.role === "hookMessage") &&
    node.message.role === "custom" &&
    msg.customType === node.message.customType
  ) {
    const sigA = makeContentSig(extractRawTextForSig(msg));
    const sigB = makeContentSig(extractRawTextForSig(node.message));
    if (sigA === sigB && Math.abs(toEpochMs(msg.timestamp) - node.timestamp) <= 1000) {
      return true;
    }
  }
  if (
    msg.role === "branchSummary" &&
    node.message.role === "branchSummary" &&
    stripLeadingRefPrefix(String(msg.summary ?? "")) ===
      stripLeadingRefPrefix(String(node.message.summary ?? ""))
  ) {
    return true;
  }
  return false;
}

const EPHEMERAL_CUSTOM_TYPES = new Set([
  ...HIDDEN_CUSTOM_TYPES,
  "interrupted-thinking",
  "live-ended",
  "experimental_context_notes",
]);

function isPersistableTailPromptMessage(msg: AgentMessage): boolean {
  if (
    isHumanUserMessage(msg) ||
    msg.role === "fileMention" ||
    msg.role === "toolResult"
  ) {
    return true;
  }
  if (msg.role === "custom" || msg.role === "hookMessage") {
    if (msg.excludeFromContext === true) return false;
    if (
      typeof msg.customType === "string" &&
      EPHEMERAL_CUSTOM_TYPES.has(msg.customType)
    ) {
      return false;
    }
    return hasNonEmptyContent(msg.content);
  }
  return false;
}

/**
 * Forward-tolerant two-pointer alignment between live `event.messages` and persisted branch nodes.
 * - Symmetrically skips `excludeFromContext: true` and hidden/empty custom messages.
 * - Allows branch pointer `j` to advance past nodes stripped by omp's `jp()` on resume/tree nav.
 * - Detects Live Steering isolated subarrays without length assumptions.
 * - Assigns stable monotonic `mXXXX` ONLY to persistable Turn 0 / tail user-prompt messages
 *   (strictly after the last matched persisted node). Mid-history or ephemeral agent/developer
 *   injections (e.g. omp unexpected-stop-retry / empty-stop-retry) are left with `ref: undefined`
 *   so their text never mutates as `allNodes.length` grows across turns (preventing prefix cache busting).
 */
export function alignMessagesWithBranch(
  eventMessages: readonly AgentMessage[],
  branch: readonly SessionEntry[]
): AlignmentResult {
  const {
    postResetBranch,
    allNodes,
    activeNodes,
    compactionFirstKeptIndex,
    nodeByEntryId,
    nodeByRef,
  } = extractBranchNodes(branch);

  // Precompute fingerprints and occurrence keys on eventMessages (matching activeNodes window)
  const msgFps: string[] = new Array(eventMessages.length);
  const msgOccKeys: string[] = new Array(eventMessages.length);
  const msgFpCounts = new Map<string, number>();

  for (let i = 0; i < eventMessages.length; i++) {
    const m = eventMessages[i]!;
    if (isEventMessageExcluded(m) || isSyntheticHeaderMessage(m)) {
      msgFps[i] = "";
      msgOccKeys[i] = "";
      continue;
    }
    const fp = computeMessageFingerprint(m);
    const occ = msgFpCounts.get(fp) ?? 0;
    msgFpCounts.set(fp, occ + 1);
    msgFps[i] = fp;
    msgOccKeys[i] = `${fp}#${occ}`;
  }

  // Recompute occurrence counts on activeNodes so post-compaction occurrence keys match eventMessages
  const activeFpCounts = new Map<string, number>();
  const activeOccKeys: string[] = new Array(activeNodes.length);
  for (let j = 0; j < activeNodes.length; j++) {
    const fp = activeNodes[j]!.fingerprint;
    const occ = activeFpCounts.get(fp) ?? 0;
    activeFpCounts.set(fp, occ + 1);
    activeOccKeys[j] = `${fp}#${occ}`;
  }

  const slots: AlignedSlot[] = [];
  let j = 0;
  let matchedCount = 0;
  let lastMatchedSlotIdx = -1;

  for (let i = 0; i < eventMessages.length; i++) {
    const msg = eventMessages[i]!;

    if (isEventMessageExcluded(msg)) {
      slots.push({ msgIndex: i, message: msg, kind: "excluded" });
      continue;
    }

    if (isSyntheticHeaderMessage(msg)) {
      slots.push({ msgIndex: i, message: msg, kind: "syntheticHeader" });
      continue;
    }

    const fp = msgFps[i]!;
    const occKey = msgOccKeys[i]!;

    let matchedIdx = -1;
    if (j < activeNodes.length) {
      const candidate = activeNodes[j]!;
      const candWithLocalOcc: BranchMessageNode = {
        ...candidate,
        occurrenceKey: activeOccKeys[j]!,
      };
      if (messagesMatchNode(msg, fp, occKey, candWithLocalOcc, true)) {
        matchedIdx = j;
      } else {
        // Forward-tolerant scan: skip nodes stripped by jp() (aborted/error/orphan toolCall)
        // or exact strong-fingerprint matches ahead.
        for (let k = j + 1; k < activeNodes.length; k++) {
          const ahead = activeNodes[k]!;
          const aheadWithLocalOcc: BranchMessageNode = {
            ...ahead,
            occurrenceKey: activeOccKeys[k]!,
          };
          if (messagesMatchNode(msg, fp, occKey, aheadWithLocalOcc, false)) {
            matchedIdx = k;
            break;
          }
        }
      }
    }

    if (matchedIdx >= 0) {
      const node = activeNodes[matchedIdx]!;
      j = matchedIdx + 1;
      matchedCount += 1;
      lastMatchedSlotIdx = slots.length;
      slots.push({
        msgIndex: i,
        message: msg,
        kind: "matched",
        node,
        ref: node.ref,
        entryId: node.entryId,
      });
    } else {
      // Unpersisted message: temporary ref assignment is deferred until we know
      // whether this slot sits strictly in the unpersisted tail (after lastMatchedSlotIdx).
      slots.push({
        msgIndex: i,
        message: msg,
        kind: "unpersisted",
      });
    }
  }

  // Assign stable monotonic `mXXXX` ONLY to persistable tail user-prompt messages
  // (Turn 0 prompt / steering / fileMention strictly after the last matched persisted node).
  // Never assign shifting refs to mid-history unpersisted messages or ephemeral agent/developer
  // injections (e.g., omp unexpected-stop-retry / empty-stop-retry / malformed-function-call-retry),
  // which are never persisted to sessionManager and would otherwise get a brand-new `[mXXXX]`
  // prefix on every single turn and bust the LLM prefix cache from that message onward.
  let unpersistedOffset = 0;
  for (let sIdx = lastMatchedSlotIdx + 1; sIdx < slots.length; sIdx++) {
    const slot = slots[sIdx]!;
    if (
      slot.kind === "unpersisted" &&
      isPersistableTailPromptMessage(slot.message)
    ) {
      unpersistedOffset += 1;
      slot.ref = formatRef(allNodes.length + unpersistedOffset);
    }
  }

  // Live Steering detection without length assumption:
  // If branch already has survivable active nodes, yet ZERO messages in eventMessages matched
  // any persisted node, this is an isolated Live Steering subarray -> passthrough!
  const hasSurvivableActiveNode = activeNodes.some(
    (node, idx) => !isNodeStrippableByJp(node, activeNodes, idx)
  );
  const isLiveSteering =
    activeNodes.length > 0 && hasSurvivableActiveNode && matchedCount === 0;

  return {
    isLiveSteering,
    postResetBranch,
    allNodes,
    activeNodes,
    compactionFirstKeptIndex,
    slots,
    nodeByEntryId,
    nodeByRef,
  };
}
