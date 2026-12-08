import { HIDDEN_CUSTOM_TYPES } from "./branch-align.ts";
import type { AgentMessage, ContentBlock } from "./types.ts";

const EXISTING_REF_RE = /^\[m\d+\](?:\s|$)/;

const SKIPPED_CUSTOM_TYPES = new Set([
  ...HIDDEN_CUSTOM_TYPES,
  "live-ended",
  "experimental_context_notes",
]);

const STAMPABLE_ROLES = new Set([
  "user",
  "developer",
  "hookMessage",
  "custom",
  "toolResult",
  "branchSummary",
]);

function hasExistingRefPrefix(text: string): boolean {
  return EXISTING_REF_RE.test(text);
}

function stampRichTextArrayInPlace(arr: unknown[], ref: string): void {
  if (arr.length > 0 && typeof arr[0] === "string" && hasExistingRefPrefix(arr[0])) {
    return;
  }
  arr.unshift(`[${ref}] `);
}

function stampContentBlocksInPlace(
  blocks: ContentBlock[],
  ref: string
): void {
  for (const block of blocks) {
    if (block && typeof block === "object" && block.type === "text") {
      const text = typeof block.text === "string" ? block.text : "";
      if (!hasExistingRefPrefix(text)) {
        block.text = text.length > 0 ? `[${ref}] ${text}` : `[${ref}]`;
      }
      return;
    }
  }
  // No text block found (e.g. image-only user or toolResult) -> prepend a minimal anchor text block
  blocks.unshift({ type: "text", text: `[${ref}]` });
}

/**
 * Inbound-Only idempotent in-place `[mXXXX] ` stamping.
 * - Preserves omp's `ZYt` Symbol on `msg` by mutating properties in-place.
 * - 100% zero-byte untouched for: `assistant`, `bashExecution`, `pythonExecution`, `fileMention`,
 *   `compactionSummary`, `excludeFromContext: true`, and hidden customTypes.
 * - Syncs `user.richText` and `custom.details.bodyRichText`.
 * - Strictly preserves `toolResult.content` as an array.
 */
export function stampMessageInPlace(msg: AgentMessage, ref: string): boolean {
  if (!msg || !ref) return false;
  if (msg.excludeFromContext === true) return false;
  if (!STAMPABLE_ROLES.has(msg.role)) return false;

  // Never stamp folded synthetic blocks
  if (msg.role === "user" && msg.synthetic === true) {
    return false;
  }

  if (msg.role === "custom" || msg.role === "hookMessage") {
    if (
      typeof msg.customType === "string" &&
      SKIPPED_CUSTOM_TYPES.has(msg.customType)
    ) {
      return false;
    }
  }

  if (msg.role === "toolResult") {
    if (Array.isArray(msg.content)) {
      stampContentBlocksInPlace(msg.content, ref);
    } else if (typeof msg.content === "string") {
      const text = hasExistingRefPrefix(msg.content)
        ? msg.content
        : msg.content.length > 0
          ? `[${ref}] ${msg.content}`
          : `[${ref}]`;
      msg.content = [{ type: "text", text }];
    } else {
      msg.content = [{ type: "text", text: `[${ref}]` }];
    }
    return true;
  }

  if (msg.role === "branchSummary") {
    if (typeof msg.summary === "string" && !hasExistingRefPrefix(msg.summary)) {
      msg.summary = `[${ref}] ${msg.summary}`;
    }
    if (typeof msg.content === "string" && !hasExistingRefPrefix(msg.content)) {
      msg.content = `[${ref}] ${msg.content}`;
    } else if (Array.isArray(msg.content)) {
      stampContentBlocksInPlace(msg.content, ref);
    }
    return true;
  }

  // user, developer, hookMessage, custom
  if (typeof msg.content === "string") {
    if (!hasExistingRefPrefix(msg.content)) {
      msg.content =
        msg.content.length > 0 ? `[${ref}] ${msg.content}` : `[${ref}]`;
    }
  } else if (Array.isArray(msg.content)) {
    stampContentBlocksInPlace(msg.content, ref);
  }

  if (msg.role === "user" && Array.isArray(msg.richText)) {
    stampRichTextArrayInPlace(msg.richText, ref);
  }

  if (
    (msg.role === "custom" || msg.role === "hookMessage") &&
    msg.details &&
    typeof msg.details === "object" &&
    Array.isArray(msg.details.bodyRichText)
  ) {
    stampRichTextArrayInPlace(msg.details.bodyRichText, ref);
  }

  return true;
}
