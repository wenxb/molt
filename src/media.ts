import type {
  AgentMessage,
  ContentBlock,
  FoldedImageRef,
  ImageContentBlock,
} from "./types.ts";

export const MAX_MEDIA_REFS = 32;

const URL_RE = /\b(?:https?|s3|gs|file|local):\/\/[^\s<>"'`)\]}]+/gi;
const FILE_ID_RE = /\b(?:file-[A-Za-z0-9_-]{8,}|file_[A-Za-z0-9_-]{8,}|files\/[A-Za-z0-9_-]{8,})\b/g;

// Query parameter names indicating ephemeral/signed URLs that must not be frozen
const EPHEMERAL_QUERY_PARAMS = new Set([
  "x-amz-signature",
  "x-amz-credential",
  "x-amz-security-token",
  "x-amz-algorithm",
  "x-amz-date",
  "x-amz-expires",
  "x-goog-signature",
  "x-goog-credential",
  "x-goog-expires",
  "expires",
  "signature",
  "sig",
  "token",
  "access_token",
  "auth",
  "sas",
  "se",
  "sp",
  "sv",
  "sr",
  "policy",
  "key-pair-id",
  "awsaccesskeyid",
]);

const MIME_EXTENSION_WHITELIST: Record<string, string> = {
  "image/png": ".png",
  "image/jpeg": ".jpg",
  "image/jpg": ".jpg",
  "image/gif": ".gif",
  "image/webp": ".webp",
  "image/svg+xml": ".svg",
  "image/bmp": ".bmp",
  "image/tiff": ".tiff",
  "image/avif": ".avif",
  "image/x-icon": ".ico",
};

/**
 * Map a MIME type to a safe whitelisted file extension (prevents path injection).
 */
export function mimeToSafeExtension(mimeType: string | undefined): string {
  if (!mimeType || typeof mimeType !== "string") return ".bin";
  const normalized = mimeType.split(";")[0]?.trim().toLowerCase() ?? "";
  return MIME_EXTENSION_WHITELIST[normalized] ?? ".bin";
}

function trimTrailingPunctuation(raw: string): string {
  return raw.replace(/[.,;:!?'")\]}>]+$/, "");
}

/**
 * Returns true if a URL appears to be an ephemeral/signed URL containing temporary credentials.
 */
export function isEphemeralSignedUrl(rawUrl: string): boolean {
  const qIdx = rawUrl.indexOf("?");
  if (qIdx === -1) return false;
  const queryStr = rawUrl.slice(qIdx + 1).split("#")[0] ?? "";
  if (!queryStr) return false;

  for (const part of queryStr.split("&")) {
    const eqIdx = part.indexOf("=");
    const key = (eqIdx >= 0 ? part.slice(0, eqIdx) : part)
      .trim()
      .toLowerCase();
    if (key && EPHEMERAL_QUERY_PARAMS.has(key)) {
      return true;
    }
  }
  return false;
}

/**
 * Extract persistent URLs and File-IDs from a text string.
 * Ephemeral signed URLs are filtered out; output is deduped and capped at MAX_MEDIA_REFS.
 */
export function extractPersistentRefsFromText(
  text: string,
  limit = MAX_MEDIA_REFS
): string[] {
  if (!text) return [];
  const seen = new Set<string>();
  const out: string[] = [];

  const pushRef = (ref: string): void => {
    if (out.length >= limit) return;
    if (!ref || seen.has(ref)) return;
    seen.add(ref);
    out.push(ref);
  };

  URL_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = URL_RE.exec(text)) !== null) {
    const cleaned = trimTrailingPunctuation(match[0]);
    if (!cleaned) continue;
    if (isEphemeralSignedUrl(cleaned)) continue;
    pushRef(cleaned);
    if (out.length >= limit) return out;
  }

  FILE_ID_RE.lastIndex = 0;
  while ((match = FILE_ID_RE.exec(text)) !== null) {
    const id = match[0];
    // Avoid matching substrings already captured as part of a URL path unless standalone
    let partOfUrl = false;
    for (const existing of seen) {
      if (existing.includes(id)) {
        partOfUrl = true;
        break;
      }
    }
    if (!partOfUrl) {
      pushRef(id);
      if (out.length >= limit) return out;
    }
  }

  return out;
}

function collectTextForMediaScan(msg: AgentMessage): string[] {
  const texts: string[] = [];
  if (typeof msg.content === "string") {
    texts.push(msg.content);
  } else if (Array.isArray(msg.content)) {
    for (const block of msg.content) {
      if (!block || typeof block !== "object") continue;
      if (block.type === "text" && typeof block.text === "string") {
        texts.push(block.text);
      } else if (block.type === "image") {
        const img = block as ImageContentBlock;
        if (typeof img.url === "string") texts.push(img.url);
        if (typeof img.source?.url === "string") texts.push(img.source.url);
      } else if (block.type === "toolCall") {
        if (typeof block.arguments === "string") {
          texts.push(block.arguments);
        } else if (block.arguments && typeof block.arguments === "object") {
          texts.push(JSON.stringify(block.arguments));
        }
      }
    }
  }
  if (typeof msg.output === "string") texts.push(msg.output);
  if (typeof msg.summary === "string") texts.push(msg.summary);
  return texts;
}

/**
 * Extract persistent media refs from a list of messages (once at fold time).
 */
export function extractMediaRefsFromMessages(
  messages: readonly AgentMessage[],
  limit = MAX_MEDIA_REFS
): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const msg of messages) {
    for (const text of collectTextForMediaScan(msg)) {
      for (const ref of extractPersistentRefsFromText(text, limit)) {
        if (!seen.has(ref)) {
          seen.add(ref);
          out.push(ref);
          if (out.length >= limit) return out;
        }
      }
    }
  }
  return out;
}

/**
 * Deduplicated union of multiple mediaRef lists (used in T2/T3 distillation and rewrite).
 */
export function mergeMediaRefs(
  ...lists: Array<readonly string[] | undefined>
): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of lists) {
    if (!list) continue;
    for (const item of list) {
      const trimmed = item.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      if (/^https?:\/\//i.test(trimmed) && isEphemeralSignedUrl(trimmed)) {
        continue;
      }
      seen.add(trimmed);
      out.push(trimmed);
      if (out.length >= MAX_MEDIA_REFS) return out;
    }
  }
  return out;
}

/**
 * Extract folded image index entries from a list of covered message nodes.
 */
export function extractFoldedImages(
  nodes: ReadonlyArray<{ entryId: string; ref: string; message: AgentMessage }>
): FoldedImageRef[] {
  const images: FoldedImageRef[] = [];
  for (const node of nodes) {
    const content = node.message.content;
    if (!Array.isArray(content)) continue;
    for (let idx = 0; idx < content.length; idx++) {
      const block = content[idx] as ContentBlock | undefined;
      if (!block || block.type !== "image") continue;
      const img = block as ImageContentBlock;
      const mimeType =
        (typeof img.mimeType === "string" && img.mimeType) ||
        (typeof img.mediaType === "string" && img.mediaType) ||
        (typeof img.source?.media_type === "string" && img.source.media_type) ||
        "application/octet-stream";
      images.push({
        entryId: node.entryId,
        ref: node.ref,
        blockIndex: idx,
        mimeType,
      });
    }
  }
  return images;
}

/**
 * Ensure frozen `mediaRefs` (and optional folded image index notes) are embedded
 * in the persisted summary text once at fold/rewrite time so summaries are 100% deterministic
 * and cross-tier lossless without ever rescanning live messages on subsequent turns.
 */
export function embedMediaRefsInSummary(
  summary: string,
  mediaRefs: readonly string[],
  mediaImages?: readonly FoldedImageRef[]
): string {
  const missingRefs = mediaRefs.filter((ref) => !summary.includes(ref));
  const imageTags = (mediaImages ?? []).map(
    (img) => `image:${img.ref}#${img.blockIndex}(${img.mimeType})`
  );
  const missingImages = imageTags.filter((tag) => !summary.includes(tag));

  const allMissing = [...missingRefs, ...missingImages];
  if (allMissing.length === 0) {
    return summary;
  }

  const trimmed = summary.trimEnd();
  if (/(?:^|\n)MEDIA REFS:/i.test(trimmed)) {
    return `${trimmed}\nMEDIA REFS (inherited): ${allMissing.join(", ")}`;
  }
  return `${trimmed}\nMEDIA REFS: ${allMissing.join(", ")}`;
}
