import type {
  AgentMessage,
  ContentBlock,
  ContentBreakdown,
  ImageContentBlock,
  ToolCallContentBlock,
} from "./types.ts";

// CJK Unified Ideographs, Hiragana, Katakana, Hangul, CJK punctuation/fullwidth
const CJK_CHAR_RE =
  /[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]/g;

const FENCED_CODE_RE = /```[\s\S]*?```/g;

/**
 * Estimate token count for plain text (handles CJK vs ASCII accurately).
 * Pure ASCII -> chars / 4; CJK -> ~1.2 tokens per character.
 */
export function estimateTextTokens(text: string): number {
  if (!text) return 0;
  const cjkMatches = text.match(CJK_CHAR_RE);
  const cjkCount = cjkMatches ? cjkMatches.length : 0;
  const nonCjkCount = text.length - cjkCount;
  return Math.ceil(cjkCount * 1.2 + nonCjkCount / 4);
}

/**
 * Estimate vision token cost of an image content block.
 */
export function estimateImageTokens(block: ImageContentBlock): number {
  const b64 =
    typeof block.data === "string"
      ? block.data
      : typeof block.source?.data === "string"
        ? block.source.data
        : "";
  if (b64.length > 0) {
    return Math.min(1_600, Math.max(256, Math.ceil(b64.length / 750)));
  }
  return 1_000;
}

export function extractPlainTextFromContent(
  content: string | ContentBlock[] | undefined
): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const block of content) {
    if (!block || typeof block !== "object") continue;
    if (block.type === "text" && typeof block.text === "string") {
      parts.push(block.text);
    } else if (block.type === "thinking") {
      const t =
        typeof block.thinking === "string"
          ? block.thinking
          : typeof block.text === "string"
            ? block.text
            : "";
      if (t) parts.push(t);
    } else if (block.type === "toolCall") {
      const tc = block as ToolCallContentBlock;
      const argsStr =
        typeof tc.arguments === "string"
          ? tc.arguments
          : tc.arguments !== undefined
            ? JSON.stringify(tc.arguments)
            : "";
      parts.push(`${tc.name}(${argsStr})`);
    }
  }
  return parts.join("\n");
}

export function isFoldedBlockMessage(msg: AgentMessage): boolean {
  if (msg.role === "compactionSummary") return true;
  if (msg.role === "user" && msg.synthetic === true) {
    const text = extractPlainTextFromContent(msg.content);
    if (text.startsWith("[Folded Context b")) return true;
  }
  return false;
}

function estimateCodeAndProseTokens(text: string): {
  codeTokens: number;
  textTokens: number;
} {
  if (!text) return { codeTokens: 0, textTokens: 0 };
  let codeChars = 0;
  let codeTokens = 0;
  FENCED_CODE_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = FENCED_CODE_RE.exec(text)) !== null) {
    codeChars += match[0].length;
    codeTokens += estimateTextTokens(match[0]);
  }
  if (codeChars === 0) {
    return { codeTokens: 0, textTokens: estimateTextTokens(text) };
  }
  const stripped = text.replace(FENCED_CODE_RE, "");
  return {
    codeTokens,
    textTokens: estimateTextTokens(stripped),
  };
}

/**
 * Estimate token count and content category breakdown for a single AgentMessage.
 */
export function profileSingleMessage(
  msg: AgentMessage,
  isFoldBlock?: boolean
): {
  toolTokens: number;
  codeTokens: number;
  summaryTokens: number;
  textTokens: number;
  totalTokens: number;
} {
  const folded = isFoldBlock ?? isFoldedBlockMessage(msg);
  let toolTokens = 0;
  let codeTokens = 0;
  let summaryTokens = 0;
  let textTokens = 0;
  const framing = 4;

  if (msg.role === "bashExecution" || msg.role === "pythonExecution") {
    const cmd = typeof msg.command === "string" ? msg.command : "";
    const out = typeof msg.output === "string" ? msg.output : "";
    toolTokens = estimateTextTokens(cmd) + estimateTextTokens(out) + framing;
  } else if (msg.role === "branchSummary" || msg.role === "compactionSummary") {
    const text =
      typeof msg.summary === "string"
        ? msg.summary
        : extractPlainTextFromContent(msg.content);
    summaryTokens = estimateTextTokens(text) + framing;
  } else if (msg.role === "fileMention") {
    const filesStr = Array.isArray(msg.files) ? JSON.stringify(msg.files) : "";
    const contentStr = extractPlainTextFromContent(msg.content);
    toolTokens =
      estimateTextTokens(filesStr) + estimateTextTokens(contentStr) + framing;
  } else if (folded) {
    const text = extractPlainTextFromContent(msg.content);
    summaryTokens = estimateTextTokens(text) + framing;
  } else if (msg.role === "toolResult") {
    if (typeof msg.content === "string") {
      toolTokens = estimateTextTokens(msg.content) + framing;
    } else if (Array.isArray(msg.content)) {
      let sum = framing;
      for (const block of msg.content) {
        if (!block || typeof block !== "object") continue;
        if (block.type === "text" && typeof block.text === "string") {
          sum += estimateTextTokens(block.text);
        } else if (block.type === "image") {
          sum += estimateImageTokens(block as ImageContentBlock);
        } else {
          sum += estimateTextTokens(JSON.stringify(block));
        }
      }
      toolTokens = sum;
    } else {
      toolTokens = framing;
    }
  } else if (typeof msg.content === "string") {
    const split = estimateCodeAndProseTokens(msg.content);
    codeTokens = split.codeTokens;
    textTokens = split.textTokens + framing;
  } else if (Array.isArray(msg.content)) {
    textTokens += framing;
    for (const block of msg.content) {
      if (!block || typeof block !== "object") continue;
      if (block.type === "text" && typeof block.text === "string") {
        const split = estimateCodeAndProseTokens(block.text);
        codeTokens += split.codeTokens;
        textTokens += split.textTokens;
      } else if (block.type === "image") {
        toolTokens += estimateImageTokens(block as ImageContentBlock);
      } else if (block.type === "toolCall") {
        const tc = block as ToolCallContentBlock;
        const argsStr =
          typeof tc.arguments === "string"
            ? tc.arguments
            : tc.arguments !== undefined
              ? JSON.stringify(tc.arguments)
              : "";
        toolTokens += estimateTextTokens(tc.name) + estimateTextTokens(argsStr) + 8;
      } else if (block.type === "thinking") {
        const t =
          typeof block.thinking === "string"
            ? block.thinking
            : typeof block.text === "string"
              ? block.text
              : "";
        textTokens += estimateTextTokens(t);
      } else if (
        block.type === "redactedThinking" ||
        block.type === "redacted_thinking"
      ) {
        textTokens += 32;
      } else {
        toolTokens += estimateTextTokens(JSON.stringify(block));
      }
    }
  } else {
    textTokens = framing;
  }

  const totalTokens = toolTokens + codeTokens + summaryTokens + textTokens;
  return { toolTokens, codeTokens, summaryTokens, textTokens, totalTokens };
}

export function estimateMessageTokens(msg: AgentMessage): number {
  return profileSingleMessage(msg).totalTokens;
}

export function estimateMessagesTokens(messages: readonly AgentMessage[]): number {
  let total = 0;
  for (const msg of messages) {
    total += estimateMessageTokens(msg);
  }
  return total;
}

export function buildContentBreakdown(
  messages: readonly AgentMessage[]
): ContentBreakdown {
  let toolTokens = 0;
  let codeTokens = 0;
  let summaryTokens = 0;
  let textTokens = 0;

  for (const msg of messages) {
    const p = profileSingleMessage(msg);
    toolTokens += p.toolTokens;
    codeTokens += p.codeTokens;
    summaryTokens += p.summaryTokens;
    textTokens += p.textTokens;
  }

  const totalTokens = toolTokens + codeTokens + summaryTokens + textTokens;
  const nonSummary = toolTokens + codeTokens + textTokens;
  const denom = nonSummary > 0 ? nonSummary : 1;

  const toolPct = nonSummary > 0 ? Math.round((toolTokens / denom) * 100) : 0;
  const codePct = nonSummary > 0 ? Math.round((codeTokens / denom) * 100) : 0;
  const textPct =
    nonSummary > 0 ? Math.max(0, 100 - toolPct - codePct) : 0;

  return {
    toolTokens,
    codeTokens,
    summaryTokens,
    textTokens,
    totalTokens,
    toolPct,
    codePct,
    textPct,
  };
}

/**
 * Format token counts concisely (e.g. 68400 -> "68.4K", 700 -> "0.7K", 85 -> "85").
 */
export function formatTokens(tokens: number): string {
  const abs = Math.abs(tokens);
  if (abs >= 100) {
    return `${(tokens / 1000).toFixed(1)}K`;
  }
  return `${Math.round(tokens)}`;
}

/**
 * Format epoch ms into deterministic UTC/local "YYYY-MM-DD HH:mm" or "HH:mm".
 * Uses local system time consistently or deterministic ISO slice if invalid.
 */
export function formatOccurredRange(startMs: number, endMs: number): string {
  const s = new Date(Number.isFinite(startMs) && startMs > 0 ? startMs : 0);
  const e = new Date(Number.isFinite(endMs) && endMs > 0 ? endMs : s.getTime());

  const pad = (n: number): string => String(n).padStart(2, "0");
  const datePart = (d: Date): string =>
    `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
  const timePart = (d: Date): string =>
    `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;

  const sDate = datePart(s);
  const eDate = datePart(e);
  if (sDate === eDate) {
    return `${sDate} ${timePart(s)}–${timePart(e)}`;
  }
  return `${sDate} ${timePart(s)} – ${eDate} ${timePart(e)}`;
}
