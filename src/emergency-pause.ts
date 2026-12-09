import { isHumanUserMessage } from "./branch-align.ts";
import { formatTokens } from "./tokens.ts";
import type {
  AgentMessage,
  EmergencyPauseSnapshot,
  ToolCallContentBlock,
} from "./types.ts";

const MANUAL_RESCUE_TOOL_NAMES = new Set(["molt_status", "compress"]);

/**
 * Returns true if a real human user message appears after the last completed
 * (non-aborted, non-error) assistant message. Distinguishes manual human
 * prompts (and human steering messages) from unattended tool-loop continuations
 * and agent-attributed continuations such as `goal-continuation`.
 */
export function hasHumanUserSinceLastAssistant(
  messages: readonly AgentMessage[]
): boolean {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (!m) continue;
    if (
      m.role === "assistant" &&
      m.stopReason !== "aborted" &&
      m.stopReason !== "error"
    ) {
      return false;
    }
    if (isHumanUserMessage(m)) {
      return true;
    }
  }
  return false;
}

/**
 * Returns true if an assistant message issued at least one tool call and ALL
 * of its tool calls are molt management tools (`molt_status` / `compress`).
 */
export function isMoltManagementToolTurn(
  message: AgentMessage | undefined
): boolean {
  if (!message || message.role !== "assistant" || !Array.isArray(message.content)) {
    return false;
  }
  let toolCallCount = 0;
  for (const block of message.content) {
    if (!block || typeof block !== "object" || block.type !== "toolCall") {
      continue;
    }
    toolCallCount += 1;
    const tc = block as ToolCallContentBlock;
    if (!MANUAL_RESCUE_TOOL_NAMES.has(tc.name)) {
      return false;
    }
  }
  return toolCallCount > 0;
}

export interface EmergencyPauseContextInput {
  messages: readonly AgentMessage[];
  awaitingPostFoldUsage: boolean;
}

export interface EmergencyPauseTurnEndInput {
  message: AgentMessage | undefined;
  promptTokens: number;
  contextWindow: number;
  thresholdPct: number;
  awaitingPostFoldUsage: boolean;
  turnSeq: number;
}

export interface EmergencyPauseAction {
  shouldAbort: boolean;
  notification: string | null;
}

/**
 * Guards against unattended context overflow at >= emergencyThresholdPct (default 95%).
 *
 * Behavior:
 * - When real measured upstream prompt usage in `turn_end` reaches >= thresholdPct,
 *   surfaces a warning toast + status-bar badge and requests `ctx.abort()` so unattended
 *   tool loops and active `goal` mode pause cleanly for manual user action.
 * - While paused, `context` acts as a backstop that blocks any unattended continuation
 *   (such as `goal-continuation` or a racing tool loop) before an LLM call is sent.
 * - Does NOT trigger on unverified heuristic estimates (avoids false pauses at 88%-92%)
 *   and does NOT fall back to host built-in auto-compaction.
 * - Allows explicit human follow-up prompts (`hasHumanUserSinceLastAssistant`) to run
 *   so the user can ask the model to call `compress` (including 1 grace turn if the
 *   model calls `molt_status` first or retries a rejected `compress` call), and exempts
 *   turns immediately following a committed `compress` fold (`awaitingPostFoldUsage`).
 * - Clears automatically once measured prompt usage drops below thresholdPct, or on
 *   session/branch/compact/toggle reset.
 */
export class EmergencyPauseGuard {
  private activePause: EmergencyPauseSnapshot | null = null;
  private manualTurnActive = false;
  private manualToolGraceUsed = false;
  private allowNextUnattendedTurnForGrace = false;
  private notifiedForCurrentEpisode = false;

  public getActivePause(): EmergencyPauseSnapshot | null {
    return this.activePause ? { ...this.activePause } : null;
  }

  public isPaused(): boolean {
    return this.activePause !== null;
  }

  public reset(): void {
    this.activePause = null;
    this.manualTurnActive = false;
    this.manualToolGraceUsed = false;
    this.allowNextUnattendedTurnForGrace = false;
    this.notifiedForCurrentEpisode = false;
  }

  public formatStatusBarBadge(): string | null {
    if (!this.activePause) return null;
    const pct = Math.round(this.activePause.usagePct * 100);
    return `⚠ ${pct}% paused`;
  }

  public formatNotification(snap: EmergencyPauseSnapshot): string {
    const pct = (snap.usagePct * 100).toFixed(1);
    const threshPct = Math.round(snap.thresholdPct * 100);
    return `molt warning: context reached ${pct}% (${formatTokens(snap.promptTokens)} / ${formatTokens(snap.contextWindow)}, threshold ${threshPct}%). Session paused — ask the model to call compress, run /compact, or start a new session.`;
  }

  public evaluateContext(input: EmergencyPauseContextInput): EmergencyPauseAction {
    const { messages, awaitingPostFoldUsage } = input;

    if (hasHumanUserSinceLastAssistant(messages)) {
      this.allowNextUnattendedTurnForGrace = false;
      if (this.activePause !== null) {
        this.manualTurnActive = true;
        this.manualToolGraceUsed = false;
      } else {
        this.manualTurnActive = false;
        this.manualToolGraceUsed = false;
      }
      return { shouldAbort: false, notification: null };
    }

    // Unattended continuation (tool loop, goal-continuation, auto-continue, etc.)
    if (awaitingPostFoldUsage) {
      this.allowNextUnattendedTurnForGrace = false;
      return { shouldAbort: false, notification: null };
    }

    if (this.allowNextUnattendedTurnForGrace) {
      this.allowNextUnattendedTurnForGrace = false;
      return { shouldAbort: false, notification: null };
    }

    if (this.activePause !== null) {
      const notification = !this.notifiedForCurrentEpisode
        ? this.formatNotification(this.activePause)
        : null;
      if (notification) {
        this.notifiedForCurrentEpisode = true;
      }
      return { shouldAbort: true, notification };
    }

    return { shouldAbort: false, notification: null };
  }

  public evaluateTurnEnd(input: EmergencyPauseTurnEndInput): EmergencyPauseAction {
    const {
      message,
      promptTokens,
      contextWindow,
      thresholdPct,
      awaitingPostFoldUsage,
      turnSeq,
    } = input;

    const stopReason = message?.stopReason;
    if (stopReason === "aborted" || stopReason === "error") {
      // Preserve pause state across our own synthetic abort turn_end without re-triggering.
      this.allowNextUnattendedTurnForGrace = false;
      return { shouldAbort: false, notification: null };
    }

    if (awaitingPostFoldUsage) {
      // A compress fold just committed during this turn; let the post-fold turn settle.
      this.allowNextUnattendedTurnForGrace = false;
      return { shouldAbort: false, notification: null };
    }

    if (promptTokens <= 0 || contextWindow <= 0) {
      return { shouldAbort: false, notification: null };
    }

    const usagePct = promptTokens / contextWindow;
    if (usagePct < thresholdPct) {
      this.reset();
      return { shouldAbort: false, notification: null };
    }

    // Usage >= thresholdPct.
    // During a human-initiated manual rescue turn, grant at most 1 follow-up turn
    // if the model only called `molt_status` (inspecting refs) or a rejected `compress`
    // call so it can immediately execute/retry `compress` without forcing a second user prompt.
    if (
      this.manualTurnActive &&
      !this.manualToolGraceUsed &&
      stopReason === "toolUse" &&
      isMoltManagementToolTurn(message)
    ) {
      this.manualToolGraceUsed = true;
      this.allowNextUnattendedTurnForGrace = true;
      this.activePause = {
        promptTokens,
        contextWindow,
        usagePct,
        thresholdPct,
        triggeredAtTurnSeq: this.activePause?.triggeredAtTurnSeq ?? turnSeq,
      };
      return { shouldAbort: false, notification: null };
    }

    const wasActive = this.activePause !== null;
    const wasManualTurn = this.manualTurnActive;
    this.activePause = {
      promptTokens,
      contextWindow,
      usagePct,
      thresholdPct,
      triggeredAtTurnSeq: wasActive ? this.activePause!.triggeredAtTurnSeq : turnSeq,
    };
    this.manualTurnActive = false;
    this.manualToolGraceUsed = false;
    this.allowNextUnattendedTurnForGrace = false;

    const shouldNotify =
      !wasActive || !this.notifiedForCurrentEpisode || wasManualTurn;
    const notification = shouldNotify
      ? this.formatNotification(this.activePause)
      : null;
    if (shouldNotify) {
      this.notifiedForCurrentEpisode = true;
    }

    return { shouldAbort: true, notification };
  }
}
