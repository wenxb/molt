import { alignMessagesWithBranch, extractBranchNodes } from "./branch-align.ts";
import { CacheLedger } from "./cache-ledger.ts";
import { refreshStatusBar, registerMoltCommand } from "./commands.ts";
import { computeEffectiveThresholds, loadConfig } from "./config.ts";
import {
  EconomicsEngine,
  extractPromptTokensFromUsage,
} from "./economics.ts";
import { EmergencyPauseGuard } from "./emergency-pause.ts";
import { buildFoldedView } from "./fold-view.ts";
import { injectTransientNudge } from "./nudge.ts";
import { injectStaticDoctrine } from "./prompts.ts";
import {
  collectEffectiveFoldBlockIds,
  replayBranchState,
} from "./state.ts";
import { estimateMessagesTokens } from "./tokens.ts";
import { createCompressTool } from "./tools/compress.ts";
import {
  SecureExportManager,
  createDecompressTool,
} from "./tools/decompress.ts";
import { createSearchFoldedTool } from "./tools/search.ts";
import { createMoltStatusTool } from "./tools/status.ts";
import type {
  AgentMessage,
  ExtensionAPI,
  ExtensionContext,
  MoltConfig,
} from "./types.ts";

function buildModelKey(ctx: ExtensionContext): string {
  const p = ctx.model?.provider ?? "unknown";
  const id = ctx.model?.id ?? "unknown";
  return `${p}/${id}`;
}

/**
 * molt — Native in-process incremental hierarchical context manager for omp (oh-my-pi v19.4.8+).
 */
export default function moltExtension(pi: ExtensionAPI): void {
  const economics = new EconomicsEngine();
  const cacheLedger = new CacheLedger();
  const emergencyPause = new EmergencyPauseGuard();
  const exportManager = new SecureExportManager();

  let inAutoCompaction = false;
  let shakeWarned = false;
  let lastPairingFallbackSig: string | null = null;

  const getConfig = (ctx: ExtensionContext): MoltConfig => {
    const cwd = ctx.cwd ?? ctx.sessionManager?.getCwd?.() ?? pi.cwd;
    return loadConfig({ cwd, model: ctx.model }).config;
  };

  // ==========================================================================
  // 1. Register 4 Tools (zero-dependency pi.typebox schemas)
  // ==========================================================================
  pi.registerTool(
    createCompressTool({
      pi,
      getConfig,
      economics,
      cacheLedger,
      onStateMutated: (ctx) =>
        refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause),
    })
  );

  pi.registerTool(
    createDecompressTool({
      pi,
      getConfig,
      exportManager,
    })
  );

  pi.registerTool(
    createSearchFoldedTool({
      pi,
      getConfig,
    })
  );

  pi.registerTool(
    createMoltStatusTool({
      pi,
      getConfig,
      economics,
    })
  );

  // ==========================================================================
  // 2. Register /molt Command Suite
  // ==========================================================================
  registerMoltCommand({
    pi,
    getConfig,
    economics,
    cacheLedger,
    emergencyPause,
  });

  // ==========================================================================
  // 3. Static System Prompt Doctrine Injection (v2.1 §1: before <memories>/<project-context>)
  // ==========================================================================
  pi.on("before_agent_start", (event, ctx) => {
    const config = getConfig(ctx);
    const branch = ctx.sessionManager.getBranch();
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const branchState = replayBranchState(postResetBranch, activeNodes, config);

    const sp = event.systemPrompt as string | string[] | undefined;
    if (!branchState.enabled) {
      cacheLedger.setSystemPromptHash(sp);
      return;
    }

    const updated = injectStaticDoctrine(sp);
    if (updated) {
      cacheLedger.setSystemPromptHash(updated);
      return { systemPrompt: updated };
    }
    cacheLedger.setSystemPromptHash(sp);
    return;
  });

  // ==========================================================================
  // 4. Context View Projection: Align -> Fold (ZYt in-place) -> Stamp -> Elide -> Nudge
  // ==========================================================================
  pi.on("context", (event, ctx) => {
    const messages = event.messages as AgentMessage[] | undefined;
    if (!Array.isArray(messages) || messages.length === 0) {
      return;
    }

    const config = getConfig(ctx);
    const branch = ctx.sessionManager.getBranch();
    const alignment = alignMessagesWithBranch(messages, branch);

    // Isolated Live Steering subarray -> passthrough untouched!
    if (alignment.isLiveSteering) {
      return;
    }

    const branchState = replayBranchState(
      alignment.postResetBranch,
      alignment.activeNodes,
      config
    );

    const modelKey = buildModelKey(ctx);

    if (!branchState.enabled) {
      economics.billingBaseline = null;
      economics.lastSentSnapshot = null;
      economics.lastTransientNudgeTokens = 0;
      emergencyPause.reset();
      cacheLedger.recordOutboundContext(messages, modelKey, Date.now(), {
        overheadTokens: cacheLedger.getEstimatedSystemPromptTokens(),
      });
      refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
      return;
    }

    const view = buildFoldedView(messages, alignment, branchState);
    if (
      view.pairingFallbackTriggered &&
      view.foldedBlockIds.length < branchState.activeBlocks.length
    ) {
      const droppedCount =
        branchState.activeBlocks.length - view.foldedBlockIds.length;
      const fallbackSig = `${branchState.activeBlocksSig}:${view.foldedBlockIds.join(",")}`;
      if (lastPairingFallbackSig !== fallbackSig) {
        lastPairingFallbackSig = fallbackSig;
        const msg = `molt warning: tool-pairing guard bypassed ${droppedCount}/${branchState.activeBlocks.length} fold block(s) to preserve valid tool call pairing.`;
        pi.logger?.warn?.(msg);
        try {
          ctx.ui?.notify?.(msg, "warning");
        } catch {
          // ignore UI errors in headless mode
        }
      }
    } else if (!view.pairingFallbackTriggered) {
      lastPairingFallbackSig = null;
    }
    const renderedEstimateBeforeNudge = estimateMessagesTokens(view.messages);
    const stableRenderedEstimate = Math.max(
      0,
      renderedEstimateBeforeNudge - view.retainedTailCarrierTokens
    );

    const decision = economics.evaluateNudge({
      alignment,
      renderedMessages: view.messages,
      retainedCarrierTokens: view.retainedTailCarrierTokens,
      unfoldedPrunedIds: view.unfoldedPrunedEntryIds,
      branchState,
      config,
      model: ctx.model,
      modelKey,
    });

    const contextPause = emergencyPause.evaluateContext({
      messages,
      awaitingPostFoldUsage: economics.awaitingPostFoldUsage,
    });
    if (contextPause.shouldAbort) {
      if (contextPause.notification) {
        try {
          ctx.ui?.notify?.(contextPause.notification, "warning");
        } catch {
          // ignore UI errors in headless mode
        }
      }
      refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
      try {
        ctx.abort?.();
      } catch {
        // ignore abort errors if host does not support abort
      }
      return { messages: view.messages };
    }

    const outMessages = [...view.messages];
    let hadTransientNudge = false;
    let transientNudgeTokens = 0;

    if (decision.shouldNudge) {
      const injected = injectTransientNudge({
        messages: outMessages,
        decision,
        config,
        api: ctx.model?.api,
      });
      transientNudgeTokens = injected.transientNudgeTokens;
      economics.commitNudge(decision, config, transientNudgeTokens);
      hadTransientNudge = true;
    }

    const nowMs = Date.now();
    const overheadTokens =
      economics.billingBaseline?.modelKey === modelKey
        ? economics.billingBaseline.overhead
        : cacheLedger.getEstimatedSystemPromptTokens();
    const transientTailTokens =
      transientNudgeTokens + view.retainedTailCarrierTokens;

    const { fingerprints, systemPromptHash } = cacheLedger.recordOutboundContext(
      outMessages,
      modelKey,
      nowMs,
      {
        transientTailTokens,
        overheadTokens,
      }
    );

    economics.recordSentContext({
      activeBlocksSig: branchState.activeBlocksSig,
      unfoldedPrunedIds: view.unfoldedPrunedEntryIds,
      renderedEstimate: stableRenderedEstimate,
      hadTransientNudge,
      transientNudgeTokens,
      retainedCarrierTokens: view.retainedTailCarrierTokens,
      modelKey,
      messageFingerprints: fingerprints,
      systemPromptHash,
      sentAtMs: nowMs,
    });

    refreshStatusBar(ctx, config, cacheLedger, emergencyPause);

    // L2: explicitly return `{ messages }` while preserving mutated object references (ZYt)
    return { messages: outMessages };
  });

  // ==========================================================================
  // 5. Provider Error Rollback & Turn-End Reconciliation (C2-bis, V2-C2, M4)
  // ==========================================================================
  pi.on("after_provider_response", (event) => {
    const status = event.status;
    if (typeof status === "number" && status >= 400) {
      economics.onProviderError();
      cacheLedger.clearPendingOutbound();
    }
  });

  pi.on("turn_end", (event, ctx) => {
    const config = getConfig(ctx);
    const branch = ctx.sessionManager.getBranch();
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const branchState = replayBranchState(postResetBranch, activeNodes, config);
    const message = event.message as AgentMessage | undefined;
    const modelKey = buildModelKey(ctx);

    if (branchState.enabled) {
      economics.onTurnEnd({
        message,
        currentBranchState: branchState,
        currentLeafId: ctx.sessionManager.getLeafId(),
        currentModelKey: modelKey,
      });
    } else {
      economics.currentTurnSeq += 1;
      economics.billingBaseline = null;
      economics.lastSentSnapshot = null;
      economics.lastTransientNudgeTokens = 0;
    }

    const stopReason = message?.stopReason;
    if (stopReason !== "error" && stopReason !== "aborted") {
      cacheLedger.recordTurnUsage({
        usage: message?.usage,
        modelKey,
        effectiveFoldIds: branchState.enabled
          ? collectEffectiveFoldBlockIds(branchState)
          : new Set<string>(),
      });
      if (branchState.enabled) {
        const alertNotice = cacheLedger.consumePendingNotification();
        if (alertNotice) {
          try {
            ctx.ui?.notify?.(alertNotice, "warning");
          } catch {
            // ignore UI errors in headless mode
          }
        }
      }
    } else {
      cacheLedger.clearPendingOutbound();
    }

    if (branchState.enabled) {
      const promptTokens = extractPromptTokensFromUsage(message?.usage);
      const { contextWindow } = computeEffectiveThresholds(
        config,
        ctx.model?.contextWindow
      );
      const turnPause = emergencyPause.evaluateTurnEnd({
        message,
        promptTokens,
        contextWindow,
        thresholdPct: config.emergencyThresholdPct,
        awaitingPostFoldUsage: economics.awaitingPostFoldUsage,
        turnSeq: economics.currentTurnSeq,
      });
      if (turnPause.notification) {
        try {
          ctx.ui?.notify?.(turnPause.notification, "warning");
        } catch {
          // ignore UI errors in headless mode
        }
      }
      if (turnPause.shouldAbort) {
        refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
        try {
          ctx.abort?.();
        } catch {
          // ignore abort errors if host does not support abort
        }
        return;
      }
    } else {
      emergencyPause.reset();
    }

    refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
  });

  // ==========================================================================
  // 6. omp Built-in Auto-Compaction Interception (C1: NEVER call ctx.abort()!)
  // ==========================================================================
  pi.on("auto_compaction_start", (event, ctx) => {
    inAutoCompaction = true;
    if (event.action === "shake" && !shakeWarned) {
      shakeWarned = true;
      try {
        ctx.ui?.notify?.(
          'molt notice: omp "shake" compaction was triggered by custom methodOrder. To preserve lossless decompress, set compaction.enabled: false or move "shake" behind "handoff".',
          "warning"
        );
      } catch {
        // ignore UI errors in headless mode
      }
    }
  });

  pi.on("auto_compaction_end", () => {
    inAutoCompaction = false;
  });

  pi.on("session_before_compact", (_event, ctx) => {
    if (!inAutoCompaction) {
      // Allow manual /compact initiated by the user!
      return;
    }
    const config = getConfig(ctx);
    const branch = ctx.sessionManager.getBranch();
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const branchState = replayBranchState(postResetBranch, activeNodes, config);
    if (branchState.enabled) {
      return { cancel: true };
    }
    return;
  });

  pi.on("session_compact", (_event, ctx) => {
    economics.resetForBranchTransition();
    cacheLedger.onBranchTransition();
    emergencyPause.reset();
    lastPairingFallbackSig = null;
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  // ==========================================================================
  // 7. Full Session Lifecycle Hooks (start, switch, branch, tree, clear, shutdown)
  // ==========================================================================
  pi.on("session_start", (_event, ctx) => {
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  pi.on("session_switch", (_event, ctx) => {
    economics.resetForBranchTransition();
    cacheLedger.reset();
    emergencyPause.reset();
    shakeWarned = false;
    lastPairingFallbackSig = null;
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  pi.on("session_branch", (_event, ctx) => {
    economics.resetForBranchTransition();
    cacheLedger.onBranchTransition();
    emergencyPause.reset();
    lastPairingFallbackSig = null;
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  pi.on("session_tree", (_event, ctx) => {
    economics.resetForBranchTransition();
    cacheLedger.onBranchTransition();
    emergencyPause.reset();
    lastPairingFallbackSig = null;
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  pi.on("session_clear", (_event, ctx) => {
    economics.resetForBranchTransition();
    cacheLedger.reset();
    emergencyPause.reset();
    lastPairingFallbackSig = null;
    refreshStatusBar(ctx, getConfig(ctx), cacheLedger, emergencyPause);
  });

  pi.on("session_shutdown", () => {
    exportManager.cleanup();
  });
}
