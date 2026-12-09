import { extractBranchNodes } from "./branch-align.ts";
import type { CacheLedger } from "./cache-ledger.ts";
import type { EconomicsEngine } from "./economics.ts";
import type { EmergencyPauseGuard } from "./emergency-pause.ts";
import { MOLT_CUSTOM_TYPE, replayBranchState } from "./state.ts";
import { formatTokens } from "./tokens.ts";
import { formatMoltStatusReport } from "./tools/status.ts";
import type {
  ExtensionAPI,
  ExtensionContext,
  MoltConfig,
  MoltEntryData,
  ReplayedBranchState,
} from "./types.ts";

export function formatStatusBarText(
  branchState: ReplayedBranchState,
  ctx: ExtensionContext,
  cacheLedger?: CacheLedger,
  emergencyPause?: EmergencyPauseGuard
): string {
  const base = !branchState.enabled
    ? "molt: off"
    : branchState.activeBlocks.length === 0
      ? "molt: ready"
      : (() => {
          let t1 = 0;
          let t2 = 0;
          let t3 = 0;
          let saved = 0;
          for (const b of branchState.activeBlocks) {
            if (b.tier === 1) t1 += 1;
            else if (b.tier === 2) t2 += 1;
            else t3 += 1;
            saved += Math.max(0, b.compressedTokens - b.summaryTokens);
          }
          const tiers: string[] = [];
          if (t1 > 0) tiers.push(`T1:${t1}`);
          if (t2 > 0) tiers.push(`T2:${t2}`);
          if (t3 > 0) tiers.push(`T3:${t3}`);
          return `molt: ${branchState.activeBlocks.length}b (${tiers.join(" ")}) -${formatTokens(saved)}`;
        })();

  const pauseBadge = branchState.enabled
    ? emergencyPause?.formatStatusBarBadge() ?? null
    : null;
  const cacheAlertBadge = branchState.enabled
    ? cacheLedger?.formatHealthAlertBadge() ?? null
    : null;
  const alertBadge =
    pauseBadge && cacheAlertBadge
      ? `${pauseBadge} | ${cacheAlertBadge.replace(/^⚠\s*/, "")}`
      : pauseBadge ?? cacheAlertBadge;
  const raw = alertBadge ? `${base} ${alertBadge}` : base;

  try {
    const fg = ctx.ui?.theme?.fg;
    if (typeof fg === "function") {
      if (alertBadge) {
        return fg("warning", raw);
      }
      return fg(branchState.enabled ? "muted" : "dim", raw);
    }
  } catch {
    // noop fallback when theme is unavailable
  }
  return raw;
}

export function refreshStatusBar(
  ctx: ExtensionContext,
  config: MoltConfig,
  cacheLedger?: CacheLedger,
  emergencyPause?: EmergencyPauseGuard
): void {
  try {
    const branch = ctx.sessionManager.getBranch();
    const { postResetBranch, activeNodes } = extractBranchNodes(branch);
    const branchState = replayBranchState(postResetBranch, activeNodes, config);
    ctx.ui?.setStatus?.(
      "molt",
      formatStatusBarText(branchState, ctx, cacheLedger, emergencyPause)
    );
  } catch {
    // status bar update is best-effort
  }
}

function emitCommandOutput(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  text: string,
  level: "info" | "warning" | "error" = "info"
): void {
  if (typeof pi.sendMessage === "function") {
    try {
      pi.sendMessage({
        customType: "molt-notice",
        content: text,
        display: true,
        excludeFromContext: true,
      });
      return;
    } catch {
      // fall back to ctx.ui.notify if sendMessage throws
    }
  }
  try {
    ctx.ui?.notify?.(text, level);
  } catch {
    // ignore in headless mode
  }
}

export interface CommandDeps {
  pi: ExtensionAPI;
  getConfig: (ctx: ExtensionContext) => MoltConfig;
  economics: EconomicsEngine;
  cacheLedger: CacheLedger;
  emergencyPause?: EmergencyPauseGuard;
}

export function registerMoltCommand(deps: CommandDeps): void {
  const { pi, getConfig, economics, cacheLedger, emergencyPause } = deps;

  pi.registerCommand("molt", {
    description:
      "Manage molt context folding: /molt [status|cache [full]|blocks|drop <bN>|undo <bN>|toggle]",
    getArgumentCompletions(prefix) {
      const subs = [
        { value: "status", label: "status — Show context composition and foldable ranges" },
        { value: "cache", label: "cache [full] — Show 4-section prompt cache ledger" },
        { value: "blocks", label: "blocks — List active folded blocks" },
        { value: "drop ", label: "drop <bN> — Unfold an active block" },
        { value: "undo ", label: "undo <bN> — Pop latest rewrite revision of a block" },
        { value: "toggle", label: "toggle — Enable/disable molt on this branch" },
      ];
      const p = prefix.trim().toLowerCase();
      return subs.filter((s) => s.value.startsWith(p));
    },
    handler(args: string, ctx: ExtensionContext): void {
      const tokens = args.trim().split(/\s+/).filter(Boolean);
      const sub = (tokens[0] ?? "status").toLowerCase();
      const config = getConfig(ctx);

      if (sub === "status") {
        const report = formatMoltStatusReport({
          ctx,
          config,
          economics,
          emergencyPause,
          scope: "all",
          includeNudgeGate: true,
        });
        emitCommandOutput(pi, ctx, report, "info");
        return;
      }

      if (sub === "cache") {
        const full = tokens[1]?.toLowerCase() === "full";
        const report = cacheLedger.formatReport(full);
        emitCommandOutput(pi, ctx, report, "info");
        return;
      }

      if (sub === "blocks") {
        const report = formatMoltStatusReport({
          ctx,
          config,
          economics,
          scope: "blocks",
        });
        emitCommandOutput(pi, ctx, report, "info");
        return;
      }

      if (sub === "drop") {
        const target = tokens[1]?.toLowerCase();
        if (!target || !/^b\d+$/.test(target)) {
          emitCommandOutput(
            pi,
            ctx,
            "Usage: /molt drop <bN> (e.g. /molt drop b1)",
            "warning"
          );
          return;
        }
        const branch = ctx.sessionManager.getBranch();
        const { postResetBranch, activeNodes } = extractBranchNodes(branch);
        const branchState = replayBranchState(
          postResetBranch,
          activeNodes,
          config
        );
        const block = branchState.blocks.get(target);
        if (!block || !block.active) {
          emitCommandOutput(
            pi,
            ctx,
            `Block ${target} is not currently active on this branch.`,
            "warning"
          );
          return;
        }
        const entry: MoltEntryData = {
          v: 1,
          op: "retire",
          blockIds: [target],
          reason: "manual",
        };
        pi.appendEntry(MOLT_CUSTOM_TYPE, entry);
        economics.onManualBlockMutation();
        cacheLedger.registerManualMutation({ blockId: target });
        refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
        emitCommandOutput(
          pi,
          ctx,
          `Dropped ${target} (${block.startRef}..${block.endRef}). Original messages restored in context view.`,
          "info"
        );
        return;
      }

      if (sub === "undo") {
        const target = tokens[1]?.toLowerCase();
        if (!target || !/^b\d+$/.test(target)) {
          emitCommandOutput(
            pi,
            ctx,
            "Usage: /molt undo <bN> (e.g. /molt undo b1)",
            "warning"
          );
          return;
        }
        const branch = ctx.sessionManager.getBranch();
        const { postResetBranch, activeNodes } = extractBranchNodes(branch);
        const branchState = replayBranchState(
          postResetBranch,
          activeNodes,
          config
        );
        const block = branchState.blocks.get(target);
        // V2-H2: strictly validate active AND revisions.length > 1 before appending undo entry!
        if (!block || !block.active) {
          emitCommandOutput(
            pi,
            ctx,
            `Cannot undo ${target}: block is not active on this branch.`,
            "warning"
          );
          return;
        }
        if (block.revisions.length <= 1) {
          emitCommandOutput(
            pi,
            ctx,
            `Cannot undo ${target}: block has no prior rewrite revision (at initial v1). Use /molt drop ${target} to unfold it.`,
            "warning"
          );
          return;
        }
        const prevRev = block.revisions[block.revisions.length - 2]!;
        const entry: MoltEntryData = {
          v: 1,
          op: "undo",
          blockId: target,
        };
        pi.appendEntry(MOLT_CUSTOM_TYPE, entry);
        economics.onManualBlockMutation();
        cacheLedger.registerManualMutation({
          blockId: target,
          newSummaryTokens: prevRev.summaryTokens,
        });
        refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
        emitCommandOutput(
          pi,
          ctx,
          `Undid latest rewrite on ${target} (restored rev ${block.revisions.length - 1}, ~${formatTokens(prevRev.summaryTokens)} tok).`,
          "info"
        );
        return;
      }

      if (sub === "toggle") {
        const branch = ctx.sessionManager.getBranch();
        const { postResetBranch, activeNodes } = extractBranchNodes(branch);
        const branchState = replayBranchState(
          postResetBranch,
          activeNodes,
          config
        );
        const nextEnabled = !branchState.enabled;
        const entry: MoltEntryData = {
          v: 1,
          op: "config",
          enabled: nextEnabled,
        };
        pi.appendEntry(MOLT_CUSTOM_TYPE, entry);
        economics.onManualBlockMutation();
        emergencyPause?.reset();
        if (branchState.activeBlocks.length === 0) {
          cacheLedger.registerManualMutation({ blockId: "__toggle__" });
        } else {
          for (const activeBlk of branchState.activeBlocks) {
            cacheLedger.registerManualMutation({
              blockId: activeBlk.blockId,
              ...(nextEnabled ? { newSummaryTokens: activeBlk.summaryTokens } : {}),
            });
          }
        }
        refreshStatusBar(ctx, config, cacheLedger, emergencyPause);
        emitCommandOutput(
          pi,
          ctx,
          `molt ${nextEnabled ? "enabled" : "disabled"} on current branch.`,
          "info"
        );
        return;
      }

      emitCommandOutput(
        pi,
        ctx,
        `Unknown /molt subcommand "${sub}". Supported: status, cache [full], blocks, drop <bN>, undo <bN>, toggle.`,
        "warning"
      );
    },
  });
}
