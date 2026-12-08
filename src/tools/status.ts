import { extractBranchNodes } from "../branch-align.ts";
import { computeEffectiveThresholds } from "../config.ts";
import type { EconomicsEngine } from "../economics.ts";
import {
  buildToolTurnGroups,
  computeProtectionZone,
  computeT1CandidateRanges,
  getElidedCarrierNodeIndices,
  replayBranchState,
} from "../state.ts";
import {
  buildContentBreakdown,
  formatOccurredRange,
  formatTokens,
} from "../tokens.ts";
import type {
  ExtensionAPI,
  ExtensionContext,
  MoltConfig,
  ToolDefinition,
  ToolExecuteResult,
} from "../types.ts";

export function formatMoltStatusReport(params: {
  ctx: ExtensionContext;
  config: MoltConfig;
  economics: EconomicsEngine;
  scope: "all" | "uncompressed" | "blocks";
}): string {
  const { ctx, config, economics, scope } = params;
  const branch = ctx.sessionManager.getBranch();
  const { postResetBranch, activeNodes } = extractBranchNodes(branch);
  const branchState = replayBranchState(postResetBranch, activeNodes, config);
  const thresholds = computeEffectiveThresholds(config, ctx.model?.contextWindow);
  const protection = computeProtectionZone(
    activeNodes,
    branchState,
    config,
    thresholds.effectivePreserveRecentTokens
  );
  const t1Candidates = computeT1CandidateRanges(
    activeNodes,
    branchState,
    protection.protectedEntryIds
  );

  // Build effective breakdown (folded summary tokens + unfolded raw messages)
  const foldedEntrySet = new Set<string>();
  let totalSavedTokens = 0;
  let totalBlockSummaryTokens = 0;
  for (const b of branchState.activeBlocks) {
    totalSavedTokens += Math.max(0, b.compressedTokens - b.summaryTokens);
    totalBlockSummaryTokens += b.summaryTokens;
    for (const eid of b.effectiveEntryIds) {
      foldedEntrySet.add(eid);
    }
  }
  const { resultByCallId } = buildToolTurnGroups(activeNodes);
  const elidedIndices = getElidedCarrierNodeIndices(
    activeNodes,
    branchState.consumedCompressCallIds,
    resultByCallId
  );
  const unfoldedMsgs = activeNodes
    .filter((n, idx) => !foldedEntrySet.has(n.entryId) && !elidedIndices.has(idx))
    .map((n) => n.message);
  const unfoldedBreakdown = buildContentBreakdown(unfoldedMsgs);
  const totalSummaryTokens =
    unfoldedBreakdown.summaryTokens + totalBlockSummaryTokens;

  const lines: string[] = [];
  lines.push(
    `molt status: ${branchState.enabled ? "ENABLED" : "DISABLED"} | activeBlocks=${branchState.activeBlocks.length} | saved~${formatTokens(totalSavedTokens)} tok | activeNodes=${activeNodes.length}`
  );
  lines.push(
    `Composition: ${formatTokens(unfoldedBreakdown.toolTokens)} tool | ${formatTokens(unfoldedBreakdown.codeTokens)} code | ${formatTokens(totalSummaryTokens)} summaries | ${formatTokens(unfoldedBreakdown.textTokens)} text`
  );
  if (economics.lastKnownPromptTokens > 0) {
    lines.push(
      `Watermark: ~${formatTokens(economics.lastKnownPromptTokens)} tok (window ${formatTokens(thresholds.contextWindow)}, growth ref ${formatTokens(economics.lastNudgeRefTokens)})`
    );
  }

  if (scope === "all" || scope === "blocks") {
    lines.push("");
    lines.push(`=== ACTIVE FOLD BLOCKS (${branchState.activeBlocks.length}) ===`);
    if (branchState.activeBlocks.length === 0) {
      lines.push("(None)");
    } else {
      for (const b of branchState.activeBlocks) {
        const childrenInfo =
          b.directBlockIds.length > 0
            ? ` <- [${b.directBlockIds.join("+")}]`
            : "";
        const revInfo =
          b.revisions.length > 1 ? ` rev=${b.revisions.length}` : "";
        const topicInfo = b.topic ? ` "${b.topic}"` : "";
        lines.push(
          `- ${b.blockId} [T${b.tier} | ${b.age}, survived=${b.survivedTurns}${revInfo}] ${b.startRef}..${b.endRef}${childrenInfo}${topicInfo} | ${formatTokens(b.compressedTokens)} -> ${formatTokens(b.summaryTokens)} tok`
        );
      }
    }
  }

  if (scope === "all" || scope === "uncompressed") {
    lines.push("");
    const totalFoldable = t1Candidates.reduce((acc, c) => acc + c.tokens, 0);
    lines.push(
      `=== FOLDABLE UNCOMPRESSED RANGES (${t1Candidates.length}, ~${formatTokens(totalFoldable)} tok total) ===`
    );
    if (t1Candidates.length === 0) {
      lines.push("(No unprotected foldable ranges currently available.)");
    } else {
      for (const c of t1Candidates) {
        const timePart =
          c.occurredStart > 0
            ? ` [${formatOccurredRange(c.occurredStart, c.occurredEnd)}]`
            : "";
        lines.push(
          `- ${c.startRef}..${c.endRef} (~${formatTokens(c.tokens)} tok, ${c.messageCount} msgs: ${c.breakdown.toolPct}% tool, ${c.breakdown.codePct}% code, ${c.breakdown.textPct}% text)${timePart}`
        );
      }
    }

    const protectedRefs = activeNodes
      .filter((n) => protection.protectedEntryIds.has(n.entryId))
      .map((n) => n.ref);
    lines.push(
      `Protected refs (${protectedRefs.length}): ${
        protectedRefs.length <= 16
          ? protectedRefs.join(", ")
          : `${protectedRefs.slice(0, 8).join(", ")} ... ${protectedRefs.slice(-8).join(", ")}`
      }`
    );
  }

  return lines.join("\n");
}

export interface StatusToolDeps {
  pi: ExtensionAPI;
  getConfig: (ctx: ExtensionContext) => MoltConfig;
  economics: EconomicsEngine;
}

export function createMoltStatusTool(deps: StatusToolDeps): ToolDefinition {
  const { Type } = deps.pi.typebox;

  return {
    name: "molt_status",
    label: "Molt Context Status",
    description:
      'Read-only inspection of context composition, active folded block hierarchy (T1/T2/T3 and aging state), and exact foldable uncompressed ranges with token counts and protection boundaries.',
    parameters: Type.Object({
      scope: Type.Optional(
        Type.String({
          description:
            'Optional view scope: "all" (default), "uncompressed", or "blocks".',
        })
      ),
    }),
    execute(_toolCallId, params, _signal, _onUpdate, ctx): ToolExecuteResult {
      const rawScope =
        typeof params.scope === "string" ? params.scope.trim().toLowerCase() : "all";
      const scope: "all" | "uncompressed" | "blocks" =
        rawScope === "uncompressed" || rawScope === "blocks" ? rawScope : "all";
      const config = deps.getConfig(ctx);

      const report = formatMoltStatusReport({
        ctx,
        config,
        economics: deps.economics,
        scope,
      });

      return {
        content: [{ type: "text", text: report }],
        details: { scope },
      };
    },
  };
}
