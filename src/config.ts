import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DEFAULT_PROMPTS, resolvePrompts } from "./prompts.ts";
import type {
  ModelInfo,
  MoltConfig,
  MoltPartialConfig,
  MoltPromptsConfig,
  MoltRawConfigFile,
} from "./types.ts";

export const DEFAULT_CONFIG: MoltConfig = {
  enabled: true,
  nudgeGrowthTokens: 150_000,
  minPressureBenefitTokens: 100_000,
  maxContextLimitPct: 0.85,
  escalationBandStartPct: 0.8,
  emergencyThresholdPct: 0.95,
  minContextLimitPct: 0.45,
  promotionThreshold: 5,
  tier2TriggerBlocks: 5,
  tier2MinSummaryTokens: 4_000,
  tier2TriggerTokens: 12_000,
  tier3TriggerBlocks: 4,
  tier3MinSummaryTokens: 3_000,
  tier3TriggerTokens: 9_000,
  maxBreakevenTurnsNormal: 8.0,
  maxBreakevenTurnsPressure: 16.0,
  maxBreakevenTurnsHighTier: 25.0,
  breakevenFloorR: 0.08,
  preserveRecentMessages: 4,
  preserveRecentTokens: 12_000,
  preserveRecentTokensPct: 0.15,
  protectedTools: [],
  protectedLatestTools: ["todo_write", "todowrite"],
  protectedUserPatterns: [],
  neverPreserveRecentTools: [
    "read",
    "bash",
    "decompress",
    "search_folded",
    "molt_status",
  ],
  requireNudge: false,
  nudgeCreditWindowTurns: 20,
  requireRecommendation: false,
  requireUsageSampleForPressure: true,
  maxEstimateHoldRounds: 2,
  prompts: { ...DEFAULT_PROMPTS },
};

export interface EffectiveThresholds {
  contextWindow: number;
  effectiveT1Threshold: number;
  growthFloor: number;
  effectiveMinPressureBenefit: number;
  effectivePreserveRecentTokens: number;
  backlogDrainThreshold: number;
  escalationCooldownGrowth: number;
  pressureCooldownGrowth: number;
}

export interface LoadConfigOptions {
  cwd?: string;
  env?: Record<string, string | undefined>;
  model?: ModelInfo;
  rawOverride?: MoltRawConfigFile | null;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function clampNumber(
  value: unknown,
  fallback: number,
  min: number,
  max: number
): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function normalizeStringArray(
  value: unknown,
  fallback: string[]
): string[] {
  if (!Array.isArray(value)) return [...fallback];
  return value.filter((item): item is string => typeof item === "string");
}

function mergePrompts(
  ...layers: Array<MoltPromptsConfig | undefined>
): MoltPromptsConfig {
  const merged: MoltPromptsConfig = {};
  for (const layer of layers) {
    if (!layer || !isPlainObject(layer)) continue;
    if (typeof layer.compressPhilosophy === "string") {
      merged.compressPhilosophy = layer.compressPhilosophy;
    }
    if (typeof layer.tier1Rules === "string") {
      merged.tier1Rules = layer.tier1Rules;
    }
    if (typeof layer.tier2DistillRules === "string") {
      merged.tier2DistillRules = layer.tier2DistillRules;
    }
    if (typeof layer.tier3CondenseRules === "string") {
      merged.tier3CondenseRules = layer.tier3CondenseRules;
    }
  }
  return merged;
}

function pickPartial(obj: unknown): MoltPartialConfig {
  if (!isPlainObject(obj)) return {};
  const out: MoltPartialConfig = {};
  if (typeof obj.enabled === "boolean") out.enabled = obj.enabled;
  if (
    obj.nudgeGrowthTokens === "auto" ||
    (typeof obj.nudgeGrowthTokens === "number" &&
      Number.isFinite(obj.nudgeGrowthTokens))
  ) {
    out.nudgeGrowthTokens = obj.nudgeGrowthTokens;
  }
  if (
    typeof obj.growthFloorTokens === "number" &&
    Number.isFinite(obj.growthFloorTokens)
  ) {
    out.growthFloorTokens = obj.growthFloorTokens;
  }
  if (typeof obj.minPressureBenefitTokens === "number") {
    out.minPressureBenefitTokens = obj.minPressureBenefitTokens;
  }
  if (typeof obj.maxContextLimitPct === "number") {
    out.maxContextLimitPct = obj.maxContextLimitPct;
  }
  if (typeof obj.escalationBandStartPct === "number") {
    out.escalationBandStartPct = obj.escalationBandStartPct;
  }
  if (typeof obj.emergencyThresholdPct === "number") {
    out.emergencyThresholdPct = obj.emergencyThresholdPct;
  }
  if (typeof obj.minContextLimitPct === "number") {
    out.minContextLimitPct = obj.minContextLimitPct;
  }
  if (typeof obj.promotionThreshold === "number") {
    out.promotionThreshold = obj.promotionThreshold;
  }
  if (typeof obj.tier2TriggerBlocks === "number") {
    out.tier2TriggerBlocks = obj.tier2TriggerBlocks;
  }
  if (typeof obj.tier2MinSummaryTokens === "number") {
    out.tier2MinSummaryTokens = obj.tier2MinSummaryTokens;
  }
  if (typeof obj.tier2TriggerTokens === "number") {
    out.tier2TriggerTokens = obj.tier2TriggerTokens;
  }
  if (typeof obj.tier3TriggerBlocks === "number") {
    out.tier3TriggerBlocks = obj.tier3TriggerBlocks;
  }
  if (typeof obj.tier3MinSummaryTokens === "number") {
    out.tier3MinSummaryTokens = obj.tier3MinSummaryTokens;
  }
  if (typeof obj.tier3TriggerTokens === "number") {
    out.tier3TriggerTokens = obj.tier3TriggerTokens;
  }
  if (typeof obj.maxBreakevenTurnsNormal === "number") {
    out.maxBreakevenTurnsNormal = obj.maxBreakevenTurnsNormal;
  }
  if (typeof obj.maxBreakevenTurnsPressure === "number") {
    out.maxBreakevenTurnsPressure = obj.maxBreakevenTurnsPressure;
  }
  if (typeof obj.maxBreakevenTurnsHighTier === "number") {
    out.maxBreakevenTurnsHighTier = obj.maxBreakevenTurnsHighTier;
  }
  if (typeof obj.breakevenFloorR === "number") {
    out.breakevenFloorR = obj.breakevenFloorR;
  }
  if (typeof obj.preserveRecentMessages === "number") {
    out.preserveRecentMessages = obj.preserveRecentMessages;
  }
  if (typeof obj.preserveRecentTokens === "number") {
    out.preserveRecentTokens = obj.preserveRecentTokens;
  }
  if (typeof obj.preserveRecentTokensPct === "number") {
    out.preserveRecentTokensPct = obj.preserveRecentTokensPct;
  }
  if (Array.isArray(obj.protectedTools)) {
    out.protectedTools = normalizeStringArray(obj.protectedTools, []);
  }
  if (Array.isArray(obj.protectedLatestTools)) {
    out.protectedLatestTools = normalizeStringArray(
      obj.protectedLatestTools,
      []
    );
  }
  if (Array.isArray(obj.protectedUserPatterns)) {
    out.protectedUserPatterns = normalizeStringArray(
      obj.protectedUserPatterns,
      []
    );
  }
  if (Array.isArray(obj.neverPreserveRecentTools)) {
    out.neverPreserveRecentTools = normalizeStringArray(
      obj.neverPreserveRecentTools,
      []
    );
  }
  if (typeof obj.requireNudge === "boolean") {
    out.requireNudge = obj.requireNudge;
  }
  if (typeof obj.nudgeCreditWindowTurns === "number") {
    out.nudgeCreditWindowTurns = obj.nudgeCreditWindowTurns;
  }
  if (typeof obj.requireRecommendation === "boolean") {
    out.requireRecommendation = obj.requireRecommendation;
  }
  if (typeof obj.requireUsageSampleForPressure === "boolean") {
    out.requireUsageSampleForPressure = obj.requireUsageSampleForPressure;
  }
  if (typeof obj.maxEstimateHoldRounds === "number") {
    out.maxEstimateHoldRounds = obj.maxEstimateHoldRounds;
  }
  if (
    typeof obj.contextWindowOverride === "number" &&
    Number.isFinite(obj.contextWindowOverride) &&
    obj.contextWindowOverride > 0
  ) {
    out.contextWindowOverride = obj.contextWindowOverride;
  }
  if (isPlainObject(obj.prompts)) {
    out.prompts = mergePrompts(obj.prompts as MoltPromptsConfig);
  }
  return out;
}

function lookupTierSection(
  record: Record<string, MoltPartialConfig> | undefined,
  keys: Array<string | undefined>
): MoltPartialConfig | undefined {
  if (!record || !isPlainObject(record)) return undefined;
  for (const key of keys) {
    if (!key) continue;
    if (key in record && isPlainObject(record[key])) {
      return pickPartial(record[key]);
    }
    const lower = key.toLowerCase();
    for (const [k, v] of Object.entries(record)) {
      if (k.toLowerCase() === lower && isPlainObject(v)) {
        return pickPartial(v);
      }
    }
  }
  return undefined;
}

/**
 * Find the highest-priority existing config file:
 * 1. `MOLT_CONFIG` env var
 * 2. `<cwd>/.molt.json`
 * 3. `$XDG_CONFIG_HOME/molt/config.json` (fallback `~/.config/molt/config.json`)
 */
export function findConfigPath(
  cwd?: string,
  env: Record<string, string | undefined> = process.env
): string | null {
  const candidates: string[] = [];
  const envPath = env.MOLT_CONFIG?.trim();
  if (envPath) {
    candidates.push(path.resolve(envPath));
  }
  if (cwd) {
    candidates.push(path.join(cwd, ".molt.json"));
  }
  const xdgConfig =
    env.XDG_CONFIG_HOME?.trim() ||
    path.join(env.HOME?.trim() || os.homedir(), ".config");
  candidates.push(path.join(xdgConfig, "molt", "config.json"));

  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        return candidate;
      }
    } catch {
      // ignore inaccessible candidate
    }
  }
  return null;
}

export function readRawConfigFile(filePath: string): MoltRawConfigFile | null {
  try {
    const raw = fs.readFileSync(filePath, "utf8");
    const parsed: unknown = JSON.parse(raw);
    if (!isPlainObject(parsed)) return null;
    return parsed as MoltRawConfigFile;
  } catch {
    return null;
  }
}

/**
 * Merge config across 3 cascading tiers:
 *   DEFAULTS -> global -> providers.<provider> -> models.<modelId>
 */
export function mergeConfigForModel(
  raw: MoltRawConfigFile | null | undefined,
  model?: ModelInfo
): MoltConfig {
  const globalLayer = raw ? pickPartial(raw) : {};
  const providerLayer = lookupTierSection(raw?.providers, [model?.provider]);
  const fullModelKey =
    model?.provider && model?.id ? `${model.provider}/${model.id}` : undefined;
  const modelLayer = lookupTierSection(raw?.models, [fullModelKey, model?.id]);

  const combined: MoltPartialConfig = {
    ...globalLayer,
    ...providerLayer,
    ...modelLayer,
  };

  const mergedPrompts = resolvePrompts(
    mergePrompts(globalLayer.prompts, providerLayer?.prompts, modelLayer?.prompts)
  );

  const nudgeGrowthTokens: number | "auto" =
    combined.nudgeGrowthTokens === "auto"
      ? "auto"
      : clampNumber(
          combined.nudgeGrowthTokens,
          DEFAULT_CONFIG.nudgeGrowthTokens as number,
          100,
          10_000_000
        );

  const maxContextLimitPct = clampNumber(
    combined.maxContextLimitPct,
    DEFAULT_CONFIG.maxContextLimitPct,
    0.1,
    0.99
  );
  const emergencyThresholdPct = clampNumber(
    combined.emergencyThresholdPct,
    DEFAULT_CONFIG.emergencyThresholdPct,
    Math.max(maxContextLimitPct, 0.5),
    0.995
  );
  const escalationBandStartPct = clampNumber(
    combined.escalationBandStartPct,
    Math.min(DEFAULT_CONFIG.escalationBandStartPct, maxContextLimitPct),
    0.05,
    maxContextLimitPct
  );
  const minContextLimitPct = clampNumber(
    combined.minContextLimitPct,
    DEFAULT_CONFIG.minContextLimitPct,
    0.05,
    maxContextLimitPct
  );

  return {
    enabled: combined.enabled ?? DEFAULT_CONFIG.enabled,
    nudgeGrowthTokens,
    growthFloorTokens:
      combined.growthFloorTokens !== undefined
        ? Math.max(1, Math.round(combined.growthFloorTokens))
        : undefined,
    minPressureBenefitTokens: Math.round(
      clampNumber(
        combined.minPressureBenefitTokens,
        DEFAULT_CONFIG.minPressureBenefitTokens,
        100,
        10_000_000
      )
    ),
    maxContextLimitPct,
    escalationBandStartPct,
    emergencyThresholdPct,
    minContextLimitPct,
    promotionThreshold: Math.round(
      clampNumber(
        combined.promotionThreshold,
        DEFAULT_CONFIG.promotionThreshold,
        1,
        1000
      )
    ),
    tier2TriggerBlocks: Math.round(
      clampNumber(
        combined.tier2TriggerBlocks,
        DEFAULT_CONFIG.tier2TriggerBlocks,
        2,
        100
      )
    ),
    tier2MinSummaryTokens: Math.round(
      clampNumber(
        combined.tier2MinSummaryTokens,
        DEFAULT_CONFIG.tier2MinSummaryTokens,
        100,
        1_000_000
      )
    ),
    tier2TriggerTokens: Math.round(
      clampNumber(
        combined.tier2TriggerTokens,
        DEFAULT_CONFIG.tier2TriggerTokens,
        100,
        1_000_000
      )
    ),
    tier3TriggerBlocks: Math.round(
      clampNumber(
        combined.tier3TriggerBlocks,
        DEFAULT_CONFIG.tier3TriggerBlocks,
        2,
        100
      )
    ),
    tier3MinSummaryTokens: Math.round(
      clampNumber(
        combined.tier3MinSummaryTokens,
        DEFAULT_CONFIG.tier3MinSummaryTokens,
        100,
        1_000_000
      )
    ),
    tier3TriggerTokens: Math.round(
      clampNumber(
        combined.tier3TriggerTokens,
        DEFAULT_CONFIG.tier3TriggerTokens,
        100,
        1_000_000
      )
    ),
    maxBreakevenTurnsNormal: clampNumber(
      combined.maxBreakevenTurnsNormal,
      DEFAULT_CONFIG.maxBreakevenTurnsNormal,
      0.5,
      1000
    ),
    maxBreakevenTurnsPressure: clampNumber(
      combined.maxBreakevenTurnsPressure,
      DEFAULT_CONFIG.maxBreakevenTurnsPressure,
      0.5,
      1000
    ),
    maxBreakevenTurnsHighTier: clampNumber(
      combined.maxBreakevenTurnsHighTier,
      DEFAULT_CONFIG.maxBreakevenTurnsHighTier,
      0.5,
      1000
    ),
    breakevenFloorR: clampNumber(
      combined.breakevenFloorR,
      DEFAULT_CONFIG.breakevenFloorR,
      0.01,
      1.0
    ),
    preserveRecentMessages: Math.round(
      clampNumber(
        combined.preserveRecentMessages,
        DEFAULT_CONFIG.preserveRecentMessages,
        0,
        100
      )
    ),
    preserveRecentTokens: Math.round(
      clampNumber(
        combined.preserveRecentTokens,
        DEFAULT_CONFIG.preserveRecentTokens,
        0,
        1_000_000
      )
    ),
    preserveRecentTokensPct: clampNumber(
      combined.preserveRecentTokensPct,
      DEFAULT_CONFIG.preserveRecentTokensPct,
      0,
      0.5
    ),
    protectedTools: normalizeStringArray(
      combined.protectedTools,
      DEFAULT_CONFIG.protectedTools
    ),
    protectedLatestTools: normalizeStringArray(
      combined.protectedLatestTools,
      DEFAULT_CONFIG.protectedLatestTools
    ),
    protectedUserPatterns: normalizeStringArray(
      combined.protectedUserPatterns,
      DEFAULT_CONFIG.protectedUserPatterns
    ),
    neverPreserveRecentTools: normalizeStringArray(
      combined.neverPreserveRecentTools,
      DEFAULT_CONFIG.neverPreserveRecentTools
    ),
    requireNudge: combined.requireNudge ?? DEFAULT_CONFIG.requireNudge,
    nudgeCreditWindowTurns: Math.round(
      clampNumber(
        combined.nudgeCreditWindowTurns,
        DEFAULT_CONFIG.nudgeCreditWindowTurns,
        1,
        1000
      )
    ),
    requireRecommendation:
      combined.requireRecommendation ?? DEFAULT_CONFIG.requireRecommendation,
    requireUsageSampleForPressure:
      combined.requireUsageSampleForPressure ??
      DEFAULT_CONFIG.requireUsageSampleForPressure,
    maxEstimateHoldRounds: Math.round(
      clampNumber(
        combined.maxEstimateHoldRounds,
        DEFAULT_CONFIG.maxEstimateHoldRounds,
        0,
        50
      )
    ),
    contextWindowOverride: combined.contextWindowOverride,
    prompts: mergedPrompts,
  };
}

export function loadConfig(options: LoadConfigOptions = {}): {
  config: MoltConfig;
  configPath: string | null;
} {
  if (options.rawOverride !== undefined) {
    return {
      config: mergeConfigForModel(options.rawOverride, options.model),
      configPath: null,
    };
  }
  const configPath = findConfigPath(options.cwd, options.env);
  const raw = configPath ? readRawConfigFile(configPath) : null;
  return {
    config: mergeConfigForModel(raw, options.model),
    configPath,
  };
}

/**
 * Compute window-clamped effective thresholds.
 * Guarantees small context windows safely clamp 150k -> 0.65*W and 100k -> 0.40*W,
 * and clamps `backlogDrainThreshold` to min(2*T1, 0.70*W).
 */
export function computeEffectiveThresholds(
  config: MoltConfig,
  modelContextWindow?: number
): EffectiveThresholds {
  const rawW =
    config.contextWindowOverride ??
    (typeof modelContextWindow === "number" && modelContextWindow > 0
      ? modelContextWindow
      : 200_000);
  const contextWindow = Math.max(4_096, Math.round(rawW));

  const maxT1ForWindow = Math.max(100, Math.round(0.65 * contextWindow));
  const rawT1 =
    config.nudgeGrowthTokens === "auto"
      ? Math.max(
          Math.min(16_000, maxT1ForWindow),
          Math.min(150_000, Math.round(0.45 * contextWindow))
        )
      : config.nudgeGrowthTokens;
  const effectiveT1Threshold = Math.max(100, Math.min(rawT1, maxT1ForWindow));

  const growthFloor =
    config.growthFloorTokens !== undefined
      ? Math.min(effectiveT1Threshold, config.growthFloorTokens)
      : effectiveT1Threshold >= 20_000
        ? Math.max(20_000, Math.round(0.45 * effectiveT1Threshold))
        : Math.max(1, Math.round(0.45 * effectiveT1Threshold));

  const effectiveMinPressureBenefit = Math.max(
    100,
    Math.min(config.minPressureBenefitTokens, Math.round(0.4 * contextWindow))
  );

  const effectivePreserveRecentTokens = Math.min(
    config.preserveRecentTokens,
    Math.round(config.preserveRecentTokensPct * contextWindow)
  );

  const backlogDrainThreshold = Math.min(
    2 * effectiveT1Threshold,
    Math.round(0.7 * contextWindow)
  );

  const escalationCooldownGrowth = Math.max(
    1,
    Math.min(growthFloor, Math.round(0.05 * contextWindow))
  );

  const pressureCooldownGrowth = Math.max(
    1,
    Math.min(
      Math.round(0.1 * contextWindow),
      Math.max(10_000, Math.round(0.03 * contextWindow))
    )
  );

  return {
    contextWindow,
    effectiveT1Threshold,
    growthFloor,
    effectiveMinPressureBenefit,
    effectivePreserveRecentTokens,
    backlogDrainThreshold,
    escalationCooldownGrowth,
    pressureCooldownGrowth,
  };
}
