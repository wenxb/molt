// ============================================================================
// Host (omp / oh-my-pi v19.4.8+) Structural Types — Zero Runtime Dependencies
// ============================================================================

export interface TextContentBlock {
  type: "text";
  text: string;
  [key: string]: unknown;
}

export interface ImageContentBlock {
  type: "image";
  data?: string;
  source?: {
    type?: string;
    media_type?: string;
    data?: string;
    url?: string;
  };
  mimeType?: string;
  mediaType?: string;
  url?: string;
  [key: string]: unknown;
}

export interface ThinkingContentBlock {
  type: "thinking";
  thinking?: string;
  text?: string;
  [key: string]: unknown;
}

export interface RedactedThinkingContentBlock {
  type: "redactedThinking" | "redacted_thinking";
  data?: string;
  [key: string]: unknown;
}

export interface ToolCallContentBlock {
  type: "toolCall";
  id: string;
  name: string;
  arguments?: Record<string, unknown> | string;
  [key: string]: unknown;
}

export interface GenericContentBlock {
  type: string;
  [key: string]: unknown;
}

export type ContentBlock =
  | TextContentBlock
  | ImageContentBlock
  | ThinkingContentBlock
  | RedactedThinkingContentBlock
  | ToolCallContentBlock
  | GenericContentBlock;

export interface MessageUsageCost {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  total: number;
}

export interface MessageUsage {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  totalTokens: number;
  cost?: Partial<MessageUsageCost>;
  contextTokens?: number;
}

export interface AgentMessage {
  role: string;
  content?: string | ContentBlock[];
  timestamp?: number;
  attribution?: string;
  synthetic?: boolean;
  excludeFromContext?: boolean;
  customType?: string;
  details?: Record<string, unknown>;
  richText?: unknown[];
  toolCallId?: string;
  toolName?: string;
  isError?: boolean;
  prunedAt?: number;
  useless?: boolean;
  provider?: string;
  model?: string;
  stopReason?: string;
  usage?: MessageUsage;
  retryRecovery?: boolean;
  command?: string;
  output?: string;
  files?: unknown[];
  summary?: string;
  display?: boolean;
  [key: string]: unknown;
}

export interface SessionEntry {
  id: string;
  parentId: string | null;
  timestamp?: string | number;
  type: string;
  message?: AgentMessage;
  customType?: string;
  data?: unknown;
  content?: string | ContentBlock[];
  display?: boolean;
  details?: Record<string, unknown>;
  attribution?: string;
  excludeFromContext?: boolean;
  summary?: string;
  firstKeptEntryId?: string;
  tokensBefore?: number;
  provider?: string;
  modelId?: string;
  [key: string]: unknown;
}

export interface ModelCostConfig {
  input?: number;
  output?: number;
  cacheRead?: number;
  cacheWrite?: number;
}

export interface ModelInfo {
  provider?: string;
  id?: string;
  api?: string;
  contextWindow?: number;
  maxTokens?: number;
  input?: string[];
  cost?: ModelCostConfig;
  [key: string]: unknown;
}

export interface SessionManagerLike {
  getBranch(leafId?: string): SessionEntry[];
  getEntries?(): SessionEntry[];
  getEntry?(id: string): SessionEntry | undefined;
  getLeafId(): string | null;
  getSessionId?(): string;
  getSessionFile?(): string;
  getCwd?(): string;
}

export interface UIThemeLike {
  fg?(color: string, text: string): string;
}

export interface UIContextLike {
  setStatus?(key: string, text: string | undefined): void;
  notify?(message: string, type?: "info" | "warning" | "error"): void;
  setWidget?(
    key: string,
    lines: string[] | undefined,
    opts?: { placement?: string }
  ): void;
  theme?: UIThemeLike;
}

export interface ExtensionContext {
  sessionManager: SessionManagerLike;
  model?: ModelInfo;
  ui?: UIContextLike;
  hasUI?: boolean;
  mode?: string;
  isIdle?(): boolean;
  hasPendingMessages?(): boolean;
  abort?(): void;
  cwd?: string;
}

export interface ToolExecuteResult {
  content: ContentBlock[];
  details?: Record<string, unknown>;
  isError?: boolean;
}

export interface ToolDefinition {
  name: string;
  label: string;
  description: string;
  parameters: unknown;
  execute(
    toolCallId: string,
    params: Record<string, unknown>,
    signal: AbortSignal | undefined,
    onUpdate: ((partial: ToolExecuteResult) => void) | undefined,
    ctx: ExtensionContext
  ): Promise<ToolExecuteResult> | ToolExecuteResult;
}

export interface CommandDefinition {
  description: string;
  getArgumentCompletions?: (
    prefix: string
  ) => Array<{ value: string; label: string }> | null;
  handler: (args: string, ctx: ExtensionContext) => void | Promise<void>;
}

export interface TypeBoxTypeLike {
  Object(
    properties: Record<string, unknown>,
    options?: Record<string, unknown>
  ): unknown;
  String(options?: Record<string, unknown>): unknown;
  Number(options?: Record<string, unknown>): unknown;
  Integer?(options?: Record<string, unknown>): unknown;
  Boolean(options?: Record<string, unknown>): unknown;
  Optional(schema: unknown): unknown;
  Union?(schemas: unknown[], options?: Record<string, unknown>): unknown;
  Literal?(value: string | number | boolean): unknown;
  Array?(item: unknown, options?: Record<string, unknown>): unknown;
}

export interface ExtensionAPI {
  typebox: {
    Type: TypeBoxTypeLike;
    default?: unknown;
  };
  cwd?: string;
  logger?: {
    debug?(...args: unknown[]): void;
    info?(...args: unknown[]): void;
    warn?(...args: unknown[]): void;
    error?(...args: unknown[]): void;
  };
  on(
    event: string,
    handler: (
      event: Record<string, unknown>,
      ctx: ExtensionContext
    ) => unknown | Promise<unknown>
  ): void;
  registerTool(definition: ToolDefinition): void;
  registerCommand(name: string, opts: CommandDefinition): void;
  appendEntry(customType: string, data?: unknown): void;
  sendMessage?(
    msg: Record<string, unknown>,
    opts?: Record<string, unknown>
  ): void;
}

// ============================================================================
// Molt Event-Sourcing & Hierarchical Fold Block Types
// ============================================================================

export type BlockTier = 1 | 2 | 3;

export interface FoldedImageRef {
  entryId: string;
  ref: string;
  blockIndex: number;
  mimeType: string;
}

export interface FoldBlockRecord {
  blockId: string;
  tier: BlockTier;
  startEntryId: string;
  endEntryId: string;
  startRef: string;
  endRef: string;
  directEntryIds: string[];
  directBlockIds: string[];
  effectiveEntryIds: string[];
  summary: string;
  topic?: string;
  compressedTokens: number;
  sourceTokens: number;
  summaryTokens: number;
  mediaRefs: string[];
  mediaImages?: FoldedImageRef[];
  occurredStart: number;
  occurredEnd: number;
  createdAt: number;
  compressCallId: string;
}

export interface RewriteRecord {
  blockId: string;
  summary: string;
  topic?: string;
  summaryTokens: number;
  mediaRefs: string[];
}

export interface BlockRevision {
  summary: string;
  topic?: string;
  summaryTokens: number;
  mediaRefs: string[];
  revisionEntryId: string;
}

export type MoltEntryData =
  | {
      v: 1;
      op: "fold";
      blocks: FoldBlockRecord[];
      rewrites?: RewriteRecord[];
      compressCallId: string;
    }
  | {
      v: 1;
      op: "undo";
      blockId: string;
    }
  | {
      v: 1;
      op: "retire";
      blockIds: string[];
      reason: "manual";
    }
  | {
      v: 1;
      op: "config";
      enabled: boolean;
    };

export interface LiveFoldBlock extends FoldBlockRecord {
  foldEntryId: string;
  foldBranchIndex: number;
  currentRevisionEntryId: string;
  revisions: BlockRevision[];
  active: boolean;
  supersededBy?: string;
  retiredReason?: "manual" | "superseded";
  survivedTurns: number;
  age: "young" | "old";
}

export interface ReplayedBranchState {
  enabled: boolean;
  blocks: Map<string, LiveFoldBlock>;
  activeBlocks: LiveFoldBlock[];
  activeBlocksSig: string;
  consumedCompressCallIds: Set<string>;
  nextBlockSeq: number;
  totalAssistantTurns: number;
}

// ============================================================================
// Configuration & Prompts Types
// ============================================================================

export interface MoltPromptsConfig {
  compressPhilosophy?: string;
  tier1Rules?: string;
  tier2DistillRules?: string;
  tier3CondenseRules?: string;
}

export interface ResolvedMoltPrompts {
  compressPhilosophy: string;
  tier1Rules: string;
  tier2DistillRules: string;
  tier3CondenseRules: string;
}

export interface MoltPartialConfig {
  enabled?: boolean;
  nudgeGrowthTokens?: number | "auto";
  growthFloorTokens?: number;
  minPressureBenefitTokens?: number;
  maxContextLimitPct?: number;
  escalationBandStartPct?: number;
  emergencyThresholdPct?: number;
  minContextLimitPct?: number;
  promotionThreshold?: number;
  tier2TriggerBlocks?: number;
  tier2MinSummaryTokens?: number;
  tier2TriggerTokens?: number;
  tier3TriggerBlocks?: number;
  tier3MinSummaryTokens?: number;
  tier3TriggerTokens?: number;
  maxBreakevenTurnsNormal?: number;
  maxBreakevenTurnsPressure?: number;
  maxBreakevenTurnsHighTier?: number;
  breakevenFloorR?: number;
  preserveRecentMessages?: number;
  preserveRecentTokens?: number;
  preserveRecentTokensPct?: number;
  protectedTools?: string[];
  protectedLatestTools?: string[];
  protectedUserPatterns?: string[];
  neverPreserveRecentTools?: string[];
  requireNudge?: boolean;
  nudgeCreditWindowTurns?: number;
  requireRecommendation?: boolean;
  requireUsageSampleForPressure?: boolean;
  maxEstimateHoldRounds?: number;
  contextWindowOverride?: number;
  prompts?: MoltPromptsConfig;
}

export interface MoltRawConfigFile extends MoltPartialConfig {
  providers?: Record<string, MoltPartialConfig>;
  models?: Record<string, MoltPartialConfig>;
}

export interface MoltConfig {
  enabled: boolean;
  nudgeGrowthTokens: number | "auto";
  growthFloorTokens?: number;
  minPressureBenefitTokens: number;
  maxContextLimitPct: number;
  escalationBandStartPct: number;
  emergencyThresholdPct: number;
  minContextLimitPct: number;
  promotionThreshold: number;
  tier2TriggerBlocks: number;
  tier2MinSummaryTokens: number;
  tier2TriggerTokens: number;
  tier3TriggerBlocks: number;
  tier3MinSummaryTokens: number;
  tier3TriggerTokens: number;
  maxBreakevenTurnsNormal: number;
  maxBreakevenTurnsPressure: number;
  maxBreakevenTurnsHighTier: number;
  breakevenFloorR: number;
  preserveRecentMessages: number;
  preserveRecentTokens: number;
  preserveRecentTokensPct: number;
  protectedTools: string[];
  protectedLatestTools: string[];
  protectedUserPatterns: string[];
  neverPreserveRecentTools: string[];
  requireNudge: boolean;
  nudgeCreditWindowTurns: number;
  requireRecommendation: boolean;
  requireUsageSampleForPressure: boolean;
  maxEstimateHoldRounds: number;
  contextWindowOverride?: number;
  prompts: ResolvedMoltPrompts;
}

// ============================================================================
// Branch Alignment, Protection, Token Profiling & Candidate Types
// ============================================================================

export interface BranchMessageNode {
  entryId: string;
  entry: SessionEntry;
  message: AgentMessage;
  branchIndex: number;
  seq: number;
  ref: string;
  fingerprint: string;
  occurrenceKey: string;
  inActiveWindow: boolean;
  isHumanUser: boolean;
  timestamp: number;
}

export interface AlignedSlot {
  msgIndex: number;
  message: AgentMessage;
  kind: "matched" | "unpersisted" | "syntheticHeader" | "excluded";
  node?: BranchMessageNode;
  ref?: string;
  entryId?: string;
}

export interface AlignmentResult {
  isLiveSteering: boolean;
  postResetBranch: SessionEntry[];
  allNodes: BranchMessageNode[];
  activeNodes: BranchMessageNode[];
  compactionFirstKeptIndex: number;
  slots: AlignedSlot[];
  nodeByEntryId: Map<string, BranchMessageNode>;
  nodeByRef: Map<string, BranchMessageNode>;
}

export interface ContentBreakdown {
  toolTokens: number;
  codeTokens: number;
  summaryTokens: number;
  textTokens: number;
  totalTokens: number;
  toolPct: number;
  codePct: number;
  textPct: number;
}

export interface ProtectionResult {
  protectedEntryIds: Set<string>;
  protectedReasons: Map<string, string[]>;
  firstUserPinEndIndex: number;
  lastHumanUserEntryId?: string;
  activeUnrepliedEntryIds: Set<string>;
}

export interface CandidateRange {
  startRef: string;
  endRef: string;
  startEntryId: string;
  endEntryId: string;
  startNodeIndex: number;
  endNodeIndex: number;
  messageCount: number;
  tokens: number;
  breakdown: ContentBreakdown;
  occurredStart: number;
  occurredEnd: number;
}

export interface DistillationCandidate {
  targetTier: 2 | 3;
  startBlockId: string;
  endBlockId: string;
  blocks: LiveFoldBlock[];
  sourceTokens: number;
  estimatedSummaryTokens: number;
  prefixTokensX: number;
  tailTokensT: number;
  breakevenTurns: number;
}

// ============================================================================
// Economics, Nudge, Circuit Breaker & Cache Ledger Types
// ============================================================================

export interface PricingMultipliers {
  r: number;
  w: number;
  q: number;
  hasExplicitCost: boolean;
}

export interface BillingBaseline {
  promptTokens: number;
  activeBlocksSig: string;
  leafId: string | null;
  modelKey: string;
  hadTransientNudge: boolean;
  transientNudgeTokens: number;
  retainedCarrierTokens?: number;
  renderedEstimate: number;
  overhead: number;
  unfoldedPrunedIds: Set<string>;
}

export type NudgeMode =
  | "normal"
  | "escalation"
  | "pressure"
  | "emergency"
  | "stall";

export interface RecommendedRange {
  startRef: string;
  endRef: string;
  kind: "t1" | "distill";
}

export interface NudgeDecision {
  shouldNudge: boolean;
  reason: string;
  mode?: NudgeMode;
  primaryTier?: BlockTier;
  t1Candidates: CandidateRange[];
  t1TotalTokens: number;
  t1Breakeven?: number;
  distillationCandidates: DistillationCandidate[];
  piggybackDistillation: DistillationCandidate[];
  effectivePromptTokens: number;
  contextWindow: number;
  usagePct: number;
  growthSinceRef: number;
  breakdown: ContentBreakdown;
  tokenCountSource: "usage" | "estimate";
  deferredNudgeCount?: number;
  nextCooldownPromptTokens?: number;
}

export interface PendingNudgeSnapshot {
  prevLastShownByTier: Record<BlockTier, number>;
  prevLastShownTurnByTier: Record<BlockTier, number>;
  prevLastPressureNudgeTokens: number;
  prevLastPressureNudgeTurn: number;
  prevT1HarvestStall: boolean;
  prevLastT1FirePending: number | null;
  prevIgnoredT1NudgeCount: number;
  prevNudgeCreditExpiresAtTurn: number;
  prevLastRecommendedRanges: RecommendedRange[];
}

export interface AbortReanchorState {
  anchor: number;
}

export interface CircuitBreakerState {
  consecutiveFailures: number;
  trippedAtMs: number | null;
  emergencyRescueUsed: boolean;
  rangeFailCounts: Map<string, number>;
}

export interface CachePrefixDriftInfo {
  kind: "system_prompt" | "message";
  messageIndex?: number;
  messageRole?: string;
  matchedTokensBeforeDiff: number;
  invalidatedStableTokens: number;
}

export interface CacheHealthAlert {
  kind: "prefix_drift" | "cache_frozen" | "upstream_cache_drop";
  consecutiveTurns: number;
  hitRate: number;
  prefixWarmRate: number;
  cacheRead: number;
  promptTokens: number;
  missedExternalTokens: number;
  drift?: CachePrefixDriftInfo;
  sinceTurnSeq: number;
  lastTurnSeq: number;
}

export interface CacheTurnRecord {
  turnSeq: number;
  timestamp: number;
  modelKey: string;
  promptTokens: number;
  cacheRead: number;
  cacheWrite: number;
  uncachedInput: number;
  outputTokens: number;
  hitRate: number;
  lcpRatio: number;
  idleMinutes: number;
  attribution: {
    newContent: number;
    foldRepay: number;
    modelSwitch: number;
    ttlOrExternal: number;
  };
  anomalyReason?: string;
  driftInfo?: CachePrefixDriftInfo;
}

export interface FoldEconomicsEntry {
  blockId: string;
  tier: BlockTier;
  foldTurnSeq: number;
  sourceTokensS: number;
  summaryTokensSigma: number;
  prefixTokensX: number;
  pricing: PricingMultipliers;
  measuredRepayT: number;
  turnsSinceFold: number;
  coolingTurnsRemaining: number;
  actualCostC1: number;
  perTurnSavings: number;
  actualBreakevenTurns: number;
  netSavedTokens: number;
  status: "REPAYING" | "PAID BACK";
}

export interface SentContextSnapshot {
  activeBlocksSig: string;
  unfoldedPrunedIds: Set<string>;
  renderedEstimate: number;
  hadTransientNudge: boolean;
  transientNudgeTokens: number;
  retainedCarrierTokens?: number;
  modelKey: string;
  messageFingerprints: string[];
  systemPromptHash: string;
  sentAtMs: number;
}

export interface EmergencyPauseSnapshot {
  promptTokens: number;
  contextWindow: number;
  usagePct: number;
  thresholdPct: number;
  triggeredAtTurnSeq: number;
}

export interface ExportedFileRecord {
  filePath: string;
  createdAt: number;
  bytes: number;
}
