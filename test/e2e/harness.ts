import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { Subprocess } from "bun";
import { MockLLMServer } from "./mock-llm";

export const MOLT_REPO_ROOT = "/home/youngwen/Code/molt";
export const MOLT_EXTENSION_ENTRY = path.join(MOLT_REPO_ROOT, "src", "index.ts");

export const REAL_PROTECTED_DIRS = [
  "/home/youngwen/.omp",
  "/home/youngwen/.local/share/billion-context",
] as const;

export interface FileStatRecord {
  kind: "file" | "dir" | "symlink" | "other";
  size: bigint;
  mtimeNs: bigint;
}

export type DirTreeSnapshot = Map<string, FileStatRecord>;

function walkDirTree(rootDir: string, currentDir: string, out: DirTreeSnapshot): void {
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(currentDir, { withFileTypes: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "ENOENT" || code === "ENOTDIR") return;
    throw err;
  }

  for (const dirent of entries) {
    const fullPath = path.join(currentDir, dirent.name);
    const relKey = path.relative(rootDir, fullPath);
    let st: fs.BigIntStats;
    try {
      st = fs.lstatSync(fullPath, { bigint: true });
    } catch (err) {
      const code = (err as NodeJS.ErrnoException).code;
      if (code === "ENOENT") continue;
      throw err;
    }

    const kind: FileStatRecord["kind"] = st.isSymbolicLink()
      ? "symlink"
      : st.isDirectory()
        ? "dir"
        : st.isFile()
          ? "file"
          : "other";

    out.set(relKey, {
      kind,
      size: st.size,
      mtimeNs: st.mtimeNs,
    });

    if (kind === "dir") {
      walkDirTree(rootDir, fullPath, out);
    }
  }
}

export function snapshotSingleDirectory(dirPath: string): DirTreeSnapshot {
  const map: DirTreeSnapshot = new Map();
  let rootStat: fs.BigIntStats;
  try {
    rootStat = fs.lstatSync(dirPath, { bigint: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code === "ENOENT") return map;
    throw err;
  }

  map.set(".", {
    kind: rootStat.isDirectory() ? "dir" : rootStat.isSymbolicLink() ? "symlink" : "file",
    size: rootStat.size,
    mtimeNs: rootStat.mtimeNs,
  });

  if (rootStat.isDirectory()) {
    walkDirTree(dirPath, dirPath, map);
  }
  return map;
}

export type ProtectedDirsSnapshot = Map<string, DirTreeSnapshot>;

export function captureProtectedDirsSnapshot(): ProtectedDirsSnapshot {
  const snap: ProtectedDirsSnapshot = new Map();
  for (const dir of REAL_PROTECTED_DIRS) {
    snap.set(dir, snapshotSingleDirectory(dir));
  }
  return snap;
}

const spawnedOmpPids = new Set<number>();

function isExternalBiliDaemonRunning(): boolean {
  try {
    const proc = Bun.spawnSync(["pgrep", "-f", "billion-context"], {
      stdout: "pipe",
      stderr: "pipe",
    });
    return proc.exitCode === 0 && proc.stdout.toString().trim().length > 0;
  } catch {
    return false;
  }
}

function isExternalOmpProcessRunning(): boolean {
  try {
    const proc = Bun.spawnSync(["pgrep", "-x", "omp"], {
      stdout: "pipe",
      stderr: "pipe",
    });
    if (proc.exitCode !== 0) return false;
    const pids = proc.stdout
      .toString()
      .split(/\s+/)
      .map((s) => Number.parseInt(s, 10))
      .filter((n) => Number.isFinite(n) && n > 0);
    return pids.some((pid) => !spawnedOmpPids.has(pid));
  } catch {
    return false;
  }
}

function isLiveBiliDaemonVolatileFile(relPath: string): boolean {
  const norm = relPath.replace(/\\/g, "/");
  return (
    norm === "sessions/index.db" ||
    norm === "sessions/index.db-wal" ||
    norm === "sessions/index.db-shm" ||
    norm.endsWith(".db") ||
    norm.endsWith(".db-wal") ||
    norm.endsWith(".db-shm") ||
    norm.endsWith(".log")
  );
}

function isLiveExternalOmpVolatileFile(relPath: string): boolean {
  const norm = relPath.replace(/\\/g, "/");
  if (
    norm.includes("molt-e2e") ||
    norm.includes("molt-strace") ||
    norm.includes("-Code-molt")
  ) {
    return false;
  }
  return (
    norm.endsWith(".db") ||
    norm.endsWith(".db-wal") ||
    norm.endsWith(".db-shm") ||
    norm.endsWith(".log") ||
    norm.startsWith("logs/") ||
    norm.startsWith("run/") ||
    norm.startsWith("cache/") ||
    norm === "agent/predict" ||
    norm.startsWith("agent/predict/") ||
    norm.startsWith("agent/sessions/")
  );
}

export function assertProtectedDirsUnchanged(before: ProtectedDirsSnapshot): void {
  const diffs: string[] = [];
  const biliDaemonActive = isExternalBiliDaemonRunning();
  const externalOmpActive = isExternalOmpProcessRunning();

  for (const dir of REAL_PROTECTED_DIRS) {
    const prev = before.get(dir) ?? new Map<string, FileStatRecord>();
    const curr = snapshotSingleDirectory(dir);
    const isBiliDir = dir === "/home/youngwen/.local/share/billion-context";
    const isOmpDir = dir === "/home/youngwen/.omp";

    for (const [rel, prevRec] of prev.entries()) {
      const currRec = curr.get(rel);
      if (!currRec) {
        if (isOmpDir && externalOmpActive && isLiveExternalOmpVolatileFile(rel)) {
          continue;
        }
        diffs.push(`REMOVED: ${path.join(dir, rel)}`);
      } else if (
        currRec.kind !== prevRec.kind ||
        currRec.size !== prevRec.size ||
        currRec.mtimeNs !== prevRec.mtimeNs
      ) {
        if (
          isBiliDir &&
          biliDaemonActive &&
          currRec.kind === prevRec.kind &&
          isLiveBiliDaemonVolatileFile(rel)
        ) {
          continue;
        }
        if (
          isOmpDir &&
          externalOmpActive &&
          currRec.kind === prevRec.kind &&
          isLiveExternalOmpVolatileFile(rel)
        ) {
          continue;
        }
        diffs.push(
          `MODIFIED: ${path.join(dir, rel)} (kind=${prevRec.kind}->${currRec.kind}, size=${prevRec.size}->${currRec.size}, mtimeNs=${prevRec.mtimeNs}->${currRec.mtimeNs})`
        );
      }
    }

    for (const rel of curr.keys()) {
      if (!prev.has(rel)) {
        if (isOmpDir && externalOmpActive && isLiveExternalOmpVolatileFile(rel)) {
          // Ensure the newly created file does NOT belong to our test sandbox!
          if (!rel.includes("molt-e2e") && !rel.includes("molt-strace")) {
            continue;
          }
        }
        diffs.push(`ADDED: ${path.join(dir, rel)}`);
      }
    }
  }

  if (diffs.length > 0) {
    throw new Error(
      `CRITICAL ISOLATION VIOLATION! Real user directories changed during E2E test (${diffs.length} diffs):\n` +
        diffs.slice(0, 30).join("\n")
    );
  }
}

export function hasStraceBinary(): boolean {
  return fs.existsSync("/usr/bin/strace");
}

/**
 * Kernel-level isolation verification: wraps a real isolated `omp --mode rpc`
 * subprocess tree under `strace -f -e trace=file` and asserts ZERO filesystem
 * syscalls touch `/home/youngwen/.omp` or `/home/youngwen/.local/share/billion-context`.
 */
export async function verifyZeroProtectedDirSyscallsWithStrace(
  mockServer: MockLLMServer,
  opts?: { loadMoltExtension?: boolean }
): Promise<{ straceLines: number; violations: string[] }> {
  if (!hasStraceBinary()) {
    throw new Error("/usr/bin/strace is not available");
  }
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "molt-strace-"));
  const straceLog = path.join(tmpDir, "strace.log");
  try {
    const loadMolt = opts?.loadMoltExtension ?? true;
    const session = await OmpRpcSession.start({
      mockServer,
      existingTmpDir: tmpDir,
      loadMoltExtension: loadMolt,
      tools: loadMolt
        ? ["read", "bash", "grep", "compress", "decompress", "search_folded", "molt_status"]
        : ["read"],
      workFiles: { "probe.txt": "strace isolation probe content\n" },
      straceOutputPath: straceLog,
    });
    try {
      mockServer.enqueue(
        { toolCalls: [{ name: "read", arguments: { path: "probe.txt" } }] },
        { text: "Strace probe complete." }
      );
      await session.prompt("Read probe.txt and confirm");
    } finally {
      await session.close();
    }

    const raw = fs.existsSync(straceLog) ? fs.readFileSync(straceLog, "utf-8") : "";
    const lines = raw.split("\n").filter((l) => l.length > 0);
    const violations: string[] = [];
    for (const line of lines) {
      if (
        line.includes("/home/youngwen/.omp") ||
        line.includes("/home/youngwen/.local/share/billion-context")
      ) {
        violations.push(line);
      }
    }
    if (violations.length > 0) {
      throw new Error(
        `KERNEL SYSCALL ISOLATION VIOLATION! Isolated omp touched protected real dirs (${violations.length} syscalls):\n` +
          violations.slice(0, 20).join("\n")
      );
    }
    return { straceLines: lines.length, violations };
  } finally {
    const resolvedTmp = path.resolve(tmpDir);
    const resolvedOsTmp = path.resolve(os.tmpdir());
    if (resolvedTmp.startsWith(resolvedOsTmp + path.sep)) {
      fs.rmSync(resolvedTmp, { recursive: true, force: true });
    }
  }
}

// ============================================================================
// Sandbox Config & Models YAML Generation
// ============================================================================

export interface CompactionConfigOptions {
  enabled: boolean;
  supersedeReads: boolean;
  dropUseless: boolean;
  thresholdTokens?: number;
  thresholdPercent?: number;
  reserveTokens?: number;
  keepRecentTokens?: number;
  methodOrder?: string[];
}

export interface SandboxOptions {
  mockServer: MockLLMServer;
  /** Initial model in `provider/modelId` form. Defaults to `mock-openai/mock-gpt-vision`. */
  model?: string;
  /** Optional override for `contextWindow` of all mock models (default 200000). */
  contextWindow?: number;
  /** Compaction config in `$TMP/.omp/agent/config.yml`. Defaults to all false. */
  compaction?: CompactionConfigOptions;
  /** Optional MOLT_CONFIG JSON object (written inside tmpDir and passed via env.MOLT_CONFIG). */
  moltEnvConfig?: Record<string, unknown>;
  /** Optional `$TMP/work/.molt.json` project config. */
  moltProjectConfig?: Record<string, unknown>;
  /** Optional `$TMP/.xdg/config/molt/config.json` XDG global config. */
  moltXdgConfig?: Record<string, unknown>;
  /** Optional extra extensions loaded BEFORE molt (e.g. `<memories>` injector). */
  extraExtensionsBefore?: string[];
  /** Optional extra extensions loaded AFTER molt (e.g. fixture `todo_write` / `useless_probe`). */
  extraExtensionsAfter?: string[];
  /** Override whether to load molt extension (default true). */
  loadMoltExtension?: boolean;
  /** Optional `--tools` CSV list. If omitted, passes default compact set. Set `null` to omit flag. */
  tools?: string[] | null;
  /** Optional initial files to create under `$TMP/work`. */
  workFiles?: Record<string, string | Uint8Array>;
  /** Optional explicit tmpDir reuse (used internally for `--resume`). */
  existingTmpDir?: string;
  /** Optional `--resume <sessionFile>` argument. */
  resumeSessionFile?: string;
  /** If true on resume, omit `--model` so omp restores the saved model. */
  omitModel?: boolean;
  /** Optional `omp` executable path override (defaults to `omp`). */
  ompBin?: string;
  /** If true, omit `--no-ui` so `omp --mode rpc` emits `extension_ui_request` notify frames. */
  enableRpcUi?: boolean;
  /** Optional internal path to record `strace -f -e trace=file` output. */
  straceOutputPath?: string;
}

function buildModelsYaml(port: number, contextWindow: number): string {
  return [
    "providers:",
    "  mock-openai:",
    `    baseUrl: http://127.0.0.1:${port}/openai/v1`,
    "    api: openai-completions",
    "    auth: none",
    "    compat:",
    "      supportsPromptCacheKey: true",
    "    models:",
    "      - id: mock-gpt-vision",
    "        name: Mock GPT Vision",
    "        reasoning: false",
    `        contextWindow: ${contextWindow}`,
    "        maxTokens: 4096",
    "        input: [text, image]",
    "        cost:",
    "          input: 2.5",
    "          output: 10",
    "          cacheRead: 0.25",
    "          cacheWrite: 2.5",
    "      - id: mock-gpt-text",
    "        name: Mock GPT Text",
    "        reasoning: false",
    `        contextWindow: ${contextWindow}`,
    "        maxTokens: 4096",
    "        input: [text]",
    "        cost:",
    "          input: 0",
    "          output: 0",
    "          cacheRead: 0",
    "          cacheWrite: 0",
    "      - id: deepseek-mock-reasoner",
    "        name: Mock DeepSeek Reasoner",
    "        reasoning: true",
    `        contextWindow: ${contextWindow}`,
    "        maxTokens: 4096",
    "        input: [text]",
    "        cost:",
    "          input: 0.3",
    "          output: 1.2",
    "          cacheRead: 0.03",
    "          cacheWrite: 0.3",
    "  mock-responses:",
    `    baseUrl: http://127.0.0.1:${port}/responses/v1`,
    "    api: openai-responses",
    "    auth: none",
    "    models:",
    "      - id: mock-gpt-responses",
    "        name: Mock GPT Responses",
    "        reasoning: false",
    `        contextWindow: ${contextWindow}`,
    "        maxTokens: 4096",
    "        input: [text, image]",
    "        cost:",
    "          input: 2.5",
    "          output: 10",
    "          cacheRead: 0.25",
    "          cacheWrite: 2.5",
    "  mock-anthropic:",
    `    baseUrl: http://127.0.0.1:${port}/anthropic`,
    "    api: anthropic-messages",
    "    auth: none",
    "    models:",
    "      - id: mock-claude",
    "        name: Mock Claude",
    "        reasoning: false",
    `        contextWindow: ${contextWindow}`,
    "        maxTokens: 4096",
    "        input: [text, image]",
    "        cost:",
    "          input: 3",
    "          output: 15",
    "          cacheRead: 0.3",
    "          cacheWrite: 3.75",
    "",
  ].join("\n");
}

function buildConfigYaml(compaction: CompactionConfigOptions): string {
  const lines = [
    "compaction:",
    `  enabled: ${compaction.enabled}`,
    `  supersedeReads: ${compaction.supersedeReads}`,
    `  dropUseless: ${compaction.dropUseless}`,
  ];
  if (compaction.thresholdTokens !== undefined) {
    lines.push(`  thresholdTokens: ${compaction.thresholdTokens}`);
  }
  if (compaction.thresholdPercent !== undefined) {
    lines.push(`  thresholdPercent: ${compaction.thresholdPercent}`);
  }
  if (compaction.reserveTokens !== undefined) {
    lines.push(`  reserveTokens: ${compaction.reserveTokens}`);
  }
  if (compaction.keepRecentTokens !== undefined) {
    lines.push(`  keepRecentTokens: ${compaction.keepRecentTokens}`);
  }
  if (compaction.methodOrder !== undefined) {
    lines.push(`  methodOrder: [${compaction.methodOrder.join(", ")}]`);
  }
  lines.push("");
  return lines.join("\n");
}

/**
 * Strictly constructs a zero-inheritance whitelisted env object.
 * NEVER spreads `process.env`!
 */
export function buildWhitelistedEnv(
  tmpDir: string,
  moltConfigPath?: string
): Record<string, string> {
  const resolvedTmp = path.resolve(tmpDir);
  const env: Record<string, string> = {
    PATH: process.env.PATH ?? "/usr/local/bin:/usr/bin:/bin",
    HOME: resolvedTmp,
    TMPDIR: resolvedTmp,
    XDG_CONFIG_HOME: path.join(resolvedTmp, ".xdg", "config"),
    XDG_DATA_HOME: path.join(resolvedTmp, ".xdg", "data"),
    XDG_STATE_HOME: path.join(resolvedTmp, ".xdg", "state"),
    XDG_CACHE_HOME: path.join(resolvedTmp, ".xdg", "cache"),
    LANG: "C.UTF-8",
    TERM: "dumb",
    NO_PROXY: "127.0.0.1,localhost",
  };

  if (moltConfigPath !== undefined) {
    const resolvedConfig = path.resolve(moltConfigPath);
    if (!resolvedConfig.startsWith(resolvedTmp + path.sep)) {
      throw new Error(
        `MOLT_CONFIG must point inside tmpDir (${resolvedTmp}), got: ${resolvedConfig}`
      );
    }
    env.MOLT_CONFIG = resolvedConfig;
  }

  return env;
}

// ============================================================================
// NDJSON RPC Client for Real `omp --mode rpc --no-ui`
// ============================================================================

export interface RpcImageInput {
  type: "image";
  data: string;
  mimeType: string;
}

export interface RpcEvent {
  type: string;
  [key: string]: unknown;
}

export interface UiNotification {
  message: string;
  notifyType?: string;
}

export interface UiStatusUpdate {
  statusKey: string;
  statusText?: string;
}

export interface ToolResultRecord {
  toolCallId?: string;
  toolName?: string;
  content: unknown;
  text: string;
  isError: boolean;
  details?: unknown;
}

export interface PromptResult {
  response: RpcEvent;
  agentInvoked: boolean;
  events: RpcEvent[];
  notifications: UiNotification[];
  statusUpdates: UiStatusUpdate[];
  commandOutputs: string[];
  customMessages: Array<{ customType?: string; text: string; raw: Record<string, unknown> }>;
  toolResults: ToolResultRecord[];
  assistantMessages: Record<string, unknown>[];
  agentEndEvent?: RpcEvent;
  promptResultEvent?: RpcEvent;
  extensionErrors: RpcEvent[];
}

interface PendingRpcResponse {
  resolve: (frame: RpcEvent) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface ActivePromptCollector {
  requestId: string;
  events: RpcEvent[];
  notifications: UiNotification[];
  statusUpdates: UiStatusUpdate[];
  commandOutputs: string[];
  customMessages: Array<{ customType?: string; text: string; raw: Record<string, unknown> }>;
  toolResults: ToolResultRecord[];
  assistantMessages: Record<string, unknown>[];
  extensionErrors: RpcEvent[];
  agentEndEvent?: RpcEvent;
  promptResultEvent?: RpcEvent;
  onPromptSettled?: (ev: RpcEvent) => void;
}

function flattenContentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => {
      if (typeof block === "string") return block;
      if (block && typeof block === "object" && typeof (block as Record<string, unknown>).text === "string") {
        return String((block as Record<string, unknown>).text);
      }
      return "";
    })
    .join("");
}

export class OmpRpcSession {
  public readonly tmpDir: string;
  public readonly workDir: string;
  public readonly sessionDir: string;
  public readonly env: Record<string, string>;
  public readonly allEvents: RpcEvent[] = [];
  public readonly stderrLines: string[] = [];

  private proc: Subprocess<"pipe", "pipe", "pipe"> | null = null;
  private reqCounter = 0;
  private pending = new Map<string, PendingRpcResponse>();
  private activeCollector: ActivePromptCollector | null = null;
  private readyPromise: Promise<void>;
  private resolveReady!: () => void;
  private rejectReady!: (err: Error) => void;
  private closed = false;
  private readonly options: SandboxOptions;
  private readonly moltConfigPath?: string;

  private constructor(
    tmpDir: string,
    env: Record<string, string>,
    options: SandboxOptions,
    moltConfigPath?: string
  ) {
    this.tmpDir = tmpDir;
    this.workDir = path.join(tmpDir, "work");
    this.sessionDir = path.join(tmpDir, "sessions");
    this.env = env;
    this.options = options;
    this.moltConfigPath = moltConfigPath;
    this.readyPromise = new Promise<void>((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });
  }

  public static async start(options: SandboxOptions): Promise<OmpRpcSession> {
    const tmpDir =
      options.existingTmpDir ??
      fs.mkdtempSync(path.join(os.tmpdir(), "molt-e2e-"));

    const agentDir = path.join(tmpDir, ".omp", "agent");
    const workDir = path.join(tmpDir, "work");
    const sessionDir = path.join(tmpDir, "sessions");
    const xdgConfigMolt = path.join(tmpDir, ".xdg", "config", "molt");

    fs.mkdirSync(agentDir, { recursive: true });
    fs.mkdirSync(workDir, { recursive: true });
    fs.mkdirSync(sessionDir, { recursive: true });
    fs.mkdirSync(path.join(tmpDir, ".xdg", "data"), { recursive: true });
    fs.mkdirSync(path.join(tmpDir, ".xdg", "state"), { recursive: true });
    fs.mkdirSync(path.join(tmpDir, ".xdg", "cache"), { recursive: true });

    const contextWindow = options.contextWindow ?? 200_000;
    fs.writeFileSync(
      path.join(agentDir, "models.yml"),
      buildModelsYaml(options.mockServer.port, contextWindow),
      "utf-8"
    );

    const compaction: CompactionConfigOptions = options.compaction ?? {
      enabled: false,
      supersedeReads: false,
      dropUseless: false,
    };
    fs.writeFileSync(
      path.join(agentDir, "config.yml"),
      buildConfigYaml(compaction),
      "utf-8"
    );

    if (options.moltXdgConfig !== undefined) {
      fs.mkdirSync(xdgConfigMolt, { recursive: true });
      fs.writeFileSync(
        path.join(xdgConfigMolt, "config.json"),
        JSON.stringify(options.moltXdgConfig, null, 2),
        "utf-8"
      );
    }

    if (options.moltProjectConfig !== undefined) {
      fs.writeFileSync(
        path.join(workDir, ".molt.json"),
        JSON.stringify(options.moltProjectConfig, null, 2),
        "utf-8"
      );
    }

    let moltConfigPath: string | undefined;
    if (options.moltEnvConfig !== undefined) {
      moltConfigPath = path.join(tmpDir, "molt-env-config.json");
      fs.writeFileSync(
        moltConfigPath,
        JSON.stringify(options.moltEnvConfig, null, 2),
        "utf-8"
      );
    }

    if (options.workFiles) {
      for (const [relPath, content] of Object.entries(options.workFiles)) {
        const target = path.join(workDir, relPath);
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.writeFileSync(target, content);
      }
    }

    const env = buildWhitelistedEnv(tmpDir, moltConfigPath);
    const session = new OmpRpcSession(tmpDir, env, options, moltConfigPath);
    await session.spawnProcess();
    return session;
  }

  private async spawnProcess(): Promise<void> {
    const ompBin = this.options.ompBin ?? "omp";
    const args: string[] = [
      "--thinking",
      "off",
      "--no-extensions",
    ];

    for (const ext of this.options.extraExtensionsBefore ?? []) {
      args.push("-e", ext);
    }
    if (this.options.loadMoltExtension !== false) {
      args.push("-e", MOLT_EXTENSION_ENTRY);
    }
    for (const ext of this.options.extraExtensionsAfter ?? []) {
      args.push("-e", ext);
    }

    args.push(
      "--no-skills",
      "--no-rules",
      "--no-context-files",
      "--no-title",
      "--no-lsp",
      "--no-pty",
      "--offline",
      "--auto-approve",
      "--mode",
      "rpc",
      ...(this.options.enableRpcUi ? [] : ["--no-ui"]),
      "--session-dir",
      this.sessionDir,
      "--cwd",
      this.workDir
    );

    if (this.options.tools !== null) {
      const loadMolt = this.options.loadMoltExtension !== false;
      const toolsList =
        this.options.tools ??
        (loadMolt
          ? [
              "read",
              "bash",
              "grep",
              "compress",
              "decompress",
              "search_folded",
              "molt_status",
            ]
          : ["read", "bash", "grep"]);
      if (toolsList.length > 0) {
        args.push("--tools", toolsList.join(","));
      }
    }

    if (this.options.resumeSessionFile) {
      args.push("--resume", this.options.resumeSessionFile);
    }

    if (!this.options.omitModel) {
      args.push("--model", this.options.model ?? "mock-openai/mock-gpt-vision");
    }

    const spawnCmd = this.options.straceOutputPath
      ? [
          "/usr/bin/strace",
          "-f",
          "-e",
          "trace=file",
          "-o",
          this.options.straceOutputPath,
          ompBin,
          ...args,
        ]
      : [ompBin, ...args];

    this.proc = Bun.spawn(spawnCmd, {
      cwd: this.workDir,
      env: this.env,
      stdin: "pipe",
      stdout: "pipe",
      stderr: "pipe",
    });
    const spawnedPid = this.proc.pid;
    spawnedOmpPids.add(spawnedPid);

    this.pumpStdout(this.proc.stdout);
    this.pumpStderr(this.proc.stderr);

    this.proc.exited.then((code) => {
      spawnedOmpPids.delete(spawnedPid);
      const err = new Error(
        `omp RPC process exited unexpectedly (code=${code}).\nStderr:\n${this.stderrLines.join("\n")}`
      );
      if (!this.closed) {
        this.rejectReady(err);
        for (const [id, p] of this.pending.entries()) {
          clearTimeout(p.timer);
          p.reject(err);
          this.pending.delete(id);
        }
      }
    });

    let readyTimer: ReturnType<typeof setTimeout> | undefined;
    const readyTimeout = new Promise<void>((_, reject) => {
      readyTimer = setTimeout(
        () =>
          reject(
            new Error(
              `Timed out waiting for omp RPC ready.\nStderr:\n${this.stderrLines.join("\n")}`
            )
          ),
        20_000
      );
    });

    try {
      await Promise.race([this.readyPromise, readyTimeout]);
    } finally {
      if (readyTimer !== undefined) clearTimeout(readyTimer);
    }
  }

  private async pumpStdout(stream: ReadableStream<Uint8Array>): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nlIdx = buffer.indexOf("\n");
        while (nlIdx !== -1) {
          const line = buffer.slice(0, nlIdx).trim();
          buffer = buffer.slice(nlIdx + 1);
          if (line.length > 0) {
            this.handleStdoutLine(line);
          }
          nlIdx = buffer.indexOf("\n");
        }
      }
      const trailing = buffer.trim();
      if (trailing.length > 0) {
        this.handleStdoutLine(trailing);
      }
    } catch {
      // Process stream closed
    }
  }

  private async pumpStderr(stream: ReadableStream<Uint8Array>): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nlIdx = buffer.indexOf("\n");
        while (nlIdx !== -1) {
          const line = buffer.slice(0, nlIdx);
          buffer = buffer.slice(nlIdx + 1);
          this.stderrLines.push(line);
          if (this.stderrLines.length > 200) {
            this.stderrLines.shift();
          }
          nlIdx = buffer.indexOf("\n");
        }
      }
      if (buffer.trim().length > 0) {
        this.stderrLines.push(buffer);
      }
    } catch {
      // Process stream closed
    }
  }

  private handleStdoutLine(line: string): void {
    let frame: RpcEvent;
    try {
      const parsed: unknown = JSON.parse(line);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return;
      frame = parsed as RpcEvent;
    } catch {
      this.stderrLines.push(`[non-json stdout] ${line}`);
      return;
    }

    this.allEvents.push(frame);

    if (frame.type === "ready" || frame.type === "available_commands_update") {
      this.resolveReady();
    }

    if (frame.type === "response" && typeof frame.id === "string") {
      const p = this.pending.get(frame.id);
      if (p) {
        clearTimeout(p.timer);
        this.pending.delete(frame.id);
        p.resolve(frame);
      }
      return;
    }

    const col = this.activeCollector;
    if (!col) return;

    col.events.push(frame);

    if (frame.type === "extension_ui_request") {
      if (frame.method === "notify" && typeof frame.message === "string") {
        col.notifications.push({
          message: frame.message,
          notifyType: typeof frame.notifyType === "string" ? frame.notifyType : undefined,
        });
      } else if (frame.method === "setStatus" && typeof frame.statusKey === "string") {
        col.statusUpdates.push({
          statusKey: frame.statusKey,
          statusText: typeof frame.statusText === "string" ? frame.statusText : undefined,
        });
      }
    } else if (frame.type === "command_output" && typeof frame.text === "string") {
      col.commandOutputs.push(frame.text);
    } else if (frame.type === "extension_error") {
      col.extensionErrors.push(frame);
    } else if (frame.type === "tool_execution_end") {
      const resObj = (frame.result ?? frame) as Record<string, unknown>;
      const content = resObj.content ?? frame.content;
      col.toolResults.push({
        toolCallId: typeof frame.toolCallId === "string" ? frame.toolCallId : undefined,
        toolName: typeof frame.toolName === "string" ? frame.toolName : undefined,
        content,
        text: flattenContentText(content),
        isError: frame.isError === true || resObj.isError === true,
        details: resObj.details,
      });
    } else if (frame.type === "message_end") {
      const msg = frame.message as Record<string, unknown> | undefined;
      if (msg && msg.role === "assistant") {
        col.assistantMessages.push(msg);
      } else if (msg && (msg.role === "custom" || typeof msg.customType === "string")) {
        col.customMessages.push({
          customType: typeof msg.customType === "string" ? msg.customType : undefined,
          text: flattenContentText(msg.content),
          raw: msg,
        });
      }
    } else if (frame.type === "agent_end") {
      col.agentEndEvent = frame;
    } else if (
      frame.type === "prompt_result" &&
      frame.id === col.requestId
    ) {
      col.promptResultEvent = frame;
      if (col.onPromptSettled) {
        const cb = col.onPromptSettled;
        col.onPromptSettled = undefined;
        cb(frame);
      }
    }
  }

  public async sendCommand(
    type: string,
    payload: Record<string, unknown> = {},
    timeoutMs = 20_000,
    explicitId?: string
  ): Promise<RpcEvent> {
    if (!this.proc || this.closed) {
      throw new Error("omp RPC process is not running");
    }
    const id = explicitId ?? `rpc_${++this.reqCounter}`;
    const msg = JSON.stringify({ id, type, ...payload }) + "\n";

    const responsePromise = new Promise<RpcEvent>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(
          new Error(
            `RPC command "${type}" (id=${id}) timed out after ${timeoutMs}ms.\nStderr:\n${this.stderrLines.join("\n")}`
          )
        );
      }, timeoutMs);
      this.pending.set(id, { resolve, reject, timer });
    });

    this.proc.stdin.write(msg);
    this.proc.stdin.flush();
    return responsePromise;
  }

  public async prompt(
    message: string,
    opts?: { images?: RpcImageInput[]; timeoutMs?: number }
  ): Promise<PromptResult> {
    const timeoutMs = opts?.timeoutMs ?? 30_000;
    const requestId = `rpc_${++this.reqCounter}`;
    const collector: ActivePromptCollector = {
      requestId,
      events: [],
      notifications: [],
      statusUpdates: [],
      commandOutputs: [],
      customMessages: [],
      toolResults: [],
      assistantMessages: [],
      extensionErrors: [],
    };
    this.activeCollector = collector;

    let settled = false;
    let settledTimer: ReturnType<typeof setTimeout> | undefined;
    const promptSettledPromise = new Promise<RpcEvent>((resolve, reject) => {
      settledTimer = setTimeout(() => {
        if (!settled) {
          reject(
            new Error(
              `Timed out waiting for prompt_result (id=${requestId}) for prompt "${message.slice(0, 80)}".\n` +
                `Collected events: ${collector.events.map((e) => e.type).join(", ")}\n` +
                `Stderr:\n${this.stderrLines.join("\n")}`
            )
          );
        }
      }, timeoutMs);

      collector.onPromptSettled = (ev) => {
        settled = true;
        if (settledTimer !== undefined) clearTimeout(settledTimer);
        resolve(ev);
      };
    });

    try {
      const payload: Record<string, unknown> = { message };
      if (opts?.images && opts.images.length > 0) {
        payload.images = opts.images;
      }
      const response = await this.sendCommand("prompt", payload, timeoutMs, requestId);

      if (response.success === false) {
        settled = true;
        if (settledTimer !== undefined) clearTimeout(settledTimer);
        return {
          response,
          agentInvoked: false,
          events: collector.events,
          notifications: collector.notifications,
          statusUpdates: collector.statusUpdates,
          commandOutputs: collector.commandOutputs,
          customMessages: collector.customMessages,
          toolResults: collector.toolResults,
          assistantMessages: collector.assistantMessages,
          extensionErrors: collector.extensionErrors,
        };
      }

      const respData = response.data as Record<string, unknown> | undefined;
      if (respData?.agentInvoked === false) {
        settled = true;
        if (settledTimer !== undefined) clearTimeout(settledTimer);
        await Bun.sleep(20);
        return {
          response,
          agentInvoked: false,
          events: collector.events,
          notifications: collector.notifications,
          statusUpdates: collector.statusUpdates,
          commandOutputs: collector.commandOutputs,
          customMessages: collector.customMessages,
          toolResults: collector.toolResults,
          assistantMessages: collector.assistantMessages,
          extensionErrors: collector.extensionErrors,
        };
      }

      const promptResultEvent = collector.promptResultEvent ?? (await promptSettledPromise);
      return {
        response,
        agentInvoked: collector.agentEndEvent !== undefined,
        events: collector.events,
        notifications: collector.notifications,
        statusUpdates: collector.statusUpdates,
        commandOutputs: collector.commandOutputs,
        customMessages: collector.customMessages,
        toolResults: collector.toolResults,
        assistantMessages: collector.assistantMessages,
        agentEndEvent: collector.agentEndEvent,
        promptResultEvent,
        extensionErrors: collector.extensionErrors,
      };
    } finally {
      if (settledTimer !== undefined) clearTimeout(settledTimer);
      this.activeCollector = null;
    }
  }

  public async runSlashCommand(command: string): Promise<PromptResult> {
    const normalized = command.startsWith("/") ? command : `/${command}`;
    return this.prompt(normalized);
  }

  public async setModel(provider: string, modelId: string): Promise<RpcEvent> {
    const resp = await this.sendCommand("set_model", { provider, modelId });
    if (resp.success !== true) {
      throw new Error(`set_model(${provider}/${modelId}) failed: ${JSON.stringify(resp)}`);
    }
    return resp;
  }

  public async getState(): Promise<Record<string, unknown>> {
    const resp = await this.sendCommand("get_state");
    if (resp.success !== true) {
      throw new Error(`get_state failed: ${JSON.stringify(resp)}`);
    }
    return (resp.data ?? {}) as Record<string, unknown>;
  }

  public async getEntries(): Promise<{
    entries: Record<string, unknown>[];
    leafId: string | null;
  }> {
    const resp = await this.sendCommand("get_entries");
    if (resp.success !== true) {
      throw new Error(`get_entries failed: ${JSON.stringify(resp)}`);
    }
    const data = (resp.data ?? {}) as Record<string, unknown>;
    return {
      entries: Array.isArray(data.entries)
        ? (data.entries as Record<string, unknown>[])
        : [],
      leafId: typeof data.leafId === "string" ? data.leafId : null,
    };
  }

  public async getTree(): Promise<Record<string, unknown>> {
    const resp = await this.sendCommand("get_tree");
    if (resp.success !== true) {
      throw new Error(`get_tree failed: ${JSON.stringify(resp)}`);
    }
    return (resp.data ?? {}) as Record<string, unknown>;
  }

  public async navigateTree(
    entryId: string,
    summarize = false
  ): Promise<Record<string, unknown>> {
    const resp = await this.sendCommand("navigate_tree", {
      entryId,
      summarize,
    });
    if (resp.success !== true) {
      throw new Error(`navigate_tree(${entryId}) failed: ${JSON.stringify(resp)}`);
    }
    return (resp.data ?? {}) as Record<string, unknown>;
  }

  public async branch(entryId: string): Promise<Record<string, unknown>> {
    const resp = await this.sendCommand("branch", { entryId });
    if (resp.success !== true) {
      throw new Error(`branch(${entryId}) failed: ${JSON.stringify(resp)}`);
    }
    return (resp.data ?? {}) as Record<string, unknown>;
  }

  public async compact(customInstructions?: string): Promise<RpcEvent> {
    return this.sendCommand("compact", {
      ...(customInstructions ? { customInstructions } : {}),
    });
  }

  public async setAutoRetry(enabled: boolean): Promise<RpcEvent> {
    const resp = await this.sendCommand("set_auto_retry", { enabled });
    if (resp.success !== true) {
      throw new Error(`set_auto_retry(${enabled}) failed: ${JSON.stringify(resp)}`);
    }
    return resp;
  }

  public getSessionJsonlPaths(): string[] {
    const results: string[] = [];
    const walk = (dir: string) => {
      if (!fs.existsSync(dir)) return;
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walk(full);
        else if (entry.isFile() && entry.name.endsWith(".jsonl")) results.push(full);
      }
    };
    walk(this.sessionDir);
    return results.sort();
  }

  public readSessionJsonlEntries(sessionFile?: string): Record<string, unknown>[] {
    const target = sessionFile ?? this.getSessionJsonlPaths()[0];
    if (!target || !fs.existsSync(target)) return [];
    const text = fs.readFileSync(target, "utf-8");
    const entries: Record<string, unknown>[] = [];
    for (const line of text.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      entries.push(JSON.parse(trimmed) as Record<string, unknown>);
    }
    return entries;
  }

  public async restartWithResume(opts?: {
    sessionFile?: string;
    omitModel?: boolean;
    model?: string;
    compaction?: CompactionConfigOptions;
    moltEnvConfig?: Record<string, unknown>;
  }): Promise<OmpRpcSession> {
    const state = await this.getState();
    const sessionFile =
      opts?.sessionFile ??
      (typeof state.sessionFile === "string"
        ? state.sessionFile
        : this.getSessionJsonlPaths()[0]);
    if (!sessionFile) {
      throw new Error("No session JSONL file found for --resume");
    }

    await this.close();

    return OmpRpcSession.start({
      ...this.options,
      existingTmpDir: this.tmpDir,
      resumeSessionFile: sessionFile,
      omitModel: opts?.omitModel ?? true,
      model: opts?.model ?? this.options.model,
      compaction: opts?.compaction ?? this.options.compaction,
      moltEnvConfig: opts?.moltEnvConfig ?? this.options.moltEnvConfig,
    });
  }

  public async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    for (const [id, p] of this.pending.entries()) {
      clearTimeout(p.timer);
      p.reject(new Error("OmpRpcSession closed"));
      this.pending.delete(id);
    }
    if (this.proc) {
      try {
        this.proc.stdin.end();
      } catch {
        // ignore
      }
      const exited = await Promise.race([
        this.proc.exited.then(() => true),
        Bun.sleep(1500).then(() => false),
      ]);
      if (!exited) {
        try {
          this.proc.kill("SIGTERM");
        } catch {
          // ignore
        }
        await Promise.race([this.proc.exited, Bun.sleep(1500)]);
      }
      this.proc = null;
    }
  }

  public async cleanup(): Promise<void> {
    await this.close();
    const resolvedTmp = path.resolve(this.tmpDir);
    const resolvedOsTmp = path.resolve(os.tmpdir());
    if (resolvedTmp.startsWith(resolvedOsTmp + path.sep)) {
      fs.rmSync(resolvedTmp, { recursive: true, force: true });
    }
  }
}

/**
 * Tiny valid 1x1 PNG (67 bytes) for multimodal / vision-guard / image-export E2E tests.
 */
export const TINY_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

export function makeTinyPngImage(): RpcImageInput {
  return {
    type: "image",
    data: TINY_PNG_BASE64,
    mimeType: "image/png",
  };
}
