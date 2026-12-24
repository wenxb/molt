# molt

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Native in-process incremental hierarchical context management extension for `omp` (`oh-my-pi` v19.4.8+).

`molt` brings model-driven 3-tier LSM-tree folding (`Tier 1 -> Tier 2 -> Tier 3`), byte-level Prompt Cache protection, online Cache Break-even admission, and a 4-section `/molt cache` attribution ledger directly inside `omp` with **zero runtime dependencies**, no MITM proxy, and no external SQLite database.

---

## Features

- **Zero-dependency native `omp` extension** (`dependencies: {}`): uses `pi.typebox`, `pi.appendEntry("molt", ...)`, and `omp`'s native session tree so `/rewind`, `/tree`, `/fork`, model switching, and `--resume` inherit fold state automatically.
- **Byte-level Prompt Cache protection**:
  - Static 8-line `<molt-instructions>` doctrine injected once immediately before `<memories>` / `<project-context>` (100% inside Anthropic's system `cache_control` breakpoint).
  - Inbound-Only idempotent `[mXXXX] ` anchor stamping (`assistant`, `bashExecution`, `pythonExecution`, `fileMention` remain 100% zero-byte untouched).
  - In-place `ZYt` Symbol-preserving Fold Block projection (`timestamp = block.createdAt`), automatically clearing `perCallContext` from Turn +2 onward.
  - Pure `compress` carrier pair elision (all historical folds) and transient tail `<molt-nudge>` (`perCallContext = true`, keeping Anthropic breakpoints anchored at `N-2`).
- **3-tier progressive distillation + online economics**:
  - Deterministic block aging (`survivedTurns >= 5` -> `old`).
  - Zero-extra-cache-break **T1 Piggyback Distillation** plus relaxed standalone high-tier / `escalationBand` (80%–85%) / `t1HarvestStall` / pressure (85%–95%) / emergency (>=95%) scheduling with per-tier refusal cooldowns.
  - Standalone-turn exact Break-even formula $n^* = \frac{rX + wT_{\text{tail}} + (q+w)\sigma}{r(S-\sigma)}$ with zero-safe pricing fallback.
- **4 LLM tools + `/molt` command suite**:
  - Tools: `compress` (batch T1/T2/T3 + atomic in-place `rewrite`), `decompress` (tiered expansion, `>10KB`/images exported to `0700`/`0600` temp files with LRU 32, forward unpruned `read` pointer), `search_folded` (regex with literal fallback), `molt_status`.
  - Commands: `/molt [status]`, `/molt cache [full]`, `/molt blocks`, `/molt drop <bN>`, `/molt undo <bN>`, `/molt toggle`.

---

## Installation & Usage

Load `molt` directly with `omp`:

```bash
omp -e /home/youngwen/Code/molt/src/index.ts
```

Or add `/home/youngwen/Code/molt/src/index.ts` to your `omp` extensions configuration.

---

## Configuration (3-Tier Cascading Merge)

`molt` loads the highest-priority existing JSON config file in order:

1. `$MOLT_CONFIG`
2. `<cwd>/.molt.json`
3. `$XDG_CONFIG_HOME/molt/config.json` (fallback `~/.config/molt/config.json`)

Settings merge across **three tiers**: `global -> providers.<provider> -> models.<modelId>` (including per-key overrides of the 4 prompt sections with zero risk-acknowledgment gates).

```json
{
  "enabled": true,
  "nudgeGrowthTokens": 150000,
  "minPressureBenefitTokens": 100000,
  "maxContextLimitPct": 0.85,
  "escalationBandStartPct": 0.80,
  "emergencyThresholdPct": 0.95,
  "minContextLimitPct": 0.45,
  "promotionThreshold": 5,
  "preserveRecentMessages": 4,
  "preserveRecentTokens": 12000,
  "protectedTools": [],
  "protectedLatestTools": ["todo_write", "todowrite"],
  "protectedUserPatterns": [],
  "neverPreserveRecentTools": ["read", "bash", "decompress", "search_folded", "molt_status"],
  "requireNudge": false,
  "requireRecommendation": false,
  "prompts": {
    "compressPhilosophy": "只压缩最老的、产出已被消化的区间。\n近期工作、可能还要看原文的内容、拿不准的区间一律不压。\n这不是溢出警告；没有合适的区间就什么都不做。"
  },
  "providers": {
    "anthropic": {
      "nudgeGrowthTokens": 150000
    }
  },
  "models": {
    "claude-sonnet-4-5": {
      "maxContextLimitPct": 0.85
    }
  }
}
```

- Setting `"nudgeGrowthTokens": "auto"` scales automatically with model context window (`0.45 * W`, clamped to `0.65 * W`).
- Small context windows automatically clamp `nudgeGrowthTokens <= 0.65 * W` and `minPressureBenefitTokens <= 0.40 * W`.

---

## `/molt` Commands & Cache Attribution Ledger

| Command | Description |
| :--- | :--- |
| `/molt` or `/molt status` | Show context composition (`tool \| code \| summaries \| text`), active blocks, and foldable ranges |
| `/molt cache [full]` | Print 4-section cache ledger: `GRAND LEDGER` (hit rate + 4-way miss attribution), `FOLD ECONOMICS` (per-fold $S, \sigma, T_{\text{repay}}, n^*$, `PAID BACK`), `ANOMALY LINE ITEMS`, and optional `full` turn-by-turn breakdown |
| `/molt blocks` | List active Tier 1/2/3 blocks, aging state (`young`/`old`), and revision counts |
| `/molt drop <bN>` | Unfold an active block back to original messages |
| `/molt undo <bN>` | Pop the latest `rewrite` revision on `<bN>` (multi-step revision stack) |
| `/molt toggle` | Enable or disable `molt` on the current session branch |

---

## Interoperability with `omp` Built-in Compaction & Pruning

- **Auto-compaction interception**: `molt` registers `session_before_compact` (which automatically disables `omp` background speculative/bridge compaction) and vetoes automatic compaction (`threshold` / `overflow` / `idle`) while allowing explicit user-initiated `/compact`. `molt` never calls `ctx.abort()` during compaction events.
- **`supersedeReads` & `dropUseless` native compatibility**: You can keep `compaction.supersedeReads: true` and `compaction.dropUseless: true` enabled safely:
  - `toolResult` alignment uses `tr:${toolCallId}:${timestamp}`, 100% immune to content replacement.
  - Watermark calibration compensates for System+Tools `overhead` when newly pruned entries appear.
  - `decompress` inspects `m.prunedAt !== undefined` and resolves the paired `read` path forward to point to the latest unpruned `mYYYY` (and its host block `bN`, if folded).
- **100% raw JSONL preservation option**: Note that in `omp`, dead-end compaction rescue (`#J()`) or request-body timeout `shake` (and custom `methodOrder` placing `"shake"` first) can still rewrite raw JSONL tool outputs outside `session_before_compact`. If you want guaranteed 100% untouched raw JSONL entries, set in your `omp` `config.yml`:

```yaml
compaction:
  enabled: false
  # Optional: also disable if you want zero stale-read / empty-output pruning in JSONL:
  # supersedeReads: false
  # dropUseless: false
```

---

## Development & Testing

```bash
bun install
bun run typecheck
bun run test:unit
bun run test:e2e
bun test
```
