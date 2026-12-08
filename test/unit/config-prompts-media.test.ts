import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  DEFAULT_CONFIG,
  computeEffectiveThresholds,
  findConfigPath,
  loadConfig,
  mergeConfigForModel,
} from "../../src/config.ts";
import {
  MAX_MEDIA_REFS,
  embedMediaRefsInSummary,
  extractFoldedImages,
  extractMediaRefsFromMessages,
  extractPersistentRefsFromText,
  isEphemeralSignedUrl,
  mergeMediaRefs,
  mimeToSafeExtension,
} from "../../src/media.ts";
import {
  DEFAULT_COMPRESS_PHILOSOPHY,
  STATIC_MOLT_DOCTRINE,
  injectStaticDoctrine,
  resolvePrompts,
} from "../../src/prompts.ts";
import {
  buildContentBreakdown,
  estimateMessageTokens,
  estimateTextTokens,
  formatOccurredRange,
  formatTokens,
} from "../../src/tokens.ts";

describe("config, prompts, tokens, media", () => {
  test("DEFAULT_CONFIG aligns with 150k / 100k / 85% / 95% / 45% and safe defaults", () => {
    expect(DEFAULT_CONFIG.nudgeGrowthTokens).toBe(150_000);
    expect(DEFAULT_CONFIG.minPressureBenefitTokens).toBe(100_000);
    expect(DEFAULT_CONFIG.maxContextLimitPct).toBe(0.85);
    expect(DEFAULT_CONFIG.emergencyThresholdPct).toBe(0.95);
    expect(DEFAULT_CONFIG.minContextLimitPct).toBe(0.45);
    expect(DEFAULT_CONFIG.requireNudge).toBe(false);
    expect(DEFAULT_CONFIG.requireRecommendation).toBe(false);
    expect(DEFAULT_CONFIG.protectedLatestTools).toEqual([
      "todo_write",
      "todowrite",
    ]);
    expect(DEFAULT_CONFIG.neverPreserveRecentTools).toEqual([
      "read",
      "bash",
      "decompress",
      "search_folded",
      "molt_status",
    ]);
    expect(DEFAULT_CONFIG.prompts.compressPhilosophy).toBe(
      DEFAULT_COMPRESS_PHILOSOPHY
    );
  });

  test("computeEffectiveThresholds clamps small windows and backlogDrainThreshold", () => {
    const t200 = computeEffectiveThresholds(DEFAULT_CONFIG, 200_000);
    expect(t200.effectiveT1Threshold).toBe(130_000); // min(150k, 0.65*200k=130k)
    expect(t200.growthFloor).toBe(Math.round(0.45 * 130_000));
    expect(t200.effectiveMinPressureBenefit).toBe(80_000); // min(100k, 0.40*200k=80k)
    expect(t200.backlogDrainThreshold).toBe(140_000); // min(260k, 0.70*200k=140k)

    const t400 = computeEffectiveThresholds(DEFAULT_CONFIG, 400_000);
    expect(t400.effectiveT1Threshold).toBe(150_000);
    expect(t400.growthFloor).toBe(67_500);
    expect(t400.effectiveMinPressureBenefit).toBe(100_000);
    expect(t400.backlogDrainThreshold).toBe(280_000); // min(300k, 0.70*400k=280k)

    const autoCfg = mergeConfigForModel({ nudgeGrowthTokens: "auto" });
    const tAuto = computeEffectiveThresholds(autoCfg, 128_000);
    expect(tAuto.effectiveT1Threshold).toBe(Math.round(0.45 * 128_000));
    expect(tAuto.effectivePreserveRecentTokens).toBe(12_000);

    const tSmall = computeEffectiveThresholds(DEFAULT_CONFIG, 32_000);
    expect(tSmall.effectiveT1Threshold).toBe(Math.round(0.65 * 32_000));
    expect(tSmall.effectiveMinPressureBenefit).toBe(Math.round(0.4 * 32_000));
    expect(tSmall.effectivePreserveRecentTokens).toBe(Math.round(0.15 * 32_000));
  });

  test("3-tier config merge: global -> providers.<p> -> models.<m> with unrestricted prompts override", () => {
    const raw = {
      nudgeGrowthTokens: 120_000,
      maxContextLimitPct: 0.82,
      prompts: {
        compressPhilosophy: "Global philosophy",
        tier1Rules: "Global T1",
      },
      providers: {
        anthropic: {
          nudgeGrowthTokens: 90_000,
          prompts: {
            tier1Rules: "Anthropic T1",
          },
        },
      },
      models: {
        "claude-sonnet": {
          maxContextLimitPct: 0.88,
          prompts: {
            tier2DistillRules: "Sonnet T2",
          },
        },
      },
    };

    const merged = mergeConfigForModel(raw, {
      provider: "anthropic",
      id: "claude-sonnet",
    });

    expect(merged.nudgeGrowthTokens).toBe(90_000);
    expect(merged.maxContextLimitPct).toBe(0.88);
    expect(merged.prompts.compressPhilosophy).toBe("Global philosophy");
    expect(merged.prompts.tier1Rules).toBe("Anthropic T1");
    expect(merged.prompts.tier2DistillRules).toBe("Sonnet T2");
    expect(merged.prompts.tier3CondenseRules).toBe(
      DEFAULT_CONFIG.prompts.tier3CondenseRules
    );
  });

  test("config file precedence: MOLT_CONFIG > <cwd>/.molt.json > $XDG_CONFIG_HOME/molt/config.json", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "molt-cfg-test-"));
    try {
      const xdgDir = path.join(tmp, "xdg", "molt");
      const cwdDir = path.join(tmp, "proj");
      fs.mkdirSync(xdgDir, { recursive: true });
      fs.mkdirSync(cwdDir, { recursive: true });

      const xdgFile = path.join(xdgDir, "config.json");
      const cwdFile = path.join(cwdDir, ".molt.json");
      const envFile = path.join(tmp, "override.json");

      fs.writeFileSync(xdgFile, JSON.stringify({ nudgeGrowthTokens: 50_000 }));
      expect(
        findConfigPath(cwdDir, { XDG_CONFIG_HOME: path.join(tmp, "xdg") })
      ).toBe(xdgFile);

      fs.writeFileSync(cwdFile, JSON.stringify({ nudgeGrowthTokens: 60_000 }));
      expect(
        findConfigPath(cwdDir, { XDG_CONFIG_HOME: path.join(tmp, "xdg") })
      ).toBe(cwdFile);

      fs.writeFileSync(envFile, JSON.stringify({ nudgeGrowthTokens: 70_000 }));
      const loaded = loadConfig({
        cwd: cwdDir,
        env: {
          MOLT_CONFIG: envFile,
          XDG_CONFIG_HOME: path.join(tmp, "xdg"),
        },
      });
      expect(loaded.configPath).toBe(envFile);
      expect(loaded.config.nudgeGrowthTokens).toBe(70_000);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("injectStaticDoctrine inserts immediately BEFORE <memories>/<project-context> and is idempotent", () => {
    const withMemories = [
      "Base system prompt",
      "<project-context>repo info</project-context>",
      "<memories>dynamic memory</memories>",
    ];
    const injected = injectStaticDoctrine(withMemories);
    expect(injected).not.toBeNull();
    expect(injected![0]).toBe("Base system prompt");
    expect(injected![1]).toBe(STATIC_MOLT_DOCTRINE);
    expect(injected![2]).toBe("<project-context>repo info</project-context>");
    expect(injected![3]).toBe("<memories>dynamic memory</memories>");

    // Idempotent second call returns null
    expect(injectStaticDoctrine(injected!)).toBeNull();

    // Volatile at index 0 -> insert at index 0
    const volatileFirst = ["<memories>m</memories>"];
    const res0 = injectStaticDoctrine(volatileFirst);
    expect(res0).toEqual([STATIC_MOLT_DOCTRINE, "<memories>m</memories>"]);

    // No volatile blocks -> append at tail
    const staticOnly = ["Base A", "Base B"];
    const resTail = injectStaticDoctrine(staticOnly);
    expect(resTail).toEqual(["Base A", "Base B", STATIC_MOLT_DOCTRINE]);

    expect(resolvePrompts({ tier3CondenseRules: "Custom T3" }).tier3CondenseRules).toBe(
      "Custom T3"
    );
  });

  test("tokens.ts estimates CJK vs ASCII accurately and computes breakdown", () => {
    const asciiTok = estimateTextTokens("a".repeat(400));
    expect(asciiTok).toBe(100);
    const cjkTok = estimateTextTokens("中".repeat(100));
    expect(cjkTok).toBe(120);

    const breakdown = buildContentBreakdown([
      { role: "toolResult", content: [{ type: "text", text: "x".repeat(4000) }] },
      {
        role: "assistant",
        content: [{ type: "text", text: "```ts\nconst a = 1;\n```\nHello world" }],
      },
      {
        role: "user",
        synthetic: true,
        content: [{ type: "text", text: "[Folded Context b1] summary text" }],
      },
    ]);
    expect(breakdown.toolTokens).toBeGreaterThan(900);
    expect(breakdown.codeTokens).toBeGreaterThan(0);
    expect(breakdown.summaryTokens).toBeGreaterThan(0);
    expect(breakdown.toolPct + breakdown.codePct + breakdown.textPct).toBe(100);
    expect(formatTokens(142_100)).toBe("142.1K");
    expect(formatTokens(700)).toBe("0.7K");
    expect(formatOccurredRange(Date.UTC(2026, 11, 8, 8, 10), Date.UTC(2026, 11, 8, 8, 22))).toBe(
      "2026-12-08 08:10–08:22"
    );
    expect(
      estimateMessageTokens({
        role: "user",
        content: [{ type: "image", mimeType: "image/png", data: "AAAA" }],
      })
    ).toBeGreaterThanOrEqual(256);
  });

  test("media.ts filters ephemeral signed URLs, caps at 32, whitelists MIME extensions, and inherits MEDIA REFS", () => {
    expect(
      isEphemeralSignedUrl(
        "https://bucket.s3.amazonaws.com/a.png?X-Amz-Signature=deadbeef&X-Amz-Expires=300"
      )
    ).toBe(true);
    expect(
      isEphemeralSignedUrl("https://cdn.example.com/file.pdf?token=secret123")
    ).toBe(true);
    expect(
      isEphemeralSignedUrl("https://cdn.example.com/file.pdf?sig=abc")
    ).toBe(true);
    expect(
      isEphemeralSignedUrl("https://docs.example.com/guide?version=2")
    ).toBe(false);

    const refs = extractPersistentRefsFromText(
      [
        "See https://docs.example.com/spec.md and file-abc123456789.",
        "Ignore https://s3.example.com/tmp.png?X-Amz-Signature=123&Expires=999",
        "Keep s3://my-bucket/dataset.parquet and duplicate https://docs.example.com/spec.md",
      ].join("\n")
    );
    expect(refs).toEqual([
      "https://docs.example.com/spec.md",
      "s3://my-bucket/dataset.parquet",
      "file-abc123456789",
    ]);

    // Cap at 32
    const manyUrls = Array.from(
      { length: 50 },
      (_, i) => `https://example.com/item-${i}`
    ).join(" ");
    expect(extractPersistentRefsFromText(manyUrls).length).toBe(MAX_MEDIA_REFS);

    // MIME whitelist blocks path injection
    expect(mimeToSafeExtension("image/png")).toBe(".png");
    expect(mimeToSafeExtension("image/jpeg; charset=utf-8")).toBe(".jpg");
    expect(mimeToSafeExtension("image/../../etc/passwd")).toBe(".bin");

    // Union inheritance + embedding
    const merged = mergeMediaRefs(
      ["https://a.example/1", "https://b.example/2"],
      ["https://b.example/2", "file-zzzzzzzz99"]
    );
    expect(merged).toEqual([
      "https://a.example/1",
      "https://b.example/2",
      "file-zzzzzzzz99",
    ]);

    const imgs = extractFoldedImages([
      {
        entryId: "e1",
        ref: "m0003",
        message: {
          role: "user",
          content: [
            { type: "text", text: "screenshot" },
            { type: "image", mimeType: "image/png", data: "iVBORw0=" },
          ],
        },
      },
    ]);
    expect(imgs).toEqual([
      { entryId: "e1", ref: "m0003", blockIndex: 1, mimeType: "image/png" },
    ]);

    const embedded = embedMediaRefsInSummary("Summary body.", merged, imgs);
    expect(embedded).toContain("MEDIA REFS:");
    expect(embedded).toContain("https://a.example/1");
    expect(embedded).toContain("image:m0003#1(image/png)");

    const msgRefs = extractMediaRefsFromMessages([
      { role: "user", content: "Check gs://bucket/report.csv" },
    ]);
    expect(msgRefs).toEqual(["gs://bucket/report.csv"]);
  });
});
