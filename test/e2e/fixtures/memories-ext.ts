// E2E test fixture extension: appends a dynamic `<memories>` block to `event.systemPrompt`
// in `before_agent_start`. Loaded BEFORE `molt` in Test #1 to prove `STATIC_MOLT_DOCTRINE`
// is inserted BEFORE `<memories>` and receives Anthropic's system `cache_control` breakpoint.

export default function (pi: any) {
  let turnCounter = 0;

  pi.on("before_agent_start", (event: any) => {
    turnCounter++;
    const sp = Array.isArray(event.systemPrompt)
      ? [...event.systemPrompt]
      : typeof event.systemPrompt === "string"
        ? [event.systemPrompt]
        : [];
    const filtered = sp.filter((s: unknown) => typeof s !== "string" || !s.startsWith("<memories>"));
    filtered.push(`<memories>\nDynamic volatile memory entry #${turnCounter}\n</memories>`);
    return { systemPrompt: filtered };
  });
}
