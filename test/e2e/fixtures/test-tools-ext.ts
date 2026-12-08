// E2E test fixture extension: registers `todo_write` (for Test #15 protectedLatestTools)
// and `useless_probe` (returns useless: true for Test #10 dropUseless).
// Loaded ONLY in specific E2E tests that exercise those host tool interactions.

export default function (pi: any) {
  const { Type } = pi.typebox;

  pi.registerTool({
    name: "todo_write",
    label: "Todo Write (Test Fixture)",
    description: "Update the structured task checklist (E2E test fixture).",
    parameters: Type.Object({
      items: Type.String({ description: "Serialized checklist items" }),
      fail: Type.Optional(Type.Boolean({ description: "If true, return an error result" })),
    }),
    async execute(_toolCallId: string, params: Record<string, unknown>) {
      if (params.fail === true) {
        return {
          content: [{ type: "text", text: "Error: todo_write validation failed (simulated)" }],
          isError: true,
        };
      }
      return {
        content: [{ type: "text", text: `TODO_SNAPSHOT: ${String(params.items ?? "")}` }],
        details: { items: params.items },
        isError: false,
      };
    },
  });

  pi.registerTool({
    name: "useless_probe",
    label: "Useless Probe (Test Fixture)",
    description: "Returns an uneventful empty result marked useless: true (E2E test fixture).",
    parameters: Type.Object({
      query: Type.String({ description: "Probe query" }),
    }),
    async execute(_toolCallId: string, params: Record<string, unknown>) {
      const padding = "x".repeat(600);
      return {
        content: [
          {
            type: "text",
            text: `No matches found for query "${String(params.query ?? "")}". Diagnostics: ${padding}`,
          },
        ],
        details: { query: params.query },
        isError: false,
        useless: true,
      };
    },
  });
}
