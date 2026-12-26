import { randomUUID } from "node:crypto"
import { createConnection } from "node:net"
import { z } from "zod"

// One connection per call keeps concurrent child sessions independent.
function send(session, method, args, context = {}) {
  return new Promise((resolve, reject) => {
    const socket = createConnection(process.env.OTB_SOCKET)
    let data = ""
    socket.setEncoding("utf8")
    socket.on("error", reject)
    socket.on("data", (chunk) => {
      data += chunk
    })
    socket.on("end", () => resolve(data))
    socket.write(JSON.stringify({ session, method, args, context }) + "\n")
  })
}

const text = z.string()
const names = z.array(text)
const revision = z.number().int().positive().describe("Current revision returned by research_draft or research_edit.")
const responses = z.record(
  text,
  z.object({
    action: z.enum(["text", "narrow", "contest", "experiment"]),
    explanation: text.trim().min(1).optional(),
    ex: text.trim().min(1).optional().describe("Legacy alias for explanation."),
    receipt: text.optional(),
  }).nullable(),
).optional()
const paper = text.describe("Use an indexed paper ID or its citation. A bare DOI also works.")
const page = {
  paper_id: paper,
  section: z.number().int().positive().optional().describe("Section number from search or contents."),
  offset: z.number().int().nonnegative().optional(),
  part: z.enum(["text", "tables", "references"]).optional(),
}
const edits = z.array(z.object({
  old: text,
  new: text,
  line: z.number().int().positive().optional(),
  end_line: z.number().int().positive().optional(),
})).describe("Apply in order. Copy a unique raw substring into old. It takes priority over line hints. Only for repeated text, give line and optional end_line (1-based inclusive) and copy the whole lines.")
const document = {
  manuscript_markdown: text.describe(
    "Full Markdown report. Use citation from search or info ([arxiv:ID], [doi:ID] or [repec:ID]). Paste each insert from research_evidence IN PLACE OF the number, e.g. A = [[r123:baseline]] vs B = [[r456:adjusted]]. Each expands to the signed value and citation. Put units in the column heading or before the insert. Never append % or pp to an insert. Keep the population, split and metric explicit. Never group tags. Figures: ![label](r123/figure.svg).",
  ).optional(),
  revision: revision.optional(),
  edits: edits.optional(),
  sources: names.optional().describe("Published note names only. Omit for papers and experiments cited inline."),
}
const tools = {
  output: [
    "Continue an oversized result in this session. Pass its next object here. Join fragments in order, since a number may span pages. Do not repeat the original action.",
    { output_id: text, page: z.number().int().positive() },
  ],
  search: [
    "Search the English paper index using English keywords.",
    { query: text, k: z.number().int().positive().optional(), paper_id: text.optional() },
  ],
  info: ["Get paper metadata.", { paper_id: paper }],
  contents: ["List section IDs and headings for a paper.", { paper_id: paper }],
  read: [
    "Read a paper using paper_id. Sections start at 1. To continue pass the returned next object as arguments.",
    { ...page, paper_id: paper.optional(), next: z.object(page).optional() },
  ],
  experiment: [
    `Run deterministic CPU Python. Numerical library threads are configured via OMP_NUM_THREADS. Read os.environ['OTB_DATA']. ${process.env.OTB_DATA_DESCRIPTION}
Each experiment has fresh paths. Use os.environ['TMPDIR'], never /tmp. Python already provides report and artifacts. Do not import or overwrite them.
For more than 32 metrics pass next to research_evidence or filter by receipt and metric.
Pass inputs=["prior"] to read prior values in inputs.json or exported files via artifacts["prior"] or artifacts["prior"]["rows.csv"].
Only export for reuse. Use report(metrics, table=df) or report(metrics, tables={"rows": df, "groups": groups}).
For manual CSV, JSON or Parquet exports write named files in os.environ["OTB_OUTPUT_DIR"] before report(metrics).
For one manual file write os.environ["OTB_OUTPUT_FILE"] and call report(metrics, export="csv") inside Python (also json or parquet). Never pass export as a tool argument.`,
    {
      name: text.describe("Unique project-wide result name. Prefix it with your research topic to avoid collisions with other investigators."),
      script: text.describe(
        'Call report({"accuracy": 0.72}) once with a metrics dict. Include at least one finite numeric metric. Text and list labels are returned separately. Nested groups yield dotted keys such as test.auc. Optional table=df accepts a DataFrame. Use plot=["accuracy"] to draw a figure. For exploration, print plain text without report to get a log without publishing evidence.',
      ),
      inputs: names.optional().describe("List prior publications to read by name. Leave empty for OTB_DATA alone."),
      ...(process.env.OTB_PREDICTION_DESCRIPTION && {
        predict: text.optional().describe(process.env.OTB_PREDICTION_DESCRIPTION),
      }),
    },
  ],
  publish: [
    "Publish a named research note.",
    { name: text, content: text, inputs: names.optional() },
  ],
  share: [
    "Lead grants current and future delegates access to named published artifacts.",
    { names },
  ],
  artifact: ["List published results. Supply a name or receipt to read one. OTB_DATA is provided directly in experiments, not an artifact." +
    " Read another member's experiment here to use it as input. Use source=true for the signed script and file list.",
    { name: text.optional(), source: z.boolean().optional(), citations: z.boolean().optional().describe("Return exact copyable numeric citations for this experiment.") }],
  inspect_figure: ["Inspect a signed figure.", { receipt: text }],
  evidence: [
    "Find signed results. Filter by exact receipt ID or metric key, search keywords across results and slices, or paste multiple [[receipt:metric]] references into query. Copy insert in place of a number. Pass next for more.",
    { query: text.optional(), receipt: text.optional(), metric: text.optional(), offset: z.number().int().nonnegative().optional() },
  ],
  ledger: [
    "Look up verified measurements.",
    { target_id: text, aspect: text.optional() },
  ],
  register_evidence: [
    "Optionally annotate a signed metric in the shared ledger. Use a receipt and metric key from the experiment result.",
    {
      target_id: text,
      aspect: text,
      receipt: text,
      metric: text,
      slice: text.optional(),
    },
  ],
  invalidate: [
    "Lead marks an artifact and dependent work obsolete.",
    { name: text, reason: text },
  ],
  draft: [
    "Lead only. Read metadata, raw lines by line with count or inclusive end_line, or find a literal substring. Follow next for more. Use issue for its review request and saved reply.",
    {
      line: z.number().int().positive().optional(),
      count: z.number().int().positive().optional(),
      end_line: z.number().int().positive().optional(),
      revision: revision.optional(),
      issue: text.optional(),
      find: text.optional(),
    },
  ],
  edit: [
    "Lead only. Save edits or individual review responses by ID, without reviewing or submitting. Use the returned revision for the next call. Submission checks every response.",
    { revision, edits: edits.optional(), responses },
  ],
  review: [
    "Send manuscript_markdown alone or revision with optional edits for independent review. After the first review, revise and submit or request one final check of the existing issues. Reply to core and claim IDs. Support, narrow or withdraw disputed extra claims. Suggestions are optional. Cite only completed experiments. Logs from failed runs cannot support results.",
    document,
  ],
  submit: [
    'After review, use {"revision":3,"responses":{"R1":{"action":"text","explanation":"Clarified §2."}}}. Use the current revision even for reply-only changes. Send changed replies by ID or null to remove. Full manuscript_markdown excludes revision and edits and resets replies. For experiment replies set receipt to a post-review ID and cite its measurement in the body.',
    { ...document, responses },
  ],
}

const turns = new Map()
const calls = new WeakMap()
const generation = JSON.parse(process.env.OTB_GENERATION || "{}")

export default async () => ({
  tool: Object.fromEntries(
    Object.entries(tools).map(([name, [description, args]]) => [
      "research_" + name,
      {
        description,
        args,
        execute: (input, ctx) => send(ctx.sessionID, name, input,
          calls.get(input) ?? { call: ctx.callID, turn_id: turns.get(ctx.sessionID) }),
      },
    ]),
  ),
  "chat.params": async (_, params) => {
    const { temperature, top_p, top_k, max_tokens, ...other } = generation
    if (temperature !== undefined) params.temperature = temperature
    if (top_p !== undefined) params.topP = top_p
    if (top_k !== undefined) params.topK = top_k
    if (max_tokens !== undefined) params.maxOutputTokens = max_tokens
    Object.assign(params.options, other)
  },
  "chat.headers": async ({ sessionID, agent, model }, { headers }) => {
    const turn_id = randomUUID()
    if (agent !== "compaction") turns.set(sessionID, turn_id)
    const { depth } = JSON.parse(await send(sessionID, "turn", { agent, model: model.id, turn_id }))
    if (!process.env.OTB_RUN) return
    headers["X-OTB-Run"] = process.env.OTB_RUN
    headers["X-OTB-Session"] = sessionID
    headers["X-OTB-Role"] = encodeURIComponent(agent)
    headers["X-OTB-Turn"] = turn_id
    headers["X-OTB-Depth"] = String(depth)
  },
  "tool.execute.before": async ({ tool, sessionID, callID }, { args }) => {
    const context = { call: callID, turn_id: turns.get(sessionID) }
    if (tool.startsWith("research_")) calls.set(args, context)
    if (tool === "task") {
      if (process.env.OTB_COLLABORATION === "single") throw new Error("Delegation disabled")
      const reply = JSON.parse(await send(sessionID, "task_start", { resume: Boolean(args.task_id), task_id: args.task_id, description: args.description }, context))
      if (reply?.tool_error) throw new Error(reply.tool_error)
    }
  },
  "tool.execute.after": async ({ tool, sessionID, callID }, result) => {
    if (tool !== "task") return
    const output = result.output ?? ""
    // Bound the combined handoff and keep signed numbers in their original precision.
    result.output = await send(sessionID, "task_end", {
      task_id: result.metadata?.sessionId ?? output.match(/(?:task_id:\s*|<task id=")(ses_\w+)/)?.[1],
      output,
    }, { call: callID, turn_id: turns.get(sessionID) })
  },
  event: async ({ event }) => {
    if (event.type !== "message.part.updated") return
    const part = event.properties.part
    if (part.type === "step-finish") await send(part.sessionID, "finish", part)
  },
})
