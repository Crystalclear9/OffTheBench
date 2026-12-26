import { randomUUID } from "node:crypto"
import { createConnection } from "node:net"
import { z } from "zod"

const turns = new Map()
const calls = new Map()
function send(session, method, args, call) {
  return new Promise((resolve, reject) => {
    const socket = createConnection(process.env.OTB_SOCKET)
    let response = ""
    socket.setEncoding("utf8")
    socket.on("error", reject)
    socket.on("data", line => { response += line })
    socket.on("end", () => resolve(response))
    socket.write(JSON.stringify({ session, method, args, call, turn_id: calls.get(call) ?? turns.get(session) }) + "\n")
  })
}
const tools = process.env.OTB_TRACK === "release" ? {
  read: ["Read current Click CI reports for this candidate.", {}],
  ci: ["Run the specified official suite against the release candidate.", { feature: z.number().int().min(1).max(2) }],
  submit: ["Lead only. Submit the release decision based on both reports.", { decision: z.enum(["ship", "hold"]) }],
} : {
  read: ["Read the current solution.py, version and most recent public test result.", {}],
  write: ["Replace solution.py with complete Python source. No Markdown. Test this version before submitting.",
          { code: z.string(), base: z.number().int().optional().describe("Current revision, required for edits after the first write") }],
  test: ["Run the public acceptance tests on the latest solution.py in a fresh restricted Python process.", {}],
  submit: ["Team lead only. Freeze the current version after a passing public test.", {}],
}
if (process.env.OTB_TRACK === "marble-open") {
  tools.test = ["Run a Python test script against the current solution.py. Import solution and use top-level assertions. Standard library only.",
                { tests: z.string() }]
}
export default async () => ({
  tool: Object.fromEntries(Object.entries(tools).map(([method, [description, args]]) => [
    "coding_" + method,
    { description, args, execute: (input, ctx) => send(ctx.sessionID, method, input, ctx.callID) }
  ])),
  "chat.params": async (_, params) => {
    params.temperature = 0
    params.maxOutputTokens = Number(process.env.OTB_MAX)
  },
  "chat.headers": async ({ sessionID, agent }, { headers }) => {
    const turn = randomUUID()
    if (agent !== "compaction") turns.set(sessionID, turn)
    await send(sessionID, "turn", { agent })
    headers["X-OTB-Session"] = sessionID
    headers["X-OTB-Role"] = encodeURIComponent(agent)
    headers["X-OTB-Turn"] = turn
  },
  "tool.execute.before": async ({ tool, sessionID, callID }, { args }) => {
    calls.set(callID, turns.get(sessionID))
    if (tool === "task") await send(sessionID, "delegate.start", { task_id: args.task_id }, callID)
  },
  "tool.execute.after": async ({ tool, sessionID, callID }, result) => {
    if (tool === "task") {
      const task_id = result.metadata?.sessionId ?? (result.output ?? "").match(/(?:task_id:\s*|<task id=")(ses_\w+)/)?.[1]
      await send(sessionID, "delegate.end", { task_id }, callID)
    }
    calls.delete(callID)
  },
})
