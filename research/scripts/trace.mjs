// Loopback observer for OpenAI-compatible SSE traffic. Keep prompts and credentials out of logs.
import { createServer, request } from "node:http"
import { createHash, randomUUID } from "node:crypto"
import { createWriteStream } from "node:fs"
import { StringDecoder } from "node:string_decoder"

const [port, upstream, file] = process.argv.slice(2)
const log = createWriteStream(file, { flags: "a", mode: 0o600 })
const bodyFile = process.env.OTB_RECORD_BODIES
const bodyLog = bodyFile ? createWriteStream(bodyFile, { flags: "a", mode: 0o600 }) : null
const endpoint = new URL(upstream)
const BLOCK_CHARS = 512

function decodeHeader(value) {
  if (value === undefined) return undefined
  try { return decodeURIComponent(value) } catch { return value }
}

function hash16(text) {
  return createHash("sha256").update(text).digest("hex").slice(0, 16)
}

function fingerprint(body) {
  const meta = {}
  const parts = []
  if (Array.isArray(body.tools) && body.tools.length) {
    const toolsText = JSON.stringify(body.tools)
    meta.tools_hash = hash16(toolsText)
    parts.push(toolsText)
  }
  if (Array.isArray(body.messages) && body.messages.length) {
    meta.msg_hashes = body.messages.map((m) => {
      const text = JSON.stringify(m)
      parts.push(text)
      return { role: m?.role, chars: text.length, sha256: hash16(text) }
    })
    const sys = meta.msg_hashes.find((m) => m.role === "system")
    if (sys) meta.system_hash = sys.sha256
    const joined = parts.join("\n")
    const blocks = []
    for (let i = 0; i < joined.length; i += BLOCK_CHARS) {
      blocks.push(hash16(joined.slice(i, i + BLOCK_CHARS)))
    }
    meta.block_hashes = blocks
    meta.prompt_chars = joined.length
  }
  return meta
}

const server = createServer((req, res) => {
  const path = req.url.split("?")[0]
  if (req.method === "GET" && /\/(?:models|health)\/?$/.test(path)) {
    const probe = request(endpoint, {
      path: req.url, headers: { ...req.headers, host: endpoint.host },
    }, response => {
      res.writeHead(response.statusCode, response.headers)
      response.on("error", () => res.destroy())
      response.pipe(res)
    })
    probe.on("error", () => res.writeHead(502).end())
    probe.end()
    return
  }
  if (!/\/chat\/completions\/?$/.test(path) || req.method !== "POST") {
    res.writeHead(404).end()
    return
  }
  const start = performance.now()
  const h = req.headers
  const id = h["x-request-id"] || randomUUID()
  const row = {
    started_ms: Date.now(), request_id: id, attempt_id: randomUUID(), turn_id: h["x-otb-turn"], run: h["x-otb-run"],
    session: decodeHeader(h["x-otb-session"]), member: decodeHeader(h["x-otb-member"]), role: decodeHeader(h["x-otb-role"]),
    depth: h["x-otb-depth"] === undefined ? undefined : Number(h["x-otb-depth"]),
  }
  const reqChunks = []
  let parsedBody = null
  req.on("data", chunk => reqChunks.push(chunk))
  req.on("end", () => {
    if (!reqChunks.length) return
    try {
      const body = JSON.parse(Buffer.concat(reqChunks).toString("utf8"))
      if (body && typeof body === "object") {
        Object.assign(row, fingerprint(body))
        if (bodyLog) parsedBody = body
      }
    } catch {
      // Malformed JSON request bodies are forwarded verbatim to upstream.
    }
  })
  const elapsed = () => (performance.now() - start) / 1000
  let last, pending = ""
  const decoder = new StringDecoder()
  function observe(line) {
    if (!line.startsWith("data:")) return
    const raw = line.slice(5).trim()
    if (raw === "[DONE]") { row.done = true; return }
    let part
    try { part = JSON.parse(raw) } catch { row.parse_error = true; return }
    row.response_id ??= part.id
    if (part.usage) row.usage = part.usage
    if (part.error) row.stream_error = true
    for (const { delta, finish_reason } of part.choices || []) {
      if (finish_reason) row.finish = finish_reason
      if (delta?.content || delta?.reasoning_content || delta?.reasoning || delta?.tool_calls?.some(
        c => c.function?.name || c.function?.arguments
      )) {
        last = elapsed()
        row.ttft_s ??= last
      }
    }
  }
  function upstreamError(error) {
    if (res.destroyed) return
    row.upstream_error = error.code || "stream_failed"
    if (res.headersSent) res.destroy()
    else {
      row.status = 502
      res.writeHead(502).end()
    }
  }
  const out = request(endpoint, {
    method: "POST", path: req.url,
    headers: { ...h, host: endpoint.host, "accept-encoding": "identity", "x-request-id": id },
  }, response => {
    row.status = response.statusCode
    res.writeHead(row.status, response.headers)
    response.on("data", chunk => {
      const lines = (pending + decoder.write(chunk)).split("\n")
      pending = lines.pop()
      for (const line of lines) observe(line)
    })
    response.on("end", () => observe(pending + decoder.end()))
    response.on("error", upstreamError)
    response.pipe(res)
  })
  out.on("error", upstreamError)
  res.on("close", () => {
    if (!res.writableFinished && !row.upstream_error) { row.cancelled = true; out.destroy() }
    row.elapsed_s = elapsed()
    const n = row.usage?.completion_tokens
    // A streamed tool call can contain multiple tokens per event.
    if (n > 1 && last > row.ttft_s) row.tpot_estimate_s = (last - row.ttft_s) / (n - 1)
    log.write(JSON.stringify(row) + "\n")
    if (bodyLog && parsedBody) {
      bodyLog.write(JSON.stringify({
        attempt_id: row.attempt_id, request_id: row.request_id, turn_id: row.turn_id,
        run: row.run, session: row.session, member: row.member, role: row.role, depth: row.depth,
        started_ms: row.started_ms, elapsed_s: row.elapsed_s, done: row.done, status: row.status,
        cancelled: row.cancelled, finish: row.finish, usage: row.usage,
        model: parsedBody.model, messages: parsedBody.messages, tools: parsedBody.tools,
        response_format: parsedBody.response_format,
        generation: Object.fromEntries([
          "tool_choice", "parallel_tool_calls", "chat_template_kwargs", "reasoning_effort",
          "temperature", "top_p", "top_k", "min_p", "seed", "stop", "repetition_penalty",
          "frequency_penalty", "presence_penalty", "max_tokens", "max_completion_tokens",
        ].filter(k => Object.hasOwn(parsedBody, k)).map(k => [k, parsedBody[k]])),
      }) + "\n")
    }
  })
  req.pipe(out)
})
server.listen(Number(port), "127.0.0.1", () => console.log(server.address().port))
process.on("SIGTERM", () => {
  server.close(() => {
    log.end()
    bodyLog?.end()
  })
  server.closeIdleConnections?.()
})
