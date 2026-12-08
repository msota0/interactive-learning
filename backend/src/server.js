// ════════════════════════════════════════════════════════════════════════════
// HTTP API for the LLM playground. Plain node:http with no framework.
//
//   GET  /api/health    → { ok, backend, loaded, stats, models, limits, queue }
//   POST /api/generate  → NDJSON stream of worker-style messages
//   POST /api/classify  → NDJSON stream
//   POST /api/preload   → NDJSON stream
//   POST /api/tokenize  → { results } (plain JSON, not queued)
//
// Streaming responses are newline-delimited JSON: one message per line, the same
// shapes frontend/src/llmWorker.js posts. Closing the connection cancels a
// generation in progress.
// ════════════════════════════════════════════════════════════════════════════

import http from "node:http";
import * as engine from "./engine.js";

const PORT = Number(process.env.PORT || 8787);
// Comma-separated origins allowed to call the API, or "*" for any.
const CORS_ORIGINS = (process.env.CORS_ORIGINS || "*").split(",").map((s) => s.trim());
// How many inference jobs run at once. CPU inference is compute-bound, so more
// than ~2 just makes every job slower. Others wait in line.
const MAX_CONCURRENT = Number(process.env.MAX_CONCURRENT || 2);
const MAX_QUEUE = Number(process.env.MAX_QUEUE || 20);
// Simple per-IP rate limit: requests per minute to the inference endpoints.
const RATE_PER_MIN = Number(process.env.RATE_PER_MIN || 30);
// Tokenize is cheap and fires as people type (debounced), so it gets its own,
// higher limit.
const TOKENIZE_RATE_PER_MIN = Number(process.env.TOKENIZE_RATE_PER_MIN || 240);
const MAX_BODY_BYTES = 64 * 1024;

// ── Concurrency gate ────────────────────────────────────────────────────────

let running = 0;
const waiting = []; // { resolve, onPosition }

function acquire(onPosition, signal) {
  if (running < MAX_CONCURRENT) {
    running++;
    return Promise.resolve();
  }
  if (waiting.length >= MAX_QUEUE) {
    const err = new Error("server is busy, try again in a moment");
    err.status = 503;
    return Promise.reject(err);
  }
  return new Promise((resolve, reject) => {
    const entry = { resolve, onPosition };
    waiting.push(entry);
    onPosition(waiting.length);
    signal.addEventListener("abort", () => {
      const i = waiting.indexOf(entry);
      if (i >= 0) {
        waiting.splice(i, 1);
        reject(new Error("cancelled"));
        notifyPositions();
      }
    });
  });
}

function release() {
  const next = waiting.shift();
  if (next) {
    next.resolve(); // slot passes straight to the next job
    notifyPositions();
  } else {
    running--;
  }
}

function notifyPositions() {
  waiting.forEach((w, i) => w.onPosition(i + 1));
}

// ── Rate limiting ───────────────────────────────────────────────────────────

function makeLimiter(perMin) {
  const hits = new Map(); // ip -> { count, windowStart }
  setInterval(() => {
    const cutoff = Date.now() - 60_000;
    for (const [ip, h] of hits) if (h.windowStart < cutoff) hits.delete(ip);
  }, 60_000).unref();
  return (ip) => {
    const now = Date.now();
    const h = hits.get(ip);
    if (!h || now - h.windowStart > 60_000) {
      hits.set(ip, { count: 1, windowStart: now });
      return false;
    }
    h.count++;
    return h.count > perMin;
  };
}

const rateLimited = makeLimiter(RATE_PER_MIN);
const tokenizeRateLimited = makeLimiter(TOKENIZE_RATE_PER_MIN);

// ── Helpers ─────────────────────────────────────────────────────────────────

function corsHeaders(req) {
  const origin = req.headers.origin;
  let allow = null;
  if (CORS_ORIGINS.includes("*")) allow = "*";
  else if (origin && CORS_ORIGINS.includes(origin)) allow = origin;
  return allow
    ? {
        "Access-Control-Allow-Origin": allow,
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Access-Control-Max-Age": "86400",
        Vary: "Origin",
      }
    : {};
}

function sendJson(req, res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json", ...corsHeaders(req) });
  res.end(JSON.stringify(body));
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (c) => {
      size += c.length;
      if (size > MAX_BODY_BYTES) {
        const err = new Error("request too large");
        err.status = 413;
        reject(err);
        req.destroy();
      } else chunks.push(c);
    });
    req.on("end", () => {
      try {
        resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {});
      } catch {
        const err = new Error("invalid JSON");
        err.status = 400;
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function clientIp(req) {
  const fwd = req.headers["x-forwarded-for"];
  return (fwd ? String(fwd).split(",")[0] : req.socket.remoteAddress || "").trim();
}

const OPS = {
  "/api/generate": engine.generate,
  "/api/classify": engine.classify,
  "/api/preload": engine.preload,
};

// ── Server ──────────────────────────────────────────────────────────────────

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");

  if (req.method === "OPTIONS") {
    res.writeHead(204, corsHeaders(req));
    return res.end();
  }

  if (req.method === "GET" && (url.pathname === "/api/health" || url.pathname === "/")) {
    return sendJson(req, res, 200, {
      ok: true,
      ...engine.status(),
      queue: { running, waiting: waiting.length, maxConcurrent: MAX_CONCURRENT },
    });
  }

  if (req.method === "POST" && url.pathname === "/api/tokenize") {
    if (tokenizeRateLimited(clientIp(req))) {
      return sendJson(req, res, 429, { error: "too many requests, slow down a little" });
    }
    try {
      return sendJson(req, res, 200, await engine.tokenize(await readBody(req)));
    } catch (e) {
      if (!e.status) console.error("[server] /api/tokenize failed:", e);
      return sendJson(req, res, e.status || 500, { error: e.message });
    }
  }

  const op = OPS[url.pathname];
  if (!op || req.method !== "POST") return sendJson(req, res, 404, { error: "not found" });

  if (rateLimited(clientIp(req))) {
    return sendJson(req, res, 429, { error: "too many requests, slow down a little" });
  }

  let body;
  try {
    body = await readBody(req);
    if (body.modelId) engine.assertAllowed(body.modelId);
  } catch (e) {
    return sendJson(req, res, e.status || 400, { error: e.message });
  }

  // From here on we stream NDJSON. Errors become an {type:"error"} line.
  const abort = new AbortController();
  res.on("close", () => {
    if (!res.writableFinished) abort.abort();
  });

  res.writeHead(200, {
    "Content-Type": "application/x-ndjson; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    "X-Accel-Buffering": "no", // stop nginx-style proxies from buffering the stream
    ...corsHeaders(req),
  });
  res.flushHeaders();
  const post = (msg) => {
    if (!res.writableEnded && !res.destroyed) res.write(JSON.stringify(msg) + "\n");
  };

  let acquired = false;
  try {
    await acquire((position) => post({ type: "progress", status: "queued", position }), abort.signal);
    acquired = true;
    if (!abort.signal.aborted) await op(body, post, abort.signal);
  } catch (e) {
    if (!abort.signal.aborted) {
      console.error(`[server] ${url.pathname} failed:`, e);
      post({ type: "error", error: (e && e.message) || String(e) });
    }
  } finally {
    if (acquired) release();
    res.end();
  }
});

server.listen(PORT, () => {
  console.log(`[server] listening on :${PORT} (max ${MAX_CONCURRENT} concurrent jobs)`);
  const warm = (process.env.WARMUP_MODELS || "").split(",").map((s) => s.trim()).filter(Boolean);
  engine.warmTokenizers().then(() => warm.length && engine.warmup(warm));
});

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    server.close();
    process.exit(0);
  });
}
