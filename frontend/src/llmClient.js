// ════════════════════════════════════════════════════════════════════════════
// LLM CLIENT: every model request goes to the backend (../backend), which runs
// the models and streams messages back as NDJSON. The browser does no
// inference at all, so the app runs on any phone, laptop or browser.
//
// Callers get { id, promise, cancel } and their handlers are called with
// onProgress, onReady, onToken, onSnapshot as the stream arrives.
//
// VITE_API_URL is the backend's URL. Left empty, requests go to "/api" on the
// same origin (the Vite dev server proxies that to localhost:8787).
// ════════════════════════════════════════════════════════════════════════════

export const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

let nextId = 1;
const loadedModels = new Set();
const statsCache = {};
let activeBackend = null; // e.g. "server-cpu"

// Route one message to the caller's handlers. Returns true when the message
// ends the request.
function dispatch(h, msg) {
  switch (msg.type) {
    case "progress":
      h.onProgress && h.onProgress(msg);
      return false;
    case "ready":
      if (msg.modelId) loadedModels.add(msg.modelId);
      if (msg.stats && msg.modelId) statsCache[msg.modelId] = msg.stats;
      if (msg.backend) activeBackend = msg.backend;
      h.onReady && h.onReady(msg);
      return false;
    case "token":
      h.onToken && h.onToken(msg.text);
      return false;
    case "snapshot":
      h.onSnapshot && h.onSnapshot(msg.snapshot);
      return false;
    case "done":
      if (msg.backend) activeBackend = msg.backend;
      h.resolve(msg.result);
      return true;
    case "error":
      h.reject(new Error(msg.error));
      return true;
    default:
      return false;
  }
}

async function streamFromServer(type, payload, h, signal) {
  let res;
  try {
    res = await fetch(`${API_URL}/api/${type}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (e) {
    if (signal.aborted) throw e;
    throw new Error("can't reach the model server, please try again in a moment");
  }
  if (!res.ok) {
    let msg = `server error ${res.status}`;
    try {
      msg = (await res.json()).error || msg;
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (line && dispatch(h, JSON.parse(line))) return;
    }
  }
  throw new Error("connection to the model server was lost");
}

function start(type, payload, handlers) {
  const id = nextId++;
  const ctrl = new AbortController();
  let finished = false;
  let tokens = 0;
  let h;
  const promise = new Promise((resolve, reject) => {
    h = {
      ...(handlers || {}),
      onToken: (t) => {
        tokens += 1;
        handlers && handlers.onToken && handlers.onToken(t);
      },
      resolve: (v) => {
        finished = true;
        resolve(v);
      },
      reject: (e) => {
        finished = true;
        reject(e);
      },
    };
  });

  streamFromServer(type, payload, h, ctrl.signal).catch((err) => {
    if (!finished) h.reject(err);
  });

  // Closing the stream interrupts the work on the server.
  const cancel = () => {
    if (finished) return;
    h.resolve({ stopReason: "stopped", newTokens: tokens });
    ctrl.abort();
  };
  return { id, promise, cancel };
}

// Learn which models the server already has warm, so the UI can say
// "loaded" instead of "will download". Fire-and-forget at startup.
export const serverStatus = fetch(`${API_URL}/api/health`)
  .then((r) => r.json())
  .then((s) => {
    (s.loaded || []).forEach((m) => loadedModels.add(m));
    Object.assign(statsCache, s.stats || {});
    activeBackend = s.backend || activeBackend;
    return s;
  })
  .catch(() => null);

// ── Public API ──────────────────────────────────────────────────────────────

// Kept for the UI's device notes: inference always happens on the server.
export function usingServer() {
  return true;
}

// generate({ modelId, dtype, chat, prompt, params, capture }, handlers)
//   params: { maxNewTokens, temperature, topP, topK, doSample, repetitionPenalty }
//   handlers: { onProgress, onReady, onToken, onSnapshot }
//   → { id, promise, cancel }
export function generate(opts, handlers) {
  return start("generate", opts, handlers);
}

// classify({ modelId, dtype, text }, handlers) → { id, promise, cancel }
//   promise resolves to { tokens, rawLogits, labels }
export function classify(opts, handlers) {
  return start("classify", opts, handlers);
}

// preload({ modelId, dtype, kind }, handlers) → { id, promise, cancel }
export function preload(opts, handlers) {
  return start("preload", opts, handlers);
}

export function isLoaded(modelId) {
  return loadedModels.has(modelId);
}

export function statsFor(modelId) {
  return statsCache[modelId] || null;
}

export function backend() {
  return activeBackend;
}
