// ════════════════════════════════════════════════════════════════════════════
// LLM CLIENT — thin main-thread wrapper around the inference worker.
//
// One module-worker, one message channel. Each request gets an id; the worker
// streams back progress/token/snapshot events tagged with that id, which we
// dispatch to the caller's handlers. Heavy compute never touches this thread,
// so the UI stays responsive (no "page not responding" popup).
// ════════════════════════════════════════════════════════════════════════════

let worker = null;
let nextId = 1;

const pending = new Map(); // id -> handlers { onProgress, onReady, onToken, onSnapshot, resolve, reject }
const loadedModels = new Set();
const statsCache = {};
let activeBackend = null; // "webgpu" | "wasm" — reported by the worker

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL("./llmWorker.js", import.meta.url), {
      type: "module",
    });
    worker.onmessage = handleMessage;
    worker.onerror = (e) => {
      // Surface a hard worker error to every in-flight request.
      const err = new Error(e.message || "worker error");
      for (const [id, h] of pending) {
        h.reject && h.reject(err);
        pending.delete(id);
      }
    };
  }
  return worker;
}

function handleMessage(e) {
  const msg = e.data;
  const h = pending.get(msg.id);
  switch (msg.type) {
    case "progress":
      h && h.onProgress && h.onProgress(msg);
      break;
    case "ready":
      if (msg.modelId) loadedModels.add(msg.modelId);
      if (msg.stats) statsCache[msg.modelId] = msg.stats;
      if (msg.backend) activeBackend = msg.backend;
      h && h.onReady && h.onReady(msg);
      break;
    case "token":
      h && h.onToken && h.onToken(msg.text);
      break;
    case "snapshot":
      h && h.onSnapshot && h.onSnapshot(msg.snapshot);
      break;
    case "done":
      if (msg.backend) activeBackend = msg.backend;
      pending.delete(msg.id);
      h && h.resolve && h.resolve(msg.result);
      break;
    case "error":
      pending.delete(msg.id);
      h && h.reject && h.reject(new Error(msg.error));
      break;
    default:
      break;
  }
}

function start(type, payload, handlers) {
  const id = nextId++;
  const w = getWorker();
  const promise = new Promise((resolve, reject) => {
    pending.set(id, { ...(handlers || {}), resolve, reject });
  });
  w.postMessage({ type, id, ...payload });
  return {
    id,
    promise,
    cancel: () => w.postMessage({ type: "cancel", id }),
  };
}

// ── Public API ──────────────────────────────────────────────────────────────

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

// Best-effort capability probe for UI copy.
export function hasWebGPU() {
  return typeof navigator !== "undefined" && !!navigator.gpu;
}
