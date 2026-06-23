// ════════════════════════════════════════════════════════════════════════════
// LLM WORKER — runs all heavy model inference OFF the main thread.
//
// Why this exists: transformers.js generation runs a synchronous forward pass
// per token. On the main thread that blocks the event loop, so the browser
// paints nothing and shows the "page not responding" popup. Moving it here
// keeps the UI thread free no matter how long generation takes.
//
// Speed: we prefer the WebGPU backend for fp16 models (Qwen) and a
// multi-threaded WASM backend for the rest. Threaded WASM needs cross-origin
// isolation (COOP/COEP headers — see vite.config.js); without it we fall back
// to a single WASM thread, which still works, just slower.
// ════════════════════════════════════════════════════════════════════════════

import {
  pipeline,
  env,
  TextStreamer,
  LogitsProcessor,
  StoppingCriteriaList,
  InterruptableStoppingCriteria,
  AutoTokenizer,
  AutoModelForSequenceClassification,
} from "@huggingface/transformers";

env.allowLocalModels = false;
env.useBrowserCache = true;

// Multi-threaded + SIMD WASM. numThreads > 1 requires SharedArrayBuffer, which
// only exists when the page is cross-origin isolated. Guard on it so we never
// throw on a non-isolated host.
try {
  const cores = (self.navigator && self.navigator.hardwareConcurrency) || 4;
  env.backends.onnx.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(4, cores - 1))
    : 1;
} catch {
  /* env shape can vary across versions; ignore */
}

const HAS_WEBGPU = typeof navigator !== "undefined" && !!navigator.gpu;

// ────────────────────────────────────────────────────────────────────────────
// Snapshot helpers (moved here from App.jsx — the sampling-math visualizer
// reads the plain-data snapshots these produce).
// ────────────────────────────────────────────────────────────────────────────

const TOP_PEEK = 8;

function topByValueDesc(data, start, vocabSize, k, decode) {
  const top = [];
  for (let i = 0; i < vocabSize; i++) {
    const v = data[start + i];
    if (top.length < k) {
      top.push({ id: i, value: v });
      if (top.length === k) top.sort((a, b) => a.value - b.value);
    } else if (v > top[0].value) {
      top[0] = { id: i, value: v };
      top.sort((a, b) => a.value - b.value);
    }
  }
  top.sort((a, b) => b.value - a.value);
  return top.map((t) => ({ id: t.id, token: decode([t.id]), value: t.value }));
}

class SamplingPipelineProcessor extends LogitsProcessor {
  constructor(tokenizer, getParams, onCapture) {
    super();
    this.tokenizer = tokenizer;
    this.getParams = getParams;
    this.onCapture = onCapture;
  }

  _call(input_ids, logits) {
    const data = logits.data;
    const dims = logits.dims;
    const vocabSize = dims[dims.length - 1];
    const start = data.length - vocabSize;
    const decode = (ids) => this.tokenizer.decode(ids);
    const { temperature, topK, topP, doSample } = this.getParams();

    const raw = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    if (doSample && temperature !== 1) {
      const T = temperature === 0 ? 1 : temperature;
      for (let i = 0; i < vocabSize; i++) data[start + i] = data[start + i] / T;
    }
    const afterTemp = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    let topKActive = doSample && topK > 0 && topK < vocabSize;
    if (topKActive) {
      const all = [];
      for (let i = 0; i < vocabSize; i++) all.push({ id: i, value: data[start + i] });
      all.sort((a, b) => b.value - a.value);
      const keep = new Set();
      for (let i = 0; i < topK; i++) keep.add(all[i].id);
      for (let i = 0; i < vocabSize; i++) {
        if (!keep.has(i)) data[start + i] = -Infinity;
      }
    }
    const afterTopK = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    let topPActive = doSample && topP < 1;
    if (topPActive) {
      let max = -Infinity;
      for (let i = 0; i < vocabSize; i++) {
        if (data[start + i] > max) max = data[start + i];
      }
      const exps = new Float64Array(vocabSize);
      let sum = 0;
      for (let i = 0; i < vocabSize; i++) {
        const v = data[start + i];
        const e = isFinite(v) ? Math.exp(v - max) : 0;
        exps[i] = e;
        sum += e;
      }
      const idx = new Int32Array(vocabSize);
      for (let i = 0; i < vocabSize; i++) idx[i] = i;
      const sorted = Array.from(idx).sort((a, b) => exps[b] - exps[a]);
      let cum = 0;
      const keep = new Set();
      for (const i of sorted) {
        const p = exps[i] / sum;
        if (p === 0) break;
        keep.add(i);
        cum += p;
        if (cum >= topP) break;
      }
      for (let i = 0; i < vocabSize; i++) {
        if (!keep.has(i)) data[start + i] = -Infinity;
      }
    }
    const afterTopP = topByValueDesc(data, start, vocabSize, TOP_PEEK, decode);

    let max = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      if (data[start + i] > max) max = data[start + i];
    }
    let sum = 0;
    for (let i = 0; i < vocabSize; i++) {
      sum += isFinite(data[start + i]) ? Math.exp(data[start + i] - max) : 0;
    }

    const finalProbs = [];
    for (let i = 0; i < vocabSize; i++) {
      const e = isFinite(data[start + i]) ? Math.exp(data[start + i] - max) : 0;
      const p = e / sum;
      if (p === 0) continue;
      if (finalProbs.length < TOP_PEEK) {
        finalProbs.push({ id: i, prob: p });
        if (finalProbs.length === TOP_PEEK) finalProbs.sort((a, b) => a.prob - b.prob);
      } else if (p > finalProbs[0].prob) {
        finalProbs[0] = { id: i, prob: p };
        finalProbs.sort((a, b) => a.prob - b.prob);
      }
    }
    finalProbs.sort((a, b) => b.prob - a.prob);
    const finalProbsDecoded = finalProbs.map((f) => ({
      id: f.id,
      token: decode([f.id]),
      prob: f.prob,
    }));

    this.onCapture({
      raw,
      afterTemp,
      afterTopK,
      afterTopP,
      finalProbs: finalProbsDecoded,
      params: { temperature, topK, topP, doSample, topKActive, topPActive },
    });

    return logits;
  }
}

function extractModelStats(pipe) {
  const c = (pipe && pipe.model && pipe.model.config) || {};
  const pick = (...keys) => keys.find((k) => c[k] != null);
  const get = (...keys) => {
    const k = pick(...keys);
    return k ? c[k] : null;
  };
  return {
    arch: c.model_type || (c.architectures && c.architectures[0]) || "?",
    hidden: get("hidden_size", "n_embd", "d_model"),
    layers: get("num_hidden_layers", "n_layer", "num_layers"),
    heads: get("num_attention_heads", "n_head"),
    kvHeads: get("num_key_value_heads"),
    vocab: get("vocab_size"),
    contextLen: get("max_position_embeddings", "n_positions", "max_seq_length"),
  };
}

// ────────────────────────────────────────────────────────────────────────────
// Model caches (per-worker). The downloaded weight files are shared across
// contexts via the browser/service-worker cache, so re-instantiating elsewhere
// is cheap; these caches avoid re-parsing within this worker.
// ────────────────────────────────────────────────────────────────────────────

const pipeCache = {};
const pipePromises = {};
const clsCache = {};
const clsPromises = {};
const tokCache = {};
let activeBackend = null; // "webgpu" | "wasm" — last backend that loaded a model

function post(msg) {
  self.postMessage(msg);
}

// Prefer WebGPU only for fp16-style dtypes (q4f16 etc). q8 weights have spotty
// WebGPU op coverage, so those models stay on (threaded) WASM where they're
// known-good. On any WebGPU failure we fall back to WASM.
async function getPipeline(modelId, dtype, onProgress) {
  if (pipeCache[modelId]) return pipeCache[modelId];
  if (pipePromises[modelId]) return pipePromises[modelId];

  const build = (device) =>
    pipeline("text-generation", modelId, {
      progress_callback: onProgress,
      ...(dtype ? { dtype } : {}),
      ...(device ? { device } : {}),
    });

  const promise = (async () => {
    const wantGpu = HAS_WEBGPU && /f16/i.test(dtype || "");
    if (wantGpu) {
      try {
        const pipe = await build("webgpu");
        activeBackend = "webgpu";
        return pipe;
      } catch (e) {
        // fall through to wasm
        console.warn("[llm-worker] webgpu failed, falling back to wasm:", e);
      }
    }
    const pipe = await build("wasm");
    activeBackend = "wasm";
    return pipe;
  })()
    .then((pipe) => {
      pipeCache[modelId] = pipe;
      delete pipePromises[modelId];
      return pipe;
    })
    .catch((err) => {
      delete pipePromises[modelId];
      throw err;
    });

  pipePromises[modelId] = promise;
  return promise;
}

async function getClassifier(modelId, dtype, onProgress) {
  if (clsCache[modelId]) return clsCache[modelId];
  if (clsPromises[modelId]) return clsPromises[modelId];
  const promise = AutoModelForSequenceClassification.from_pretrained(modelId, {
    progress_callback: onProgress,
    dtype: dtype || "q8",
  })
    .then((model) => {
      clsCache[modelId] = model;
      delete clsPromises[modelId];
      return model;
    })
    .catch((err) => {
      delete clsPromises[modelId];
      throw err;
    });
  clsPromises[modelId] = promise;
  return promise;
}

async function getTokenizer(modelId) {
  if (tokCache[modelId]) return tokCache[modelId];
  const tk = await AutoTokenizer.from_pretrained(modelId);
  tokCache[modelId] = tk;
  return tk;
}

// ────────────────────────────────────────────────────────────────────────────
// Cancellation — one InterruptableStoppingCriteria per in-flight request.
// ────────────────────────────────────────────────────────────────────────────

const interrupts = new Map(); // id -> InterruptableStoppingCriteria

function cancel(id) {
  const it = interrupts.get(id);
  if (it) it.interrupt();
}

// ────────────────────────────────────────────────────────────────────────────
// Operations
// ────────────────────────────────────────────────────────────────────────────

async function doGenerate(msg) {
  const { id, modelId, dtype, chat, prompt, params, capture } = msg;
  const onProgress = (p) => {
    if (p && p.status === "progress" && p.file) {
      post({ type: "progress", id, file: p.file, progress: Math.round(p.progress || 0) });
    } else if (p && p.status) {
      post({ type: "progress", id, status: p.status, file: p.file || "" });
    }
  };

  const interrupt = new InterruptableStoppingCriteria();
  const stoppingCriteria = new StoppingCriteriaList();
  stoppingCriteria.push(interrupt);
  interrupts.set(id, interrupt);

  try {
    const pipe = await getPipeline(modelId, dtype, onProgress);
    post({ type: "ready", id, modelId, stats: extractModelStats(pipe), backend: activeBackend });

    const input = chat
      ? pipe.tokenizer.apply_chat_template(
          [{ role: "user", content: prompt }],
          { tokenize: false, add_generation_prompt: true }
        )
      : prompt;

    const streamer = new TextStreamer(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text) => {
        post({ type: "token", id, text });
      },
    });

    const genOpts = {
      max_new_tokens: params.maxNewTokens,
      repetition_penalty: params.repetitionPenalty != null ? params.repetitionPenalty : 1.1,
      do_sample: params.doSample,
      streamer,
      stopping_criteria: stoppingCriteria,
    };

    if (capture) {
      // Disable built-in temp/top-k/top-p; the processor applies them itself so
      // it can snapshot each stage for the sampling-math visualizer.
      genOpts.temperature = 1;
      genOpts.top_p = 1;
      genOpts.top_k = 0;
      genOpts.logits_processor = [
        new SamplingPipelineProcessor(
          pipe.tokenizer,
          () => ({
            temperature: params.temperature,
            topK: params.topK,
            topP: params.topP,
            doSample: params.doSample,
          }),
          (snap) => post({ type: "snapshot", id, snapshot: snap })
        ),
      ];
    } else {
      genOpts.temperature = params.temperature;
      genOpts.top_p = params.topP;
      genOpts.top_k = params.topK;
    }

    await pipe(input, genOpts);
    post({ type: "done", id, backend: activeBackend });
  } catch (e) {
    console.error("[llm-worker] generate failed:", e);
    post({ type: "error", id, error: (e && e.message) || String(e) });
  } finally {
    interrupts.delete(id);
  }
}

async function doClassify(msg) {
  const { id, modelId, dtype } = msg;
  const text = msg.text;
  const onProgress = (p) => {
    if (p && p.status === "progress" && p.file) {
      post({ type: "progress", id, file: p.file, progress: Math.round(p.progress || 0) });
    }
  };
  try {
    const tokenizer = await getTokenizer(modelId);
    const model = await getClassifier(modelId, dtype, onProgress);
    post({ type: "ready", id, modelId, backend: "wasm" });

    const inputs = await tokenizer(text);
    const outputs = await model(inputs);
    const logitsTensor = outputs.logits;
    const rawLogits = Array.from(logitsTensor.data).map((v) =>
      typeof v === "bigint" ? Number(v) : v
    );
    const rawIds = Array.from(inputs.input_ids.data).map((n) =>
      typeof n === "bigint" ? Number(n) : n
    );
    const tokens = rawIds.map((tid) => {
      const decoded = tokenizer.decode([tid]);
      const special = /^\[.+\]$/.test(decoded);
      return { id: tid, text: decoded.replace(/^ /, "·"), special };
    });
    const id2label = (model.config && model.config.id2label) || { 0: "NEGATIVE", 1: "POSITIVE" };
    const labels = Object.keys(id2label)
      .sort((a, b) => Number(a) - Number(b))
      .map((k) => id2label[k]);

    post({ type: "done", id, result: { tokens, rawLogits, labels } });
  } catch (e) {
    console.error("[llm-worker] classify failed:", e);
    post({ type: "error", id, error: (e && e.message) || String(e) });
  }
}

// Download-only warm-up for the "Preload all models" panel.
async function doPreload(msg) {
  const { id, modelId, dtype, kind } = msg;
  const onProgress = (p) => {
    if (p && p.status === "progress" && p.file) {
      post({ type: "progress", id, file: p.file, progress: Math.round(p.progress || 0) });
    }
  };
  try {
    if (kind === "classifier") {
      await getClassifier(modelId, dtype, onProgress);
      post({ type: "ready", id, modelId });
    } else {
      const pipe = await getPipeline(modelId, dtype, onProgress);
      post({ type: "ready", id, modelId, stats: extractModelStats(pipe), backend: activeBackend });
    }
    post({ type: "done", id });
  } catch (e) {
    post({ type: "error", id, error: (e && e.message) || String(e) });
  }
}

self.onmessage = (e) => {
  const msg = e.data;
  switch (msg.type) {
    case "generate":
      doGenerate(msg);
      break;
    case "classify":
      doClassify(msg);
      break;
    case "preload":
      doPreload(msg);
      break;
    case "cancel":
      cancel(msg.id);
      break;
    default:
      console.warn("[llm-worker] unknown message", msg);
  }
};
