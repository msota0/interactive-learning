// ════════════════════════════════════════════════════════════════════════════
// INFERENCE ENGINE (server side). A Node port of frontend/src/llmWorker.js.
//
// Every operation reports through a `post(msg)` callback using the exact same
// message shapes the browser worker uses (progress / ready / token / snapshot /
// done / error), so the frontend handles a server response and a local-worker
// response with the same code.
// ════════════════════════════════════════════════════════════════════════════

import os from "node:os";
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

if (process.env.MODEL_CACHE_DIR) env.cacheDir = process.env.MODEL_CACHE_DIR;
env.allowLocalModels = false;

// "cpu" works everywhere. Set DEVICE=cuda on a Linux box with an NVIDIA GPU.
const DEVICE = process.env.DEVICE || "cpu";
const BACKEND_LABEL = `server-${DEVICE}`;

// Only these models may be loaded: otherwise anyone could make the server
// download arbitrary repos. Keep in sync with HF_MODELS / CLASSIFIER in App.jsx.
const ALLOWED_MODELS = new Set(
  (
    process.env.ALLOWED_MODELS ||
    [
      "Xenova/distilgpt2",
      "HuggingFaceTB/SmolLM2-135M-Instruct",
      "onnx-community/Qwen2.5-0.5B-Instruct",
      "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    ].join(",")
  )
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
);

const MAX_NEW_TOKENS = Number(process.env.MAX_NEW_TOKENS || 512);
const MAX_PROMPT_CHARS = Number(process.env.MAX_PROMPT_CHARS || 4000);

// The browser uses fp16 variants (q4f16) on WebGPU. onnxruntime's CPU kernels
// are much faster on plain int4/int8 weights, so swap on CPU.
function serverDtype(dtype) {
  if (DEVICE === "cpu" && dtype && /f16/i.test(dtype)) return dtype.replace(/f16$/i, "") || "q4";
  return dtype;
}

export function assertAllowed(modelId) {
  if (!ALLOWED_MODELS.has(modelId)) {
    const err = new Error(`model not allowed: ${modelId}`);
    err.status = 400;
    throw err;
  }
}

// ────────────────────────────────────────────────────────────────────────────
// Snapshot helpers (same as the browser worker; feeds the sampling visualizer)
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

    const topKActive = doSample && topK > 0 && topK < vocabSize;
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

    const topPActive = doSample && topP < 1;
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

    this.onCapture({
      raw,
      afterTemp,
      afterTopK,
      afterTopP,
      finalProbs: finalProbs.map((f) => ({ id: f.id, token: decode([f.id]), prob: f.prob })),
      params: { temperature, topK, topP, doSample, topKActive, topPActive },
    });

    return logits;
  }
}

function extractModelStats(pipe) {
  const c = (pipe && pipe.model && pipe.model.config) || {};
  const get = (...keys) => {
    const k = keys.find((key) => c[key] != null);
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
// Model caches: loaded once per process and shared by every request.
// ────────────────────────────────────────────────────────────────────────────

const pipeCache = {};
const pipePromises = {};
const clsCache = {};
const clsPromises = {};
const tokCache = {};
const statsCache = {};

const sessionOptions = {
  // Leave a core free for the HTTP server.
  intraOpNumThreads: Math.max(1, Math.min(8, os.cpus().length - 1)),
};

function getPipeline(modelId, dtype, onProgress) {
  if (pipeCache[modelId]) return Promise.resolve(pipeCache[modelId]);
  if (pipePromises[modelId]) return pipePromises[modelId];
  const d = serverDtype(dtype);
  pipePromises[modelId] = pipeline("text-generation", modelId, {
    progress_callback: onProgress,
    device: DEVICE,
    session_options: sessionOptions,
    ...(d ? { dtype: d } : {}),
  })
    .then((pipe) => {
      pipeCache[modelId] = pipe;
      statsCache[modelId] = extractModelStats(pipe);
      delete pipePromises[modelId];
      return pipe;
    })
    .catch((err) => {
      delete pipePromises[modelId];
      throw err;
    });
  return pipePromises[modelId];
}

function getClassifier(modelId, dtype, onProgress) {
  if (clsCache[modelId]) return Promise.resolve(clsCache[modelId]);
  if (clsPromises[modelId]) return clsPromises[modelId];
  clsPromises[modelId] = AutoModelForSequenceClassification.from_pretrained(modelId, {
    progress_callback: onProgress,
    device: DEVICE,
    session_options: sessionOptions,
    dtype: serverDtype(dtype) || "q8",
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
  return clsPromises[modelId];
}

// Caches the promise, so concurrent first requests share one download.
function getTokenizer(modelId) {
  if (!tokCache[modelId]) {
    tokCache[modelId] = AutoTokenizer.from_pretrained(modelId).catch((err) => {
      delete tokCache[modelId];
      throw err;
    });
  }
  return tokCache[modelId];
}

// ────────────────────────────────────────────────────────────────────────────
// Tokenize: powers the live token demos. Cheap (no model weights), so the
// server answers it directly instead of putting it in the inference queue.
// ────────────────────────────────────────────────────────────────────────────

// The allowed models, plus the plain GPT-2 tokenizer used by Section 1.
const TOKENIZER_MODELS = new Set([...ALLOWED_MODELS, "Xenova/gpt2"]);
const MAX_TOKENIZE_TEXTS = 32;
const MAX_TOKENIZE_MODELS = 8;

function badRequest(message) {
  const err = new Error(message);
  err.status = 400;
  return err;
}

// { models: [id], texts: [string] }
//   → { results: { [modelId]: [[{ id, text }, ...] per text] } }
// Special tokens are never added, so counts reflect the text alone.
export async function tokenize(msg) {
  const models = Array.isArray(msg.models) ? msg.models : [];
  const texts = Array.isArray(msg.texts) ? msg.texts : [];
  if (!models.length || models.length > MAX_TOKENIZE_MODELS) {
    throw badRequest(`models must list 1 to ${MAX_TOKENIZE_MODELS} model ids`);
  }
  if (texts.length > MAX_TOKENIZE_TEXTS) {
    throw badRequest(`at most ${MAX_TOKENIZE_TEXTS} texts per request`);
  }
  for (const m of models) {
    if (!TOKENIZER_MODELS.has(m)) throw badRequest(`model not allowed: ${m}`);
  }
  for (const t of texts) {
    if (typeof t !== "string") throw badRequest("texts must be strings");
    if (t.length > MAX_PROMPT_CHARS) throw badRequest(`text longer than ${MAX_PROMPT_CHARS} characters`);
  }

  const results = {};
  await Promise.all(
    models.map(async (m) => {
      const tk = await getTokenizer(m);
      results[m] = texts.map((t) =>
        t ? tk.encode(t, { add_special_tokens: false }).map((id) => ({ id, text: tk.decode([id]) })) : []
      );
    })
  );
  return { results };
}

export async function warmTokenizers() {
  for (const id of TOKENIZER_MODELS) {
    try {
      await getTokenizer(id);
    } catch (e) {
      console.warn(`[engine] tokenizer warmup failed for ${id}:`, e.message);
    }
  }
}

export function status() {
  return {
    backend: BACKEND_LABEL,
    loaded: [...Object.keys(pipeCache), ...Object.keys(clsCache)],
    stats: statsCache,
    models: [...ALLOWED_MODELS],
    limits: { maxNewTokens: MAX_NEW_TOKENS, maxPromptChars: MAX_PROMPT_CHARS },
  };
}

function progressReporter(post) {
  return (p) => {
    if (p && p.status === "progress" && p.file) {
      post({ type: "progress", file: p.file, progress: Math.round(p.progress || 0) });
    } else if (p && p.status) {
      post({ type: "progress", status: p.status, file: p.file || "" });
    }
  };
}

// ────────────────────────────────────────────────────────────────────────────
// Operations. `signal` is an AbortSignal that fires when the client goes away.
// ────────────────────────────────────────────────────────────────────────────

export async function generate(msg, post, signal) {
  const { modelId, dtype, chat, capture } = msg;
  assertAllowed(modelId);
  const prompt = String(msg.prompt || "").slice(0, MAX_PROMPT_CHARS);
  const p = msg.params || {};
  const params = {
    maxNewTokens: Math.max(1, Math.min(MAX_NEW_TOKENS, Number(p.maxNewTokens) || 64)),
    temperature: Number.isFinite(p.temperature) ? p.temperature : 1,
    topP: Number.isFinite(p.topP) ? p.topP : 1,
    topK: Number.isFinite(p.topK) ? p.topK : 0,
    doSample: !!p.doSample,
    repetitionPenalty: Number.isFinite(p.repetitionPenalty) ? p.repetitionPenalty : 1.1,
  };

  const interrupt = new InterruptableStoppingCriteria();
  const stoppingCriteria = new StoppingCriteriaList();
  stoppingCriteria.push(interrupt);
  const onAbort = () => interrupt.interrupt();
  signal?.addEventListener("abort", onAbort);

  try {
    const pipe = await getPipeline(modelId, dtype, progressReporter(post));
    post({ type: "ready", modelId, stats: statsCache[modelId], backend: BACKEND_LABEL });
    if (signal?.aborted) return;

    const input = chat
      ? pipe.tokenizer.apply_chat_template([{ role: "user", content: prompt }], {
          tokenize: false,
          add_generation_prompt: true,
        })
      : prompt;

    // put() runs once for the prompt, then once per new token, so we can tell
    // "hit max tokens" apart from "model chose to stop".
    let putCalls = 0;
    class CountingStreamer extends TextStreamer {
      put(value) {
        putCalls += 1;
        return super.put(value);
      }
    }
    const streamer = new CountingStreamer(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (text) => post({ type: "token", text }),
    });

    const genOpts = {
      max_new_tokens: params.maxNewTokens,
      repetition_penalty: params.repetitionPenalty,
      do_sample: params.doSample,
      streamer,
      stopping_criteria: stoppingCriteria,
    };

    if (capture) {
      genOpts.temperature = 1;
      genOpts.top_p = 1;
      genOpts.top_k = 0;
      genOpts.logits_processor = [
        new SamplingPipelineProcessor(
          pipe.tokenizer,
          () => params,
          (snapshot) => post({ type: "snapshot", snapshot })
        ),
      ];
    } else {
      genOpts.temperature = params.temperature;
      genOpts.top_p = params.topP;
      genOpts.top_k = params.topK;
    }

    await pipe(input, genOpts);
    const newTokens = Math.max(0, putCalls - 1);
    const stopReason = interrupt.interrupted
      ? "stopped"
      : newTokens >= params.maxNewTokens
      ? "length"
      : "eos";
    post({ type: "done", backend: BACKEND_LABEL, result: { stopReason, newTokens } });
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
}

export async function classify(msg, post) {
  const { modelId, dtype } = msg;
  assertAllowed(modelId);
  const text = String(msg.text || "").slice(0, MAX_PROMPT_CHARS);
  const tokenizer = await getTokenizer(modelId);
  const model = await getClassifier(modelId, dtype, progressReporter(post));
  post({ type: "ready", modelId, backend: BACKEND_LABEL });

  const inputs = await tokenizer(text);
  const outputs = await model(inputs);
  const rawLogits = Array.from(outputs.logits.data).map((v) =>
    typeof v === "bigint" ? Number(v) : v
  );
  const rawIds = Array.from(inputs.input_ids.data).map((n) =>
    typeof n === "bigint" ? Number(n) : n
  );
  const tokens = rawIds.map((tid) => {
    const decoded = tokenizer.decode([tid]);
    return { id: tid, text: decoded.replace(/^ /, "·"), special: /^\[.+\]$/.test(decoded) };
  });
  const id2label = (model.config && model.config.id2label) || { 0: "NEGATIVE", 1: "POSITIVE" };
  const labels = Object.keys(id2label)
    .sort((a, b) => Number(a) - Number(b))
    .map((k) => id2label[k]);

  post({ type: "done", result: { tokens, rawLogits, labels } });
}

export async function preload(msg, post) {
  const { modelId, dtype, kind } = msg;
  assertAllowed(modelId);
  if (kind === "classifier") {
    await getClassifier(modelId, dtype, progressReporter(post));
    post({ type: "ready", modelId, backend: BACKEND_LABEL });
  } else {
    await getPipeline(modelId, dtype, progressReporter(post));
    post({ type: "ready", modelId, stats: statsCache[modelId], backend: BACKEND_LABEL });
  }
  post({ type: "done" });
}

// Load models at boot so the first visitor doesn't wait on a download.
export async function warmup(ids) {
  for (const id of ids) {
    try {
      assertAllowed(id);
      if (/distilbert.*sst-2/i.test(id)) await getClassifier(id, "q8");
      else await getPipeline(id, /Qwen/i.test(id) ? "q4f16" : "q8");
      console.log(`[engine] warmed ${id}`);
    } catch (e) {
      console.warn(`[engine] warmup failed for ${id}:`, e.message);
    }
  }
}
