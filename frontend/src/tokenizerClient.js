// ════════════════════════════════════════════════════════════════════════════
// TOKENIZER CLIENT: the live token demos ask the backend to tokenize, so the
// browser never downloads a tokenizer or runs transformers.js.
//
//   useTokenize(models, texts) → { data, error, loading }
//     data: { [modelId]: [[{ id, text }, ...] per text] }, or null until the
//     first answer arrives. While a newer request is in flight the previous
//     answer stays on screen, so typing doesn't flicker.
// ════════════════════════════════════════════════════════════════════════════

import { useEffect, useState } from "react";
import { API_URL } from "./llmClient";

const DEBOUNCE_MS = 200;
const cache = new Map(); // request key → data
const CACHE_LIMIT = 200;

function keyFor(models, texts) {
  return JSON.stringify([models, texts]);
}

async function tokenize(models, texts, signal) {
  const key = keyFor(models, texts);
  if (cache.has(key)) return cache.get(key);
  let res;
  try {
    res = await fetch(`${API_URL}/api/tokenize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ models, texts }),
      signal,
    });
  } catch (e) {
    if (signal && signal.aborted) throw e;
    throw new Error("can't reach the model server");
  }
  let body = null;
  try {
    body = await res.json();
  } catch {
    /* not JSON */
  }
  if (!res.ok) throw new Error((body && body.error) || `server error ${res.status}`);
  if (cache.size >= CACHE_LIMIT) cache.delete(cache.keys().next().value);
  cache.set(key, body.results);
  return body.results;
}

export function useTokenize(models, texts) {
  const key = keyFor(models, texts);
  const [state, setState] = useState(() => ({
    data: cache.get(key) || null,
    error: null,
    loading: !cache.has(key),
  }));

  useEffect(() => {
    if (cache.has(key)) {
      setState({ data: cache.get(key), error: null, loading: false });
      return;
    }
    const ctrl = new AbortController();
    setState((s) => ({ ...s, loading: true }));
    const timer = setTimeout(() => {
      const [m, t] = JSON.parse(key);
      tokenize(m, t, ctrl.signal).then(
        (data) => setState({ data, error: null, loading: false }),
        (e) => {
          if (!ctrl.signal.aborted) {
            setState((s) => ({ ...s, error: e.message || String(e), loading: false }));
          }
        }
      );
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [key]);

  return state;
}
