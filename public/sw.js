// Service Worker: caches HuggingFace model assets so each model downloads
// at most once per browser, surviving reloads and tab closes.

const CACHE_NAME = "hf-models-v2";

// HF serves model files from a growing set of CDN hosts (LFS, regional
// mirrors, the Xet bridge for newer files). Match by suffix so we cover
// every variant without having to enumerate them.
const HF_HOST_SUFFIXES = [
  "huggingface.co",
  "hf.co",
  "xethub.hf.co",
];

// Heavy, immutable file extensions worth caching. Skip API/JSON probes by
// keeping this list to model-payload formats.
const CACHEABLE_EXT_RE =
  /\.(onnx|onnx_data|bin|safetensors|gguf|msgpack|model|spm|wasm|tokenizer\.json)(\?|$)/i;

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      // Only clean up older versions of OUR cache. Leave every other
      // cache (e.g. transformers-cache from the library) untouched.
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => k.startsWith("hf-models-") && k !== CACHE_NAME)
          .map((k) => caches.delete(k))
      );
      await self.clients.claim();
    })()
  );
});

function isHfHost(hostname) {
  return HF_HOST_SUFFIXES.some(
    (suffix) => hostname === suffix || hostname.endsWith("." + suffix)
  );
}

function shouldCache(url) {
  if (!isHfHost(url.hostname)) return false;
  // Cache all model payloads + JSON config/tokenizer files needed alongside.
  return (
    CACHEABLE_EXT_RE.test(url.pathname) ||
    /\.json(\?|$)/i.test(url.pathname) ||
    /\/resolve\//.test(url.pathname)
  );
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  let url;
  try {
    url = new URL(req.url);
  } catch {
    return;
  }
  if (!shouldCache(url)) return;

  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(req, { ignoreVary: true });
      if (hit) return hit;

      // Use no-cors so cross-origin redirects (e.g. cas-bridge.xethub.hf.co)
      // still produce a cacheable response. Opaque responses cache fine; the
      // library only needs the bytes.
      let res;
      try {
        res = await fetch(req);
      } catch {
        res = await fetch(req.url, { mode: "no-cors" });
      }

      if (res && (res.ok || res.type === "opaque")) {
        cache.put(req, res.clone()).catch(() => {});
      }
      return res;
    })()
  );
});
