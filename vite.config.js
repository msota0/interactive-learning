import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Cross-origin isolation lets the inference worker use SharedArrayBuffer, which
// unlocks multi-threaded WASM (a big speedup on the WASM fallback path) and is
// required for some WebGPU paths. COEP "credentialless" keeps cross-origin
// model downloads from the HuggingFace CDN working without needing CORP headers
// on those responses. Apply the same headers to dev and `vite preview`.
//
// NOTE for production: your host must send these same two headers, or the app
// silently drops to single-threaded WASM (still works, just slower).
const isolationHeaders = (_req, res, next) => {
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "credentialless");
  next();
};

const crossOriginIsolation = {
  name: "cross-origin-isolation",
  configureServer(server) {
    server.middlewares.use(isolationHeaders);
  },
  configurePreviewServer(server) {
    server.middlewares.use(isolationHeaders);
  },
};

export default defineConfig({
  plugins: [react(), crossOriginIsolation],
  server: { port: 5175, strictPort: true },
  worker: { format: "es" },
});
