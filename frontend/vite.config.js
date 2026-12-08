import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev, "/api" is proxied to the backend (npm run dev:backend), so the
// frontend needs no VITE_API_URL locally. In production, set VITE_API_URL to
// the deployed backend's URL.
const BACKEND = process.env.BACKEND_URL || "http://localhost:8787";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5175,
    strictPort: true,
    proxy: { "/api": { target: BACKEND, changeOrigin: true } },
  },
  preview: {
    proxy: { "/api": { target: BACKEND, changeOrigin: true } },
  },
});
