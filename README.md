# LLM Playground

```
frontend/   React + Vite app (static site). Calls the backend for all model work.
backend/    Node inference API. Runs the HuggingFace models with transformers.js.
```

The frontend is a thin static site (~280 KB). It sends every tokenize, generate,
classify and preload request to the backend and streams the tokens back. The
browser never downloads a model or runs inference, so the app runs on any
phone, laptop or browser.

## Run locally

```bash
npm run install:all
npm run dev:backend    # http://localhost:8787
npm run dev:frontend   # http://localhost:5175 (proxies /api to the backend)
```

## Deploy

Full guide: [DEPLOYMENT.md](DEPLOYMENT.md).

**Backend**: any host that runs a Docker image and has at least 2 GB of RAM
(Hugging Face Spaces, Render, Railway, Fly.io or a VPS). Build from `backend/`.
The model weights are included in the image.

- Set `CORS_ORIGINS` to your frontend URL, e.g. `https://your-app.vercel.app`.
- On Hugging Face Spaces, `backend/README.md` already sets the port. Push `backend/` as the Space's root.
- See `backend/.env.example` for limits (concurrency, rate limit, max tokens).

**Frontend** (Vercel, Netlify or Cloudflare Pages):

- Set the project root directory to `frontend`.
- Set the environment variable `VITE_API_URL` to the backend URL (no trailing slash).

## API

| Method | Path            | Body                                                       |
| ------ | --------------- | ---------------------------------------------------------- |
| GET    | `/api/health`   | —                                                          |
| POST   | `/api/generate` | `{ modelId, dtype, chat, prompt, params, capture }`        |
| POST   | `/api/classify` | `{ modelId, dtype, text }`                                 |
| POST   | `/api/preload`  | `{ modelId, dtype, kind }`                                 |
| POST   | `/api/tokenize` | `{ models: [id], texts: [string] }` → plain JSON `{ results }` |

The generate, classify and preload endpoints stream newline-delimited JSON: `progress`, `ready`, `token`,
`snapshot`, then `done` or `error`. Closing the connection cancels the request.
