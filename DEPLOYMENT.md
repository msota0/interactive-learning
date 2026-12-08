# Deployment Guide

Everything you need to deploy the LLM Playground, check that it works, and fix
it when it doesn't.

---

## 1. How the pieces fit

```
 Visitor's browser                 Your frontend host            Your backend host
 ─────────────────                 ──────────────────            ─────────────────
 loads the page        ───────▶   frontend/  (static files)
                                   Vercel / Netlify / CF Pages

 clicks "Generate"     ──── POST /api/generate ──────────────▶  backend/  (Node + models)
                       ◀─── tokens streamed back one by one ──  Docker: HF Spaces / Render /
                                                                 Fly.io / Railway / VPS
```

- **frontend/** is a static React site (~280 KB). It does no model work at all,
  not even tokenizing. It doesn't ship transformers.js.
- **backend/** is a Node server that keeps the four models (and their
  tokenizers) in memory and runs them.
- If the backend can't be reached, the page shows an error ("can't reach the
  model server"). It never falls back to the visitor's device.

**Deploy order: backend first, then frontend.** The frontend needs the backend's
URL at build time.

---

## 2. Before you start (checklist)

- [ ] Code is committed and pushed to GitHub (both hosts deploy from the repo).
- [ ] `npm run install:all` works locally.
- [ ] Locally, `npm run dev:backend` + `npm run dev:frontend` work and the
      "Under the hood" tab generates text.
- [ ] You've picked a backend host with **at least 2 GB of RAM** (see section 3).
- [ ] You know your frontend's final URL (e.g. `https://your-app.vercel.app`) for `CORS_ORIGINS`.

---

## 3. Backend

### Hardware it needs

| Resource | Minimum | Recommended | Why |
| -------- | ------- | ----------- | --- |
| RAM      | 2 GB    | 4 GB        | All four models loaded take about 1.2 GB, plus Node and working memory. Without Qwen, about 1 GB is enough. |
| CPU      | 1 vCPU  | 2–4 vCPU    | Generation speed scales with cores. `MAX_CONCURRENT` should be about `vCPUs ÷ 2`. |
| Disk     | 3 GB    | 3 GB        | The Docker image is about 2.15 GB (1.2 GB of it is model weights). |
| GPU      | none    | none        | CPU is fine for models this small. |

> Free tiers with 512 MB of RAM (e.g. Render's free web service) are **too small**.
> The server will crash with "out of memory" when Qwen loads.

### Option A: Hugging Face Spaces (free, good fit)

The free "CPU basic" Space hardware has more than enough RAM. Free Spaces go to
sleep after a period of no traffic, and the first request afterwards waits for a
restart (about 30 to 60 seconds). Check HF's current limits when you deploy.

1. Go to huggingface.co → **New Space** → SDK: **Docker** → **Blank** → hardware: **CPU basic**.
2. The Space is a git repo, and its root must be the contents of `backend/`.
   From the project root:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git subtree push --prefix backend space main
   ```
   (When git asks for a password, use an HF **access token** with write permission.)
3. `backend/README.md` already includes the header Spaces needs (`sdk: docker`,
   `app_port: 8787`). You don't need to set `PORT`.
4. In the Space → **Settings → Variables and secrets**, add `CORS_ORIGINS` (see section 5).
5. Wait for the build to finish (the logs show `[server] listening on :8787`).
   Your backend URL is `https://<your-username>-<space-name>.hf.space`.

To redeploy after backend changes, run the same `git subtree push` command again.

### Option B: Render / Railway / Fly.io (paid, always on)

All three build straight from the Dockerfile:

| Setting            | Value |
| ------------------ | ----- |
| Root directory     | `backend` |
| Build type         | Dockerfile (`backend/Dockerfile`) |
| Port               | `8787` (or set `PORT` to what the host expects) |
| Health check path  | `/api/health` |
| Instance size      | 2 GB RAM or more |
| Env vars           | `CORS_ORIGINS`, plus any from section 5 |

Pick a plan that **doesn't sleep**, or the first visitor after a quiet period
waits for a restart.

### Option C: your own server (VPS)

```bash
cd backend
docker build -t llm-playground-backend .
docker run -d --restart unless-stopped -p 8787:8787 \
  -e CORS_ORIGINS=https://your-app.vercel.app \
  --name llm-backend llm-playground-backend
```

Put it behind HTTPS (Caddy or nginx + Let's Encrypt). The frontend is served over
HTTPS, so browsers **block** calls to a plain `http://` backend. If you use
nginx, turn off buffering for `/api/` (`proxy_buffering off;`), or tokens
arrive all at once instead of streaming.

### Check the backend works

```bash
curl https://YOUR-BACKEND/api/health
# → {"ok":true,"backend":"server-cpu","loaded":[...],"queue":{...}}

curl -N -X POST https://YOUR-BACKEND/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"modelId":"HuggingFaceTB/SmolLM2-135M-Instruct","dtype":"q8","chat":true,"prompt":"Hi!","params":{"maxNewTokens":20}}'
# → lines of {"type":"token",...} ending with {"type":"done",...}
```

---

## 4. Frontend

### Vercel

1. Project → **Settings → General → Root Directory** = **`frontend`**.
   **Required.** The app moved into `frontend/`, so builds fail without this.
2. Framework preset: **Vite** (build `npm run build`, output `dist`). Usually detected automatically.
3. **Settings → Environment Variables**:
   `VITE_API_URL` = `https://YOUR-BACKEND` (**no trailing slash**) for Production (and Preview if you want).
4. **Redeploy.** See the warning below.

No special headers or `vercel.json` are needed: the frontend is plain static files.

### Netlify / Cloudflare Pages

- Base directory: `frontend` · Build command: `npm run build` · Publish directory: `frontend/dist`
- Add the same `VITE_API_URL` variable.

> ⚠️ **`VITE_*` variables are baked in at build time.** Changing `VITE_API_URL` in
> the dashboard does nothing until you **redeploy**. The same applies if the
> backend URL ever changes.

---

## 5. Environment variables

### Backend (set on the backend host)

| Variable           | Default | What it does |
| ------------------ | ------- | ------------ |
| `CORS_ORIGINS`     | `*`     | Which sites may call the API. **Set this in production** to your frontend URL(s), comma-separated, e.g. `https://your-app.vercel.app,https://yourdomain.com`. Exact match: include `https://`, no trailing slash. |
| `PORT`             | `8787`  | Port to listen on. Some hosts set this for you. |
| `MAX_CONCURRENT`   | `2`     | Jobs running at once. Extra requests wait in line. About `vCPUs ÷ 2`. |
| `MAX_QUEUE`        | `20`    | Maximum number of requests waiting. Beyond this, requests get "server is busy" (503). |
| `RATE_PER_MIN`     | `30`    | Requests per minute per IP address (429 once exceeded). |
| `TOKENIZE_RATE_PER_MIN` | `240` | Per-IP limit for `/api/tokenize` (the live token demos call it as people type). |
| `MAX_NEW_TOKENS`   | `512`   | Hard cap on response length, whatever the page asks for. |
| `MAX_PROMPT_CHARS` | `4000`  | Longer prompts are truncated. |
| `DEVICE`           | `cpu`   | `cuda` only on a Linux server with an NVIDIA GPU. |
| `WARMUP_MODELS`    | (empty) | Model ids to load into memory at startup, so the first request isn't slow. Example: `onnx-community/Qwen2.5-0.5B-Instruct` |
| `ALLOWED_MODELS`   | the 4 app models | Only these models can be loaded. |
| `MODEL_CACHE_DIR`  | `/app/models` in Docker | Where the model weights are stored. |

### Frontend (set on the frontend host, then **redeploy**)

| Variable              | Default | What it does |
| --------------------- | ------- | ------------ |
| `VITE_API_URL`        | unset   | Backend URL, **required in production**. Unset = requests go to `/api` on the frontend's own domain, which only works if you proxy that to the backend. |

In local dev, leave `VITE_API_URL` empty: Vite proxies `/api` to
`http://localhost:8787` (override with `BACKEND_URL=...`).

---

## 6. After deploying: confirm it's really using the backend

1. Open the site → **Under the hood** tab. The status line should say
   *"🖥️ This device: models run on the server, so any device works."*
2. Generate something. In DevTools → **Network**, you should see a request to
   `YOUR-BACKEND/api/generate`, and **no** downloads of `.onnx` files from huggingface.co.
3. Try it on a phone. There should be no "heavy for this device" warnings.

If Section 1 says "Couldn't reach the tokenizer", the frontend can't talk to
the backend. See section 8.

---

## 7. Capacity, cost and limits

- **Every visitor's generation runs on your server.** Cost depends on instance
  size, not on the number of requests. Nothing is billed per token.
- With `MAX_CONCURRENT=2`, two people generate at once and others see
  *"server busy, you are #N in line…"*. For more simultaneous users, use a
  bigger instance and raise `MAX_CONCURRENT`, or run more instances behind a
  load balancer. Each instance keeps its own models in memory, so plan the RAM
  per instance.
- Qwen is the slowest model. If the server feels sluggish, keep Qwen out of
  `WARMUP_MODELS`, or remove it from `ALLOWED_MODELS` and from `HF_MODELS` in
  `frontend/src/App.jsx`.
- The rate limiter and queue live in memory. They reset on restart and aren't
  shared between instances. That's fine for one instance.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
| ------- | ------------ | --- |
| Vercel build fails: "no package.json" / "Could not find index.html" | Root Directory not set | Set Root Directory to `frontend`. |
| Requests go to `your-site/api/...` and 404 | `VITE_API_URL` missing, or set after the last build | Set it, then **redeploy** the frontend. |
| "can't reach the model server" / "Couldn't reach the tokenizer" | Backend down, asleep, wrong URL, or blocked by CORS | `curl YOUR-BACKEND/api/health`. Check the URL has no trailing slash and starts with `https://`. |
| Console: "blocked by CORS policy" | `CORS_ORIGINS` doesn't exactly match the site's origin | Use the exact origin, e.g. `https://your-app.vercel.app` (scheme included, no trailing `/`). Add preview/custom domains too, or use `*` to test. |
| Console: "Mixed Content" | Backend uses `http://` | Serve the backend over HTTPS. |
| Error "model not allowed: …" | A model was added to the frontend but not the backend | Add it to `ALLOWED_MODELS`. Also add it to the warmup list in `backend/Dockerfile` and rebuild. |
| Error "too many requests" (429) | Rate limit hit | Raise `RATE_PER_MIN` (or `TOKENIZE_RATE_PER_MIN` for the token demos). Behind a proxy, every visitor may share one IP; the server reads `X-Forwarded-For`, which most hosts set. |
| Error "server is busy" (503) | Queue full | Raise `MAX_QUEUE` / `MAX_CONCURRENT` or use a bigger instance. |
| Tokens appear all at once at the end | A proxy is buffering the stream | nginx: `proxy_buffering off;`. The server already sends `X-Accel-Buffering: no`. |
| Backend restarts or crashes when Qwen runs | Out of memory | Use a 2 GB+ instance, or drop Qwen. |
| First request after a while takes ~1 minute | Free host went to sleep | Expected on free tiers. Use an always-on plan, or ping `/api/health` on a schedule. |
| Very slow generation | Too few CPUs, or `MAX_CONCURRENT` too high for the CPU | Lower `MAX_CONCURRENT` or add vCPUs. |

Backend logs: errors are printed as `[server] /api/generate failed: …`. On HF
Spaces, see the **Logs** tab; on other hosts, see the service's log view.

---

## 9. Changing things later

- **Backend code change**: push and redeploy the backend (HF Spaces: `git subtree push --prefix backend space main`).
- **Frontend code change**: push, and Vercel/Netlify rebuild automatically.
- **Add or remove a model**: update all three of these:
  1. `HF_MODELS` (or the classifier id) in `frontend/src/App.jsx`
  2. `ALLOWED_MODELS` default in `backend/src/engine.js` (or the env var)
  3. The warmup list in `backend/Dockerfile`

  Then redeploy both.
- **Move the backend to a new URL**: update `VITE_API_URL` and **redeploy the frontend**.

---

## 10. Test the production setup locally

```bash
# backend exactly as it will run in production
cd backend && docker build -t llm-playground-backend . \
  && docker run --rm -p 8787:8787 llm-playground-backend

# frontend production build pointed at it
cd frontend && npm run build && npm run preview   # preview proxies /api to :8787
# open http://localhost:4173
```

---

## 11. Repo notes

- `frontend/dist/` is gitignored. Hosts build their own.
- `backend/models/` (local model cache) is gitignored and is never committed.
- Don't put secrets in `VITE_*` variables. They end up in the public JavaScript bundle.
