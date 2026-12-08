# Inference API. Runs on any host that takes a Docker image
# (Hugging Face Spaces, Render, Railway, Fly.io, a VPS...).
# Needs ~2 GB RAM to hold all four models; ~1 GB without Qwen.
FROM node:20-slim

# The node image's "node" user is uid 1000 (what Hugging Face Spaces expects).
# Build as that user so we never need a layer-duplicating chown.
RUN mkdir /app && chown node:node /app
USER node
WORKDIR /app
ENV NODE_ENV=production \
    MODEL_CACHE_DIR=/app/models \
    PORT=8787

COPY --chown=node:node package.json package-lock.json ./
RUN npm ci --omit=dev

COPY --chown=node:node src ./src

# Bake the model weights into the image so a cold start doesn't re-download.
RUN node -e "import('./src/engine.js').then(e => e.warmup([ \
      'Xenova/distilgpt2', \
      'HuggingFaceTB/SmolLM2-135M-Instruct', \
      'onnx-community/Qwen2.5-0.5B-Instruct', \
      'Xenova/distilbert-base-uncased-finetuned-sst-2-english']).then(e.warmTokenizers))"

EXPOSE 8787
CMD ["node", "src/server.js"]
