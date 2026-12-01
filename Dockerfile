# One container: builds the React UI, then serves UI + PyTorch API with gunicorn.
# Works on Hugging Face Spaces (Docker SDK), Render, Railway, Fly.io.

# ---- 1. build frontend ----
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- 2. python runtime ----
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PORT=7860
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user app.py model.py generator_weights.pth ./
COPY --chown=user samples ./samples
COPY --chown=user --from=web /web/dist ./frontend/dist
USER user
EXPOSE 7860
CMD gunicorn app:app --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120
