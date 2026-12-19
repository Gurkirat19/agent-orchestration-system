# Stage 1: build the React frontend (React Bits components, see
# frontend/ATTRIBUTION.md) so the image serves frontend/dist same-origin.
FROM node:22-alpine AS frontend-build
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend, non-root.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && useradd --system --uid 10001 --home /app appuser
COPY app ./app
COPY --from=frontend-build /build/dist ./frontend/dist
COPY frontend/ATTRIBUTION.md frontend/LICENSE-react-bits.md ./frontend/
RUN mkdir -p data && chown -R appuser:appuser /app
USER appuser
ENV MEMORY_DB_PATH=/app/data/memory.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:${PORT:-8000}/health',timeout=4)"
# Shell form so Render's $PORT is honoured (defaults to 8000 locally).
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
