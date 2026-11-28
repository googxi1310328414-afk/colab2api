# Colab2API — Production Headless Linux Container Image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COLAB2API_HOST=0.0.0.0 \
    COLAB2API_PORT=7860 \
    COLAB2API_ENV=production

# System dependencies for Colab SSH fallback, Git recipes, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy gateway application
COPY main.py /app/main.py
COPY colab2api /app/colab2api
COPY web /app/web
COPY start_gateway.sh /app/start_gateway.sh

# Create non-root runtime user and persistent mount directories
RUN useradd --create-home --shell /bin/bash --uid 1000 colab2api \
    && mkdir -p /app/data/credentials /app/data/sessions /app/data/ssh /app/data/scripts /app/outputs \
    && chmod +x /app/start_gateway.sh \
    && chown -R colab2api:colab2api /app

USER colab2api

EXPOSE 7860
VOLUME ["/app/data", "/app/outputs"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${COLAB2API_PORT:-7860}/health" || exit 1

CMD ["sh", "-c", "exec python main.py --host \"${COLAB2API_HOST:-0.0.0.0}\" --port \"${COLAB2API_PORT:-7860}\""]
