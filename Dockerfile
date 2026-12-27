FROM python:3.13-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0

RUN apt-get update && apt-get install -y --no-install-recommends \
      aria2 \
      ca-certificates \
      curl \
      gdal-bin \
      libgdal-dev \
      osmium-tool \
      unzip \
      zstd \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY scripts/run_global.sh ./scripts/run_global.sh

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps . \
    && chmod +x /app/scripts/run_global.sh

ENTRYPOINT ["/app/scripts/run_global.sh"]
