# x86 PC with an NVIDIA GPU: docker build -t qualyxus .   (a Jetson uses Dockerfile.jetson)
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app \
    CONFIG_PATH=/app/config.yaml HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY requirements.txt /app/
RUN pip install --require-hashes -r requirements.txt
COPY main.py config.yaml config.360.yaml /app/
COPY src /app/src
# Without root. Bind-mounted data/, models/ and secrets/ must be writable by uid 1000.
RUN useradd --uid 1000 --create-home qualyxus && mkdir -p data models secrets && chown -R qualyxus data models secrets
USER qualyxus
HEALTHCHECK --interval=30s --timeout=20s --start-period=90s --retries=3 CMD ["python", "-m", "src.healthcheck"]
STOPSIGNAL SIGINT
CMD ["python", "main.py"]
