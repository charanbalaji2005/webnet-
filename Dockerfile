# syntax=docker/dockerfile:1
# --- build the Go crawler (standard library only) ---------------------------------
FROM golang:1.24-bookworm AS crawler
WORKDIR /src
COPY crawler/ ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/webnet-crawler .

# --- runtime --------------------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    WEBNET_MODEL_DIR=/models/base WEBNET_INDEX_DIR=/data/index
RUN useradd --create-home --uid 1000 webnet
WORKDIR /app
COPY requirements.lock requirements.txt pyproject.toml README.md LICENSE ./
# CPU wheels by default; for CUDA images base on nvidia/cuda and drop the index URL.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt
COPY webnet/ ./webnet/
COPY configs/ ./configs/
RUN pip install --no-deps .
COPY --from=crawler /out/webnet-crawler /app/crawler/webnet-crawler
USER webnet
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/v1/health')"
CMD ["webnet", "serve", "--host", "0.0.0.0", "--port", "8000"]
