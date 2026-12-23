# Haruhi miner. Pulls jobs from the gateway: no open ports needed.
#
#   docker run -d --name haruhi-miner --restart unless-stopped \
#     -p 127.0.0.1:8765:8765 -v haruhi-miner:/data ghcr.io/haruhi-io/haruhi-miner:testnet
#
# First start downloads the model into /data/models and checks its pinned hash,
# then creates /data/node.json (miner identity) and /data/wallet.json (payouts).

FROM python:3.12-slim-bookworm AS build
ARG TARGETARCH
ARG LLAMA_CPP_PYTHON=0.3.36
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*
# Portable build: never -march=native, or the image would crash on CPUs older
# than the build machine. x86-64 baseline AVX2+FMA (any Intel since 2013 or AMD Zen).
RUN if [ "$TARGETARCH" = "arm64" ]; then \
        export CMAKE_ARGS="-DGGML_NATIVE=OFF -DLLAMA_CURL=OFF"; \
    else \
        export CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF"; \
    fi \
    && pip wheel --no-cache-dir --wheel-dir /wheels "llama-cpp-python==${LLAMA_CPP_PYTHON}"

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl -r requirements.txt && rm -rf /wheels
COPY proto ./proto
COPY miner ./miner
COPY shard ./shard
COPY validator ./validator
COPY wallet ./wallet
COPY chain ./chain
COPY ledger ./ledger
COPY config ./config
RUN useradd --create-home --uid 1000 haruhi && mkdir -p /data/models && chown -R haruhi /data
USER haruhi
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    GATEWAY_URL=https://gateway.haruhi.io,https://gateway2.haruhi.io \
    DATA_DIR=/data \
    MODELS_DIR=/data/models \
    HF_HOME=/data/hf \
    MODEL_ID=tinyllama-1.1b-q4 \
    N_PARALLEL=4 \
    N_CTX=2048 \
    DASHBOARD_HOST=0.0.0.0
# Dashboard. Publish it to this machine only: -p 127.0.0.1:8765:8765
EXPOSE 8765
VOLUME ["/data"]
CMD ["python", "-m", "miner.launch"]
