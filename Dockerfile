# klein-cpu : FLUX.2 Klein 4B + stable-diffusion.cpp (CPU) + MCP server
# Build:  docker build -t klein-cpu .
# Run MCP: docker compose up
# Gen:     docker compose run --rm gen "prompt" portrait

FROM debian:bookworm-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Hash complet obligatoire pour un fetch shallow (un short SHA n'est pas une ref distante)
ARG SD_COMMIT=400a53052b71177602590abfb33f8a39829d7d0a
WORKDIR /src

COPY patches/klein-min-tokens.patch /tmp/klein-min-tokens.patch

# AVX2 portable (pas GGML_NATIVE) : l'image tourne sur n'importe quel hote AVX2,
# y compris une VM Proxmox type=host ou un i5-9500.
RUN git init \
    && git remote add origin https://github.com/leejet/stable-diffusion.cpp \
    && git fetch --depth 1 origin "${SD_COMMIT}" \
    && git checkout FETCH_HEAD \
    && git submodule update --init --recursive --depth 1 \
    && git apply /tmp/klein-min-tokens.patch \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
         -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    && cmake --build build --target sd-cli -j"$(nproc)"

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates python3 python3-pip python3-venv \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir "mcp>=1.0.0"

WORKDIR /app

COPY --from=build /src/build/bin/sd-cli /usr/local/bin/sd-cli
COPY image-cpu.sh mcp_server.py /app/
COPY patches /app/patches

RUN chmod +x /app/image-cpu.sh /usr/local/bin/sd-cli \
    && mkdir -p /data/models/loras /data/out

ENV BASE=/data \
    BIN=/usr/local/bin/sd-cli \
    MODEL=klein \
    TOKENS=64 \
    STEPS=3 \
    FA=1 \
    PYTHONUNBUFFERED=1 \
    SD_KLEIN_MIN_TOKENS=64 \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores

VOLUME ["/data/models", "/data/out"]

ENTRYPOINT ["python3", "/app/mcp_server.py"]
