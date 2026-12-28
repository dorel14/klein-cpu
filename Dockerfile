# klein-cpu : FLUX.2 Klein 4B + stable-diffusion.cpp (CPU) + MCP server
# Build:  docker build -t klein-cpu .
# Run MCP: docker compose up
# Gen:     docker compose run --rm klein ./image-cpu.sh gen "prompt" portrait

FROM debian:bookworm-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake g++ curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG SD_COMMIT=400a530
WORKDIR /src

COPY patches/klein-min-tokens.patch /tmp/klein-min-tokens.patch

RUN git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp . \
    && git fetch --depth 1 origin "${SD_COMMIT}" \
    && git checkout "${SD_COMMIT}" \
    && git submodule update --init --recursive --depth 1 \
    && git apply /tmp/klein-min-tokens.patch \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    && cmake --build build --target sd-cli -j"$(nproc)"

# ---------------------------------------------------------------------------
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

# Chemins fixes dans le conteneur (volumes montes sur /data)
ENV BASE=/data \
    BIN=/usr/local/bin/sd-cli \
    MODEL=klein \
    TOKENS=64 \
    STEPS=3 \
    PYTHONUNBUFFERED=1 \
    SD_KLEIN_MIN_TOKENS=64

VOLUME ["/data/models", "/data/out"]

# Par defaut : serveur MCP (stdio). Override pour shell / gen / setup.
ENTRYPOINT ["python3", "/app/mcp_server.py"]
# Exemples d'override :
#   docker run --rm -v ... klein-cpu /app/image-cpu.sh setup
#   docker run --rm -v ... --entrypoint /app/image-cpu.sh klein-cpu gen "prompt" portrait
