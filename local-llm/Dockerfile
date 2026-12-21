# CUDA 13 cannot compile sm_70. Keep CUDA 12.8 and explicit Volta target.
FROM node:22.22.0-bookworm-slim AS node
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG ENGINE_REF=72a4b69840ced9fa8082673c69bc365b9d041586
ARG BUILD_JOBS=2
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates cmake ninja-build gcc-14 g++-14 python3 python3-venv curl pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm
RUN git clone https://github.com/andreasknopke/bwe-V100-engine.git /opt/engine \
    && cd /opt/engine && git checkout --detach ${ENGINE_REF} && git submodule update --init --recursive \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70-real -DGGML_NATIVE=OFF \
       -DGGML_CUDA_CUB_3DOT2=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
       -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
       -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
       -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build build --target llama-server -j ${BUILD_JOBS}
WORKDIR /opt/stack
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY . .
ENV PATH="/opt/stack/node_modules/.bin:${PATH}" HOME=/state/home \
    PI_CODING_AGENT_DIR=/state/agent HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 PI_OFFLINE=1 LLAMA_CACHE=/tmp/llama-cache
WORKDIR /work
CMD ["python3", "/opt/stack/python/serve.py"]
