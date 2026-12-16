FROM sinapsis-nvidia:base
ENV CMAKE_ARGS="-DGGML_CUDA=on" \
    FORCE_CMAKE="1" \
    DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:$PATH" \
    UV_HTTP_TIMEOUT=600
RUN apt-get update && apt-get install -y --no-install-recommends git libmagic1 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app/
RUN uv venv -p 3.13 && uv pip install ".[legacy-gradio,inplace]"
