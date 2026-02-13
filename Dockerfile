# Dockerfile for Qwen3-VL-2B-Instruct-FP8 with vLLM
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-venv \
    python3-pip \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Create virtual environment
RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install vLLM with CUDA support (latest version for Qwen3-VL support)
RUN pip install --no-cache-dir --upgrade "vllm>=0.7.0"

# Install additional dependencies for Qwen3-VL
RUN pip install --no-cache-dir --upgrade \
    "transformers>=4.48.0" \
    accelerate \
    qwen-vl-utils>=0.0.14 \
    pillow \
    fastapi \
    uvicorn[standard] \
    pydantic

# Install Streamlit and its dependencies for the test app
RUN pip install --no-cache-dir \
    streamlit \
    requests \
    openai \
    pymupdf \
    pymupdf-fonts

# Create directory for model cache
RUN mkdir -p /root/.cache/huggingface

# Copy application files
COPY entrypoint.sh /app/
COPY streamlit_app.py /app/
COPY config.toml /app/

# Make entrypoint executable
RUN chmod +x /app/entrypoint.sh

# Expose ports
# 8000: vLLM API
# 8501: Streamlit
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Set entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]
