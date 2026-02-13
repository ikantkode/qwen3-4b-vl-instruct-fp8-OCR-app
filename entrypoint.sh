#!/bin/bash
set -e

echo "================================================"
echo "  Qwen3-VL-4B-Instruct-FP8 Inference Server"
echo "================================================"
echo ""

# Health check function
check_gpu() {
    echo "Checking GPU availability..."
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
        echo "✓ GPU detected"
    else
        echo "✗ No GPU detected. Make sure nvidia-container-toolkit is installed."
        exit 1
    fi
}

# Function to start vLLM server
start_vllm() {
    echo ""
    echo "Starting vLLM server with Qwen3-VL-4B-Instruct-FP8..."
    echo "Configuration:"
    echo "  - Host: 0.0.0.0"
    echo "  - Port: 8000"
    echo "  - Max Model Length: 8192"
    echo "  - Max Concurrent Sequences: 8"
    echo "  - GPU Memory Utilization: 0.90"
    echo "  - Quantization: FP8 (native model format)"
    echo ""

    vllm serve Qwen/Qwen3-VL-4B-Instruct-FP8 \
        --host 0.0.0.0 \
        --port 8000 \
        --max-model-len 8192 \
        --max-num-seqs 8 \
        --gpu-memory-utilization 0.90 \
        --enable-prefix-caching \
        --trust-remote-code \
        --disable-log-requests
}

# Function to start Streamlit app
start_streamlit() {
    echo ""
    echo "Starting Streamlit test app on port 8501..."
    streamlit run /app/streamlit_app.py \
        --server.port 8501 \
        --server.address 0.0.0.0 \
        --server.headless true \
        --browser.gatherUsageStats false &
    STREAMLIT_PID=$!
    echo "✓ Streamlit started (PID: $STREAMLIT_PID)"
}

# Main execution
check_gpu

# Start Streamlit in background
start_streamlit

# Give Streamlit a moment to start
sleep 2

# Start vLLM server (blocking)
start_vllm
