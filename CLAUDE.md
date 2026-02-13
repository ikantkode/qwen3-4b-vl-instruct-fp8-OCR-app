# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a production-ready Docker deployment for **Qwen3-VL-4B-Instruct-FP8** vision-language model on L40S GPU infrastructure. The system uses vLLM for high-throughput inference and Streamlit for a web-based testing interface.

**Model**: Qwen/Qwen3-VL-4B-Instruct-FP8 (4B parameters, FP8 quantized)
**Inference Engine**: vLLM 0.7.0+
**Primary Use Cases**: OCR, document analysis, construction drawing analysis, technical diagram understanding

## Architecture

### Service Components

1. **vLLM Inference Server** (Port 8000)
   - OpenAI-compatible REST API
   - Handles concurrent inference using continuous batching
   - Serves the vision-language model

2. **Streamlit Test Console** (Port 8501)
   - Web UI for testing model capabilities
   - Supports single image and multi-page PDF processing
   - Provides batch processing with up to 8 concurrent page requests

3. **Entry Point Script** (`entrypoint.sh`)
   - GPU availability check
   - Starts vLLM server (blocking, primary process)
   - Starts Streamlit app (background)

### Key Configuration Files

- **`entrypoint.sh`**: Defines vLLM launch parameters (model config, performance tuning)
- **`docker-compose.yml`**: Container orchestration, GPU reservations, volume mounts
- **`config.toml`**: vLLM engine/server configuration (can be used instead of CLI args)
- **`streamlit_app.py`**: Web interface with PDF batch processing logic
- **`quick-start.sh`**: Automated setup and health check script

### vLLM Batching Architecture

The system uses vLLM's continuous batching with `max_num_seqs=8`:
- vLLM can process up to 8 requests concurrently
- The Streamlit app uses `ThreadPoolExecutor` with `max_workers=8` for PDF pages
- For Laravel/external integration, send up to 8 concurrent HTTP requests for optimal throughput
- Additional requests are queued and processed as slots become available

## Common Development Commands

### Build and Run

```bash
# Automated setup (recommended for first-time deployment)
./quick-start.sh

# Manual build and start
docker-compose up -d --build

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Restart services
docker-compose restart
```

### Testing and Health Checks

```bash
# Check vLLM server health
curl http://localhost:8000/health

# View available models
curl http://localhost:8000/v1/models

# Test API with image (base64 encoded)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-VL-4B-Instruct-FP8",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": "Describe this image"}
      ]
    }],
    "max_tokens": 2048
  }'

# API documentation
# Open in browser: http://localhost:8000/docs
```

### GPU Monitoring

```bash
# From host
nvidia-smi

# From inside container
docker exec qwen3-vl-4b-instruct nvidia-smi

# Continuous GPU monitoring
nvidia-smi dmon -s u -d 1

# Check GPU utilization
docker exec qwen3-vl-4b-instruct nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
```

### Debugging

```bash
# Shell into container
docker exec -it qwen3-vl-4b-instruct bash

# Check vLLM logs specifically
docker-compose logs -f qwen-vllm

# Restart just the vLLM service
docker-compose restart qwen-vllm
```

## Configuration Parameters

### Critical vLLM Parameters (in `entrypoint.sh`)

| Parameter | Current Value | Description |
|-----------|---------------|-------------|
| `--max-model-len` | 8192 | Context window (max input+output tokens) |
| `--max-num-seqs` | 8 | Max concurrent sequences (batch size) |
| `--gpu-memory-utilization` | 0.90 | GPU VRAM fraction to use |
| `--enable-prefix-caching` | enabled | Caches repeated prompt prefixes |
| `--trust-remote-code` | enabled | Required for Qwen3-VL |

### Tuning Guidelines

**For longer contexts** (e.g., large documents):
- Increase `--max-model-len` to 32768 or 131072 (max for Qwen3-VL)
- Trade-off: More VRAM usage, potentially lower throughput

**For higher throughput**:
- Keep `max_num_seqs=8` (optimal for 4B-FP8 model)
- Use external queueing (Laravel queues, Redis)

**For memory-constrained GPUs**:
- Reduce `--gpu-memory-utilization` to 0.75
- Reduce `--max-num-seqs` to 4
- Reduce `--max-model-len` to 4096

### Environment Variables (.env.example)

```bash
# Required for gated models
HF_TOKEN=your_token_here

# vLLM tuning (override entrypoint.sh defaults if needed)
VLLM_GPU_MEMORY_UTILIZATION=0.85
VLLM_MAX_MODEL_LEN=8192
VLLM_MAX_NUM_SEQS=8
```

## API Integration Patterns

### OpenAI-Compatible API Format

The vLLM server exposes an OpenAI-compatible endpoint at `/v1/chat/completions`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy-key"  # vLLM doesn't require real key
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-VL-4B-Instruct-FP8",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KG..."}},
            {"type": "text", "text": "Extract all text from this document"}
        ]
    }],
    max_tokens=2048,
    temperature=0.1,
)
```

### Laravel Integration Pattern

For batch PDF processing with Laravel:

1. **Chunk pages into batches of 8** (matching `max_num_seqs`)
2. **Send 8 concurrent HTTP requests** using Laravel HTTP pool
3. **Queue additional batches** on Redis
4. **Implement retry logic** for 429/5xx errors

Example Laravel integration is documented in `LARAVEL_INTEGRATION.md`.

### Token Budget Considerations

For the default 8192 token context:
- **Vision tokens**: 3000-5000 tokens (depending on image size)
- **Prompt tokens**: 500-1000 tokens
- **Output tokens**: 2048-4096 tokens (configurable)
- **Total per request**: ~6000-8000 tokens

Images larger than 2048px are automatically resized in `streamlit_app.py` to fit the context window.

## Troubleshooting

### Model Won't Load

**Symptom**: Container exits immediately, logs show "CUDA out of memory"

**Solutions**:
1. Reduce `--gpu-memory-utilization` to 0.75
2. Reduce `--max-num-seqs` to 4
3. Verify GPU has at least 24GB VRAM (L40S recommended: 48GB)

### Degenerate Output ("!!!" characters)

**Cause**: FP8 kernel instability (should be rare with FP8-quantized Qwen3-VL-4B)

**Solution**: Already mitigated by using native FP8 model. If issues persist, consider using non-quantized variant.

### Slow First Inference

**Expected**: First request takes 30-60 seconds for model loading and compilation

**Solution**: Model stays cached in GPU memory after first load. Subsequent requests are fast (2-7s for typical images).

### Connection Refused

```bash
# Check if container is running
docker ps | grep qwen

# Check port bindings
docker port qwen3-vl-4b-instruct

# Test from inside container
docker exec qwen3-vl-4b-instruct curl http://localhost:8000/health
```

## Performance Benchmarks (L40S 48GB)

| Task | Image Size | Latency (P50) | Latency (P95) |
|------|------------|---------------|---------------|
| OCR | 1MP | 2-4s | 5-8s |
| Construction Drawing | 4MP | 4-7s | 9-12s |
| Multi-page PDF (8 pages) | 2-3 MP avg | 8-15s | 15-25s |

**Throughput**: ~12-24 pages/minute with 8 concurrent requests

## Production Deployment Considerations

1. **Security**: Put nginx/traefik in front, add authentication, use TLS
2. **Network**: Use Tailscale VPN for private access, restrict ports with firewall
3. **Monitoring**: Enable Prometheus metrics, monitor GPU temperature and API latency
4. **Resource Limits**: Add memory limits to docker-compose.yml
5. **Model Persistence**: HuggingFace cache is persisted in Docker volume
