# Qwen3-VL-2B-Instruct-FP8 Deployment

Production-ready Docker deployment of **Qwen3-VL-2B-Instruct-FP8** vision-language model on L40S GPU infrastructure.

## 🚀 Quick Start

### Prerequisites
- Docker Engine 24.0+
- NVIDIA Container Toolkit
- NVIDIA GPU with 16GB+ VRAM (tested on L40S 48GB)
- 8GB+ system RAM
- 30GB+ disk space

### Installation

1. **Clone or copy these files to your server:**
   ```bash
   mkdir -p ~/l40s
   cd ~/l40s
   # Copy Dockerfile, docker-compose.yml, etc. to this directory
   ```

2. **(Optional) Configure environment variables:**
   ```bash
   cp .env.example .env
   nano .env  # Edit configuration
   ```

3. **Build and start the container:**
   ```bash
   docker-compose up -d --build
   ```

4. **Monitor the startup logs:**
   ```bash
   docker-compose logs -f
   ```

5. **Access the services:**
   - **Streamlit Test UI**: http://localhost:8501
   - **vLLM API (OpenAI-compatible)**: http://localhost:8000
   - **API Documentation**: http://localhost:8000/docs
   - **Health Check**: http://localhost:8000/health

## 📊 Services

### vLLM Inference Server (Port 8000)

OpenAI-compatible API for running inference on Qwen3-VL-2B-FP8.

**Configuration:**
- Model: `Qwen/Qwen3-VL-2B-Instruct-FP8`
- Quantization: FP8
- KV Cache: FP16 (workaround for FP8 stability)
- Max Context: 8192 tokens (expandable to 131072)
- Max Concurrent: 8 sequences
- GPU Memory: 85% utilization

**API Usage Example:**
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-VL-2B-Instruct-FP8",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "image_url",
            "image_url": {
              "url": "https://example.com/image.jpg"
            }
          },
          {
            "type": "text",
            "text": "Describe this image"
          }
        ]
      }
    ],
    "max_tokens": 2048
  }'
```

### Streamlit Test Console (Port 8501)

User-friendly web interface for testing the model's capabilities.

**Features:**
- Drag-and-drop image upload
- Pre-configured prompts for common tasks (OCR, document analysis, construction drawings)
- Real-time inference metrics
- Conversation history
- Server health monitoring

## 🔧 Configuration

### vLLM Parameters

Edit the `entrypoint.sh` to modify vLLM parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--max-model-len` | 8192 | Maximum sequence length (tokens) |
| `--max-num-seqs` | 8 | Maximum concurrent requests |
| `--gpu-memory-utilization` | 0.85 | GPU memory fraction to use |
| `--dtype` | fp16 | Data type for inference |
| `--kv-cache-dtype` | fp16 | KV cache data type (workaround) |
| `--quantization` | fp8 | Weight quantization |

### Increasing Context Length

For longer documents, increase `--max-model-len`:
```bash
# In entrypoint.sh, change:
--max-model-len 32768  # 32K tokens
# or
--max-model-len 131072  # 128K tokens (maximum for Qwen3-VL)
```

**Note:** Longer contexts require more VRAM. Monitor GPU usage:
```bash
nvidia-smi dmon -s u -d 1
```

## 📈 Performance Benchmarks

Expected performance on L40S (48GB):

| Document Type | Image Size | Latency (P50) | Latency (P95) |
|---------------|------------|---------------|---------------|
| OCR (text extraction) | 1MP | 2-4s | 5-8s |
| Construction drawing | 4MP | 4-7s | 9-12s |
| Multi-page document | 2-3 images | 8-15s | 15-25s |
| Technical diagram | 2MP | 3-5s | 7-10s |

**Concurrency:** Handles 8 concurrent requests with default settings.

## 🐛 Troubleshooting

### Container Won't Start

```bash
# Check container logs
docker-compose logs -f

# Check GPU availability
docker run --rm --gpus all nvidia/cuda:13.0-base-ubuntu24.04 nvidia-smi

# Verify NVIDIA Container Toolkit
which nvidia-container-toolkit
```

### Out of Memory Errors

**Symptoms:** Container crashes with "CUDA out of memory"

**Solutions:**
1. Reduce `--gpu-memory-utilization` to 0.75
2. Reduce `--max-num-seqs` to 4 or 6
3. Reduce `--max-model-len` to 4096
4. Use smaller image inputs

### Degenerate Output ("!!!" characters)

**Cause:** Known FP8 kernel instability (should be mitigated by FP16 KV-cache workaround)

**Solution:** The workaround is already applied in `entrypoint.sh`. If issues persist:
```bash
# Try disabling quantization entirely
# Remove --quantization fp8 from entrypoint.sh
docker-compose restart
```

### Slow First Inference

**Expected behavior:** First request takes 30-60 seconds for model loading.

**Solution:** Subsequent requests will be fast. The model stays cached in GPU memory.

### Connection Refused

```bash
# Check if container is running
docker ps | grep qwen

# Check port bindings
docker port qwen3-vl-2b-fp8

# Test from inside container
docker exec qwen3-vl-2b-fp8 curl http://localhost:8000/health
```

## 🔐 Security & Production Deployment

### For Production Use

1. **Use API Gateway:**
   - Put nginx/traefik in front of vLLM
   - Add authentication headers
   - Enable TLS/SSL

2. **Network Isolation:**
   - Use Tailscale VPN for private access
   - Restrict ports with firewall rules:
   ```bash
   sudo ufw allow from 10.0.0.0/8 to any port 8000
   ```

3. **Resource Limits:**
   - Add to docker-compose.yml:
   ```yaml
   deploy:
     resources:
       limits:
         memory: 32G
   ```

4. **Monitoring:**
   - Enable Prometheus metrics
   - Set up alerting for GPU temperature
   - Monitor API response times

## 📦 Laravel Integration Example

```php
use Illuminate\Support\Facades\Http;

class QwenVLService
{
    private string $baseUrl;

    public function __construct()
    {
        $this->baseUrl = config('services.qwen_vl.url');
    }

    public function processImage(string $imagePath, string $prompt): array
    {
        $base64Image = base64_encode(file_get_contents($imagePath));

        $response = Http::timeout(60)->post("{$this->baseUrl}/v1/chat/completions", [
            'model' => 'Qwen/Qwen3-VL-2B-Instruct-FP8',
            'messages' => [
                [
                    'role' => 'user',
                    'content' => [
                        [
                            'type' => 'image_url',
                            'image_url' => [
                                'url' => "data:image/png;base64,{$base64Image}"
                            ]
                        ],
                        [
                            'type' => 'text',
                            'text' => $prompt
                        ]
                    ]
                ]
            ],
            'max_tokens' => 2048,
            'temperature' => 0.1,
        ]);

        return $response->json();
    }
}
```

## 📚 Additional Resources

- [Qwen3-VL Documentation](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM OpenAI API](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)

## 📝 License

This deployment configuration is provided as-is. The Qwen3-VL model has its own license terms - please refer to the HuggingFace model card.

---

**Last Updated:** 2025-02-13
**Model Version:** Qwen3-VL-2B-Instruct-FP8
**vLLM Version:** 0.7.3
