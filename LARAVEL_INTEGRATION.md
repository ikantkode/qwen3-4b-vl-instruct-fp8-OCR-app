# Laravel Integration Guide for Qwen3-VL Batch Processing

## vLLM Configuration & Limits

Based on your current `docker-compose.yml` configuration:

```yaml
environment:
  - max_num_seqs=8  # Can process 8 concurrent requests
  - max_model_len=8192  # Context window size
  - gpu_memory_utilization=0.85  # VRAM headroom
```

### Key Limits

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Concurrent Requests** | 8 | `max_num_seqs` - max simultaneous sequences |
| **Context Window** | 8192 tokens | `max_model_len` - max input + output tokens |
| **Image Token Budget** | ~4000-6000 tokens | Depends on image size (vision tokens) |
| **Output Tokens** | 2048-4096 | Configurable per request |

### Token Budget Breakdown (per page)

For a **2048x max document**:
- ~3000-5000 vision tokens (large page images)
- ~500-1000 prompt tokens
- ~2048 output tokens
- **Total: ~6000-8000 tokens** ✅ Fits in 8192 context

## Laravel Integration Pattern

### 1. Job Dispatcher (Queue All Pages)

```php
use Illuminate\Bus\Batchable;
use Illuminate\Support\Collection;

class ProcessPdfJob implements ShouldQueue
{
    public function __construct(
        public string $pdfPath,
        public string $prompt,
        public int $maxTokens = 2048,
    ) {}

    public function handle(): void
    {
        // Convert PDF to images
        $pages = $this->convertPdfToImages($this->pdfPath);

        // Chunk into batches of 8 (vLLM's max_num_seqs)
        $batches = $pages->chunk(8);

        foreach ($batches as $batch) {
            // Dispatch batch job
            ProcessPdfBatch::dispatch($batch, $this->prompt, $this->maxTokens);
        }
    }

    protected function convertPdfToImages(string $path): Collection
    {
        // Use Spatie\PdfToImage or similar
        // Returns collection of base64 images with metadata
    }
}
```

### 2. Batch Processing Job (Concurrent HTTP Requests)

```php
use Illuminate\Bus\Batch;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Str;

class ProcessPdfBatch implements ShouldQueue
{
    private const string $API_URL = 'http://10.x.x.2:8000/v1/chat/completions';
    private const int $MAX_CONCURRENT = 8; // Match vLLM's max_num_seqs

    public function __construct(
        public Collection $pages,
        public string $prompt,
        public int $maxTokens = 2048,
    ) {}

    public function handle(): void
    {
        // Process all pages concurrently using Laravel's HTTP pool
        $responses = Http::pool($this->MAX_CONCURRENT)
            ->timeout(60)
            ->withHeaders([
                'Content-Type' => 'application/json',
            ])
            ->pool(function ($pool) {
                return $this->pages->map(function ($page) use ($pool) {
                    return $pool->async(function () use ($page) {
                        return $this->processPage($page);
                    });
                })->toArray();
            });

        // Wait for all to complete and collect results
        $results = collect($responses)->map->wait()->toArray();

        // Store results
        foreach ($results as $result) {
            $this->storeResult($result);
        }
    }

    protected function processPage(array $page): array
    {
        $response = Http::timeout(60)->post($this->API_URL, [
            'model' => 'Qwen/Qwen3-VL-2B-Instruct-FP8',
            'messages' => [
                [
                    'role' => 'user',
                    'content' => [
                        [
                            'type' => 'image_url',
                            'image_url' => ['url' => "data:image/png;base64,{$page['base64']}"]
                        ],
                        [
                            'type' => 'text',
                            'text' => $this->prompt
                        ]
                    ]
                ]
            ],
            'max_tokens' => $this->maxTokens,
            'temperature' => 0.1,
        ])->throw()->json();

        return [
            'page_num' => $page['num'],
            'success' => true,
            'text' => $response['choices'][0]['message']['content'],
            'tokens_used' => $response['usage']['total_tokens'] ?? null,
            'time_elapsed' => microtime(true) - $page['start_time'],
        ];
    }

    protected function storeResult(array $result): void
    {
        // Save to database
        DocumentPageResult::updateOrCreate(
            ['document_id' => $this->documentId, 'page_num' => $result['page_num']],
            [
                'extracted_text' => $result['text'],
                'tokens_used' => $result['tokens_used'],
                'processing_time_ms' => ($result['time_elapsed'] * 1000),
                'status' => $result['success'] ? 'completed' : 'failed',
            ]
        );
    }
}
```

### 3. Laravel Queue Configuration

Ensure your queue worker can handle concurrent HTTP requests:

```php
// config/queue.php
'connections' => [
    'redis' => [
        'driver' => 'redis',
        'queue' => env('REDIS_QUEUE', 'default'),
    ],
],

// config/horizon.php (if using Laravel Horizon)
'environments' => [
    'production' => [
        'supervisor-1' => [
            'maxProcesses' => 10, // Can run 10 jobs = 80 concurrent page requests
            'balance' => 'max',
        ],
    ],
],
```

## Scaling & Throughput

### Single L40S GPU (46GB VRAM)

| Metric | Value |
|--------|-------|
| **Concurrent Pages** | 8 (max_num_seqs) |
| **Pages/Minute** | ~12-24 (depends on complexity) |
| **Hourly Capacity** | ~720-1440 pages |

### Multi-GPU Scaling

For multiple GPUs:

```yaml
# docker-compose.yml (multi-gpu)
services:
  qwen3-vl-2b-fp8:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all  # Use all available GPUs
              capabilities: [gpu]
```

Each additional GPU:
- Doubles throughput
- Requires separate API endpoint/port
- Load balance across GPUs

## Error Handling & Retry Logic

```php
try {
    $response = $this->processPage($page);
} catch (RequestException $e) {
    // Rate limiting or server busy
    if ($e->response?->status() === 429) {
        // Retry after 30 seconds
        $this->release(30);
        return;
    }

    // Server error - retry
    if ($e->response?->status() >= 500) {
        $this->release(15);
        return;
    }

    // Client error (400, 422) - don't retry
    Log::error('Processing failed', [
        'page' => $page['num'],
        'error' => $e->getMessage(),
    ]);

    $this->fail();
}
```

## Monitoring & Metrics

### Track These Metrics

1. **GPU Utilization**: Target 60-80%
   ```bash
   docker exec qwen3-vl-2b-fp8 nvidia-smi --query-gpu=utilization.gpu --format=csv
   ```

2. **Request Latency**: P50, P95, P99
   ```php
   Log::info('Page processed', [
       'page' => $page['num'],
       'time_ms' => $result['time_elapsed'] * 1000,
   ]);
   ```

3. **Token Usage**: Ensure staying under 8192
   ```php
   if ($result['tokens_used'] > 7500) {
       Log::warning('High token usage', ['tokens' => $result['tokens_used']]);
   }
   ```

4. **Queue Depth**: Monitor Laravel queue size
   ```bash
   redis-cli --scan --pattern 'queues:*' | wc -l
   ```

## Cost Optimization

### On-Demand Scaling

```php
// After hours: reduce workers
// config/horizon.php
'after-hours' => [
    'supervisor-1' => ['maxProcesses' => 2], // 16 concurrent
],

// Business hours: full capacity
'business-hours' => [
    'supervisor-1' => ['maxProcesses' => 10], // 80 concurrent
],
```

### Spot Instances

If using cloud GPUs:
- Spot instances: 60-70% cheaper
- Auto-retry logic essential
- Queue jobs persist across instance restarts

## Production Checklist

- [ ] HuggingFace token configured for model download
- [ ] Tailscale VPN for secure Laravel ↔ GPU server communication
- [ ] Queue workers configured with appropriate timeouts
- [ ] GPU monitoring enabled (Prometheus/Grafana)
- [ ] Rate limiting configured on Laravel side
- [ ] Dead letter queue for failed jobs
- [ ] Database indexes on document_id, page_num
- [ ] Scheduled cleanup for old temporary files
- [ ] Health check endpoint monitored (Uptime/Ping)

## Quick Test Command

```bash
# Test single page from Laravel
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-VL-2B-Instruct-FP8",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg..."}},
        {"type": "text", "text": "Extract all text"}
      ]
    }],
    "max_tokens": 2048,
    "temperature": 0.1
  }'
```
