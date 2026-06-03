# LinkedIn Article: Serving Gemma 4 (2B) locally on Apple Silicon using vLLM Metal

Here is a draft for a LinkedIn article sharing the setup, performance optimization, and findings.

---

### Title: How I Served Gemma 4 (2B) on my MacBook Pro using vLLM & Apple Silicon (No Cloud GPU Needed!)

Do you really need an A100 or H100 to serve Large Language Models at high throughput? 

For production-scale enterprise workloads, yes. But for local testing, offline agents, and developers prototyping new applications, the answer is a resounding **no**. 

Thanks to Apple's **Unified Memory Architecture (UMA)** and the **MLX** framework, we can now run high-performance **vLLM** inference natively on M-series MacBooks.

Here is how I set up Google’s new **Gemma 4 (E2B-it)** locally using the **vllm-metal** backend, and the memory tuning parameters needed to make it run smoothly on a 16 GB machine. 

---

### The Tech Stack

1. **Model: Google Gemma 4 (E2B-it)**
   A dense 2-billion parameter instruction-tuned model. It packs reasoning capabilities, native function calling, and multimodality into a lightweight footprint—perfect for edge and local developer loops.
   
2. **Inference Engine: vLLM Metal**
   An official community-maintained hardware plugin for the vLLM project. It substitutes standard compute pathways with Apple’s **MLX** framework, compiled directly for the Metal GPU API, allowing native zero-copy memory transfers between CPU and GPU.

---

### The Challenge: Fitting in a 16 GB MacBook Pro

When I first ran `vllm serve google/gemma-4-e2b-it` with a standard configuration, the engine crashed with a memory budget error:

> `ValueError: Paged attention: not enough Metal memory for KV cache. usable_metal=10.17GB, model_memory=9.26GB, overhead=2.32GB, kv_budget=-1.41GB.`

On a 16 GB MacBook, macOS caps the maximum memory allocated to the Metal GPU at **12.71 GB**. Because the model weights take **9.26 GB** and vLLM allocates **2.32 GB** of overhead (planning memory tracking tables for a massive default context window), the remaining budget for the Key-Value (KV) cache fell below zero.

---

### The Mitigation: High-Performance Tuning

To resolve this bottleneck, we implemented two key adjustments:

1. **Maximized Usable GPU RAM**: We increased the memory fraction variable to `VLLM_METAL_MEMORY_FRACTION=0.95`. This raised the usable memory threshold to **12.07 GB**.
2. **Restricted Context Length**: By passing the `--max-model-len 2048` parameter, we limited the maximum context window size for local generation. This drastically shrank the internal planning overhead (reducing it below the default 2.32 GB), leaving a healthy positive budget for the active KV cache.

The final execution command:
```bash
export VLLM_METAL_MEMORY_FRACTION=0.95
vllm serve ./models/gemma-4-e2b-it \
    --served-model-name google/gemma-4-e2b-it \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 2048 \
    --enable-prefix-caching \
    --trust-remote-code
```

---

### The Killer Feature: Automatic Prefix Caching (APC)

By adding `--enable-prefix-caching`, the server caches the KV cache of prompt prefixes (such as shared system prompts or multi-turn chat history). 

In our testing, once a user or agent submits a query sharing the same system instructions, vLLM skips the compute-bound prefill phase entirely by reading the prefix from memory. This cuts prompt processing latency down to near-zero, enabling snappy, conversational responsiveness.

---

### Results & Takeaway

With the server running natively on macOS, we queried the OpenAI-compatible endpoint using the standard Python `openai` SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="token-not-needed")

response = client.chat.completions.create(
    model="google/gemma-4-e2b-it",
    messages=[{"role": "user", "content": "Say hi in 3 words"}],
    stream=True
)
```

The output streamed instantly back:
> **"Hey, what's up?"**

Local LLM serving is no longer just a hobbyist's sandbox—it is a viable pathway for local agentic workflows and offline developer pipelines. By combining community-driven plugins like `vllm-metal` with Apple’s Unified Memory, the barrier to high-throughput LLM deployment has never been lower.

Have you experimented with running vLLM or MLX on Apple Silicon? Let's discuss in the comments!

#AI #MachineLearning #LLM #AppleSilicon #vLLM #Gemma4 #MLX #OpenSource
