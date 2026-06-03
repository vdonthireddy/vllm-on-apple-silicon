# LinkedIn Article: Running Gemma 4 (2B) on Apple Silicon with vLLM

Here is a human-written draft with no emojis, a bit of developer humor, and funny examples.

---

### Title: How I Ran Gemma 4 (2B) on My MacBook Without Renting a Cloud GPU

![LinkedIn Cover Image](./linkedin_cover_image.png)

Do you actually need to pay massive cloud bills to run LLMs at high speeds?

Sure, if you are serving millions of users who want your AI to write poetry, yes. But if you are just testing things out, building a prototype, or running local AI agents because you do not want your data leaving your machine, the answer is a solid no.

Thanks to Apple's Unified Memory (where the CPU and GPU basically share the same bucket of RAM) and the MLX library, you can run high-performance vLLM directly on M-series MacBooks.

Here is the story of how I set up Google’s new Gemma 4 (E2B-it) on a 16 GB MacBook Pro, ran into a classic memory wall, and tweaked the settings to make it run smoothly.

---

### The Tools

1. **Google Gemma 4 (E2B-it)**
   A compact 2-billion parameter model. It handles reasoning, function calling, and images in a very small package. Think of it as a pocket-sized brain that fits nicely on a laptop instead of requiring its own server rack.
   
2. **vLLM Metal**
   A community plugin that translates vLLM instructions into something Apple Silicon actually understands. It uses Apple's MLX library under the hood, allowing the CPU and GPU to share data without having to copy it back and forth. It is basically the translator that keeps your laptop from melting.

---

### The Problem: macOS memory limits are strict

When I first ran the default command to start the server:

`vllm serve google/gemma-4-e2b-it`

It crashed immediately with this error message:

> `ValueError: Paged attention: not enough Metal memory for KV cache. usable_metal=10.17GB, model_memory=9.26GB, overhead=2.32GB, kv_budget=-1.41GB.`

Here is the funny part: On a 16 GB MacBook, macOS acts like a very protective parent and limits the GPU to only **12.71 GB** of memory. Since the model weights take up **9.26 GB** and vLLM reserves **2.32 GB** for internal housekeeping (planning memory tables for a massive default chat history), I ended up with negative memory. 

You cannot store conversation history in negative memory unless your AI can read the future.

---

### The Fix: Two tweaks to trick the system

I made two adjustments to get around this:

1. **Ask macOS politely for more memory**: I set `VLLM_METAL_MEMORY_FRACTION=0.95`. This tells macOS I want to use 95 percent of the graphics limit, raising my budget to **12.07 GB**. It is the digital equivalent of squeezing an extra passenger into the back seat of a small car.
2. **Shorten the memory span**: By passing `--max-model-len 2048`, I told the model to stop trying to remember a novel's worth of text all at once. This shrank the system overhead significantly, giving me plenty of actual space to run the model.

Here is the command that actually worked:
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

### The Best Part: Automatic Prefix Caching (APC)

I also added `--enable-prefix-caching`. This tells the server to remember the parts of the prompt that do not change, like system instructions or the beginning of a chat history.

Normally, when you send a prompt, the model has to re-read everything from scratch. With this cache, if you send a system prompt like "You are a sarcastic assistant who only answers in code comments", the model remembers it. 

Funny note: Instead of paying the computation tax every single time you type a message, the model pulls the instructions from memory in milliseconds. It is like telling a story to a friend who already knows all the characters, so you can skip the recap and get straight to the drama.

---

### Testing it out

I uploaded the full, ready-to-run setup and testing scripts to this GitHub repository: https://github.com/vdonthireddy/vllm-on-apple-silicon

Once the server was up and running locally, I ran a quick Python test script:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="token-not-needed")

response = client.chat.completions.create(
    model="google/gemma-4-e2b-it",
    messages=[{"role": "user", "content": "Say hi in 3 words"}],
    stream=True
)
```

The model responded instantly:
> **"Hey, what's up?"**

(Note: The model responded faster than it takes me to find where I left my coffee cup.)

Running local models is no longer just for enthusiasts with custom desktop builds. With tools like vLLM Metal and Apple Silicon, you can have a highly responsive, private assistant running right in your terminal.

Have you tried running vLLM or MLX on Apple Silicon? Let me know what you think in the comments.

#AI #MachineLearning #LLM #AppleSilicon #vLLM #Gemma4 #MLX #OpenSource
