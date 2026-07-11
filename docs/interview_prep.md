# LexAI: Technical Interview Prep Guide
> **Brutally Honest, Skeptical, and Multi-Tiered Questions for System Architects & Engineers**

This guide contains a curated list of interview questions about LexAI, ranging from basic sanity checks to deep, skeptical inquiries that expose the technical trade-offs, architectural limits, and hidden assumptions of the system.

---

## 💀 Tier 1: Skeptical & Brutal Questions (The "Gotchas")
*These questions probe the fundamental limitations, architectural fragile points, and typical failure modes of local agentic systems.*

### 1. Gemma 2 2B is tiny. Quantizing it to `Q4_K_M` degrades its cognitive capacity further. How can you realistically expect a 4-bit 2B model to reliably execute a ReAct loop without getting stuck in infinite loops, hallucinating tool syntax, or failing to parse JSON?
**Honest Answer:** 
In production, a 2B model is extremely fragile for ReAct. While Gemma 2 2B is exceptionally capable for its scale, it frequently suffers from format deviation (wrapping JSON in markdown code blocks despite strict system prompts) and loops indefinitely when tool output doesn't fit its expectations. 
We mitigated this through engineering guardrails:
1.  **Format Sanitization:** We aggressively strip markdown formatting, search for JSON substrings using regular expressions, and deserialize manually if the raw LLM output is malformed.
2.  **Strict Loop Caps:** The loop is hard-capped at 2 iterations (`max_iterations = 2`). If it fails twice, it is forced to synthesize with whatever context was accumulated.
3.  **Fallback Defaults:** If the router output fails to parse, we default to the `vector_search` tool rather than raising a 500 error.
For true enterprise reliability, this controller role should be handled by a larger local model (e.g., Mistral 7B or Llama 3 8B) or a hosted API.

### 2. In `citation_builder.py`, you convert ChromaDB L2 distance to confidence using the formula `1.0 - (dist / 2.0)`. Why is this mathematically incorrect and potentially misleading?
**Honest Answer:** 
This is a crude, linear heuristic, not a mathematically calibrated probability. 
ChromaDB’s cosine space calculates distance as $d = 1 - \text{similarity}$. The distance ranges from $0.0$ (identical vectors) to $2.0$ (opposite vectors). Our formula maps this linearly:
*   Distance $0.0 \to 1.0$ (100% confidence)
*   Distance $2.0 \to 0.0$ (0% confidence)
*   Distance $1.0 \to 0.5$ (50% confidence)

**Why it's flawed:**
1.  **Non-Linearity of Semantic Similarity:** Cosine distance is not linear with respect to human-perceived semantic equivalence. A chunk with a distance of $0.6$ is often completely irrelevant, yet our formula labels it as $1.0 - (0.6/2) = 70\%$ ("Medium-High") confidence.
2.  **Anisotropy:** Embedding models suffer from anisotropy (vectors occupy a narrow cone in the vector space). Because of this, actual distances rarely span the full $0.0$ to $2.0$ range; they cluster in a tight band (e.g., $0.2$ to $0.8$). A proper solution requires calibrating the scores using a sigmoid function fitted on a validation dataset (Platt Scaling) or using a cross-encoder's raw logits directly normalized via sigmoid.

### 3. Your FastAPI server runs locally. You use `asyncio.to_thread` to run `llama-cpp` and `ChromaDB` queries on worker threads. Does this actually prevent the CPU from blocking other requests, or does CPython's Global Interpreter Lock (GIL) still choke the event loop?
**Honest Answer:** 
It depends on the library. 
1.  **`llama-cpp-python`:** The heavy lifting is done in the compiled C++ library (`llama.cpp`). When executing matrix operations, the C++ code runs outside the Python interpreter and releases the GIL. Thus, `asyncio.to_thread` allows true CPU parallelism for LLM generation.
2.  **`PyMuPDF` (fitz):** Like llama.cpp, PyMuPDF is a wrapper around `MuPDF` (written in C). It releases the GIL during document rendering and page text parsing.
3.  **SentenceTransformers (Embedding Generation):** The Bi-Encoder is run via PyTorch. PyTorch releases the GIL for tensor operations, but tokenization and Python-level orchestration still block. If multiple concurrent requests upload massive PDFs, the embedding pipeline can choke the event loop. In production, embedding generation and re-ranking must be offloaded to a separate task queue (e.g., Celery) or a dedicated Triton/vLLM inference container.

### 4. If a user uploads a new version of an existing PDF contract with minor edits, how does the system prevent stale cache hits or index pollution?
**Honest Answer:** 
*   **Index Pollution:** We prevent index duplication by generating the `doc_id` using the MD5 hash of the file's binary content. If the user makes minor changes, the file hash changes completely, resulting in a new `doc_id`. This indexes the new contract as a separate document. If they want to overwrite the "same" document name, the system doesn't automatically delete the old one unless explicit API deletes are triggered.
*   **Cache Stale Hits:** Our LRU cache key is composed of `f"{question}_{doc_id}"`. Since the new document version has a different `doc_id`, queries scoped to the new document will miss the cache and retrieve fresh data. However, queries scoped globally (no `doc_id`) might return stale cached responses incorporating old contexts until the TTL (1 hour) expires. This is a classic cache invalidation hole.

---

## 🧠 Tier 2: Hard Engineering & ML Questions
*These questions evaluate deep implementation knowledge, mathematical principles, and ML engineering tradeoffs.*

### 5. What is the difference between a Bi-Encoder and a Cross-Encoder? Why is the Two-Stage Retrieval pipeline necessary instead of just using a Cross-Encoder directly?
**Answer:**
*   **Bi-Encoder (`BGE-small-en-v1.5`):** Encodes the query and document chunks independently into vector embeddings. The similarity is computed using a simple dot product or cosine similarity.
    *   *Pros:* Extremely fast. Document embeddings can be pre-computed and stored in ChromaDB. Retrieval is $O(\log N)$ using Hierarchical Navigable Small World (HNSW) graphs.
    *   *Cons:* Lacks token-level cross-attention between query and document, leading to lower precision.
*   **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`):** Feeds the query and document chunk together into the transformer model, performing full self-attention across all tokens.
    *   *Pros:* Extremely accurate. Captures nuance, negation, and syntax differences.
    *   *Cons:* Extremely slow. You cannot pre-compute embeddings; you must run a full transformer pass for every query-document pair.
*   **Why Two-Stage?** Searching 10,000 document chunks directly with a Cross-Encoder would take minutes. We use the Bi-Encoder as a high-recall filter to shrink the candidate pool to the top 20 chunks in ~10ms, then use the Cross-Encoder as a high-precision re-ranker on only those 20 chunks, balancing speed and accuracy.

```
Query ──> [Bi-Encoder] ──> (Search 10k Chunks) ──> Top 20 ──> [Cross-Encoder] ──> Top 6 ──> LLM
```

### 6. Explain the exact mechanism of QLoRA. How does it differ from standard LoRA, and why is it crucial for local LLM deployment?
**Answer:**
QLoRA (Quantized Low-Rank Adaptation) reduces the memory footprint of fine-tuning by quantizing the base model while maintaining gradients through low-rank adapters:
1.  **4-bit NormalFloat (NF4):** Quantizes base model weights to a specialized 4-bit data type optimized for normally distributed weights (typical for neural networks), achieving better accuracy than standard 4-bit Float (FP4).
2.  **Double Quantization (DQ):** Quantizes the quantization constants themselves, saving roughly 0.37 bits per parameter (~370 MB for a 7B model).
3.  **Paged Optimizers:** Uses CUDA Unified Memory to prevent Out-Of-Memory (OOM) errors during gradient spikes by paging memory to the CPU RAM when GPU memory is full.
4.  **Low-Rank Adapters (LoRA):** The base model remains frozen in 4-bit NF4. We inject small trainable rank decomposition matrices ($W_0 + A \cdot B$) into targeted linear layers (like `q_proj`, `v_proj`). Gradients are computed only for the adapters in 16-bit brain float (`bfloat16`).
*   **Importance:** It allows us to fine-tune a 2B or 7B model on a single consumer GPU (like a free Colab T4 with 16 GB VRAM) instead of requiring cluster-grade hardware.

### 7. What is the difference between "Prefill" and "Decode" phases in LLM inference, and how do they impact CPU-bound performance?
**Answer:**
*   **Prefill Phase (Prompt Processing):** The model processes all input tokens (the prompt and retrieved context) simultaneously.
    *   *Compute Characteristic:* Highly parallelizable. It is bound by compute capacity (FLOPs) rather than memory bandwidth. On CPU, it scales well with multiple threads (`MODEL_THREADS=8`).
*   **Decode Phase (Token Generation):** The model generates one token at a time. Each new token must read the entire model weights and KV Cache from memory back into the CPU registers.
    *   *Compute Characteristic:* Highly sequential and bound strictly by memory bandwidth (how fast the CPU can read from RAM). Adding more CPU threads past a certain point actually *degrades* performance due to thread synchronization overhead.
*   **Impact:** In LexAI's CPU-only environment, a massive retrieved context slows down the prefill stage, but the sequential decode stage remains the primary bottleneck (averaging 15–20 tokens/sec).

---

## 🎯 Tier 3: Medium / Conceptual Questions
*These questions check comprehension of standard RAG patterns and evaluation protocols.*

### 8. What is "Context Fragmentation" in chunking, and how does LexAI's chunking strategy attempt to prevent it?
**Answer:**
Context Fragmentation occurs when a continuous sentence or logical paragraph is split across two chunks, leaving both chunks with incomplete semantic meaning. 
In `pdf_processor.py`, we prevent this by:
1.  **Boundary Preference:** Instead of slicing strictly at 1500 characters, we search backwards for logical paragraph markers (`\n\n`), newlines (`\n`), or sentence boundaries (`. `, `! `, `? `) to make the cut.
2.  **Overlap Window:** We maintain a 150-character sliding overlap. This ensures that the tail of chunk $N$ is present at the head of chunk $N+1$, maintaining cross-chunk continuity.
3.  **Space Alignment:** We align the starting boundary to the nearest space character to prevent splitting a word mid-syllable (e.g. converting "termination" to "term" and "ination").

### 9. Explain the dual-metric evaluation strategy implemented in `scripts/eval.py`.
**Answer:**
Our evaluation validates both semantic capture and factual correctness:
1.  **Semantic Textual Similarity (STS):** We generate vector embeddings for both the predicted answer and the ground-truth reference answer using BGE. We compute the cosine similarity between them. This measures how close the model's output is to the target semantic meaning, regardless of the exact wording.
2.  **LLM-as-a-Judge:** We use a local LLM to evaluate the prediction based on two dimensions (scored from 1 to 5):
    *   *Accuracy:* Does the prediction contain factual contradictions compared to the reference?
    *   *Relevance:* Does the prediction directly address the prompt, or does it include unnecessary filler?
This hybrid approach balances rapid vector-space metrics (STS) with qualitative logical reasoning (LLM-as-a-Judge).

---

## 👶 Tier 4: Easy / Introductory Questions
*These questions are basic sanity checks to verify familiarity with the tech stack.*

### 10. Why do we store the model in GGUF format instead of raw HuggingFace weights?
**Answer:**
HuggingFace weights (typically in FP16 or BF16 PyTorch formats) require massive VRAM and a GPU execution environment. 
GGUF is a unified file format optimized for running models on consumer-grade CPUs and mixed CPU/GPU setups using `llama.cpp`. It packs all model parameters, tokenizer configurations, and metadata into a single file and supports highly optimized integer quantization (like 4-bit `Q4_K_M`), allowing the model to load into standard system RAM.

### 11. What database does LexAI use, and how does it query for documents?
**Answer:**
LexAI uses **ChromaDB** as its vector database. 
It queries the database using **cosine similarity** (defined by the collection metadata `{"hnsw:space": "cosine"}`). It passes the user's question, which ChromaDB automatically converts into a 384-dimensional vector using the configured `BAAI/bge-small-en-v1.5` embedding model, returning the closest document chunks.
