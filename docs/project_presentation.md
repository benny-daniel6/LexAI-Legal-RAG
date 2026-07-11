# LexAI: Agentic Legal Document Intelligence Platform
> **Presentation & Comprehensive Project Breakdown**

---

## 📌 Executive Summary
LexAI is an enterprise-grade, **100% local Agentic RAG (Retrieval-Augmented Generation) System** designed for absolute data privacy and complex reasoning over legal contracts. 

Standard RAG architectures suffer from "hallucinations," lack multi-step reasoning capabilities, and leak sensitive data to public cloud APIs. LexAI solves these issues by pairing an autonomous local agent (powered by a quantized **Gemma 2 2B** via `llama.cpp`) with a modular tool suite, a **two-stage hybrid retrieval pipeline**, and a robust observability subsystem.

---

## 🗺️ Slide 1: High-Level System Architecture
LexAI uses a decoupled, containerized architecture. The FastAPI backend orchestrates lightweight and heavy machine learning workloads, delegating inference and vector search to dedicated service containers to optimize CPU/GPU utilization.

```mermaid
graph TB
    subgraph Client [Client Tier]
        UI["Vanilla JS SPA (Frontend)<br>• PDF Viewport Renderer<br>• Real-time Chat & Trace Viewer"]
    end

    subgraph Service [App Orchestration Tier]
        FastAPI["FastAPI Backend Gateway<br>• Lifespan Model Manager<br>• Document Upload Router (/documents)<br>• Query Router (/query)"]
        PDF["PyMuPDF Extract & Render<br>• Bounding-box extractor<br>• PDF-to-PNG annotation writer"]
        RAG["Agentic Controller (ReAct)<br>• State tracker<br>• Observability logger"]
    end

    subgraph ML [Machine Learning & Compute Tier]
        Llama["llama-cpp-server<br>• Gemma 2 2B IT (Q4_K_M)<br>• OpenAI-compatible API"]
        BiEnc["Sentence-Transformers<br>• BGE-small-en-v1.5 Bi-Encoder"]
        CrossEnc["Cross-Encoder Service<br>• ms-marco-MiniLM-L-6-v2"]
    end

    subgraph Data [Data & Persistence Tier]
        VectorDB[("ChromaDB Server<br>(Persistent SQLite Storage)<br>• Cosine Space")]
        FS[("Local File System<br>• /uploads/{uuid_file}.pdf")]
        Weights[("Model Storage<br>• /models/*.gguf")]
    end

    UI <-- HTTP / REST --> FastAPI
    FastAPI --> PDF
    FastAPI --> RAG
    PDF <--> FS
    RAG --> Llama
    RAG --> BiEnc
    RAG --> CrossEnc
    BiEnc <--> VectorDB
    Llama <--> Weights
```

---

## 📥 Slide 2: Asynchronous Document Ingestion Pipeline
When a contract is uploaded, LexAI processes it in a non-blocking asynchronous pipeline, extracting clean text chunks, computing bounding boxes, and indexing them semantically.

```mermaid
sequenceDiagram
    autonumber
    participant U as User / UI
    participant API as FastAPI Gateway
    participant PM as PyMuPDF Worker
    participant BGE as Bi-Encoder (BGE)
    participant DB as ChromaDB

    U->>API: POST /documents/upload (legal_contract.pdf)
    API->>API: Compute MD5 Hash & Generate Sanitized UUID Name
    API->>PM: asyncio.to_thread(extract_chunks)
    activate PM
    PM->>PM: Split document into 1500-char paragraphs
    PM->>PM: Adjust boundary overlap (150 chars) to prevent cut words
    PM->>PM: Extract text + exact bounding box dimensions per page
    PM-->>API: Return list of TextChunks & bounding box metadata
    deactivate PM
    
    API->>BGE: Generate 384-dimensional dense vectors
    activate BGE
    BGE-->>API: Embeddings list
    deactivate BGE

    API->>DB: Bulk insert chunks + metadata + embeddings
    activate DB
    DB-->>API: Store in cosine space
    deactivate DB
    
    API-->>U: HTTP 200: Ingestion Completed (Total chunk count)
```

---

## 🧠 Slide 3: The Agentic Query Loop (ReAct Framework)
Instead of executing standard semantic search on every query, LexAI routes queries dynamically using a local Reason-Act-Observe loop, allowing it to perform multi-step math, web searches, or document lookups.

```mermaid
stateDiagram-v2
    [*] --> InitQuery : User submits question
    InitQuery --> CheckCache : Check LRU TTL Cache
    
    state CheckCache {
        [*] --> Hit : Query matches cache key
        Hit --> ReturnCachedResult : Retrieve in <10ms
        [*] --> Miss : Query not cached
        Miss --> StartReActLoop
    }

    state StartReActLoop {
        [*] --> Step1_Reason : Format prompt with query & execution history
        Step1_Reason --> LLM_Call : Invoke local Gemma 2 2B
        LLM_Call --> ParseJSON : Extract {"tool", "input"}
        
        state ToolDecision <<choice>>
        ParseJSON --> ToolDecision
        
        ToolDecision --> ExecuteCalculator : If tool == "calculator"
        ToolDecision --> ExecuteWebScraper : If tool == "web_scraper"
        ToolDecision --> ExecuteVectorSearch : If tool == "vector_search"
        ToolDecision --> FinalSynthesis : If tool == "none" or Max Iterations (2) reached
        
        state ExecuteCalculator {
            [*] --> Numexpr : Evaluate safely
            Numexpr --> ToolSuccess
            Numexpr --> ToolError : Parse exception
        }
        
        state ExecuteWebScraper {
            [*] --> DuckDuckGo : Fetch live query
            DuckDuckGo --> ToolSuccess
            DuckDuckGo --> ToolError : Timeout / Network error
        }

        state ExecuteVectorSearch {
            [*] --> QueryChroma : Semantic Search
            QueryChroma --> ToolSuccess
            QueryChroma --> ToolError : DB error
        }

        state ToolSuccess {
            [*] --> AppendHistory : Add action + observation to loop memory
        }

        state ToolError {
            [*] --> GracefulDegradation : Tag observation with [TOOL_ERROR]
            GracefulDegradation --> AppendHistory
        }

        AppendHistory --> Step1_Reason : Increment loop counter
    }

    FinalSynthesis --> GenerateAnswer : Synthesize final response using context history
    GenerateAnswer --> WriteCache : Store response in cache
    WriteCache --> [*] : Send RAGResponse to User
```

---

## 🔍 Slide 4: Two-Stage Hybrid Retrieval & Citations
Legal QA requires extreme accuracy. LexAI uses a dual-encoder architecture to get the best of both speed (Bi-Encoder retrieval) and precision (Cross-Encoder re-ranking).

```mermaid
graph TD
    Query["User Query (e.g. 'What is the limit of liability?')"] --> BiEncoder["Stage 1: Bi-Encoder (BAAI/bge-small-en-v1.5)<br>• Computes dense search vectors<br>• Rapid retrieval in ChromaDB"]
    BiEncoder --> Top20["Top 20 Candidate Chunks (High Recall)"]
    Top20 --> CrossEncoder["Stage 2: Cross-Encoder (ms-marco-MiniLM-L-6-v2)<br>• Computes deep query-chunk attention interactions<br>• Predicts raw similarity logits"]
    CrossEncoder --> Logits["Raw Logits (e.g. 3.2, -1.5, 5.0)"]
    Logits --> Sigmoid["Confidence Conversion Pipeline<br>• confidence = 1 - (Chroma L2 Dist / 2.0)"]
    Sigmoid --> ConfidenceTiers{"Confidence Tiers"}
    
    ConfidenceTiers -->|">= 75%"| High["🟢 HIGH Confidence<br>(Passed to Context)"]
    ConfidenceTiers -->|">= 55% & < 75%"| Med["🟡 MEDIUM Confidence<br>(Passed to Context)"]
    ConfidenceTiers -->|"< 55%"| Low["🔴 LOW Confidence<br>(Filtered out / Hidden)"]

    High --> Top6["Top 6 Re-ranked Context Chunks"]
    Med --> Top6
    Top6 --> LLM["LLM Synthesizer (Llama.cpp)<br>• Formats with context citations"]
    LLM --> UI["Interactive PDF Viewer<br>• Highlights bounding box coordinates on PDF PNGs"]
```

---

## 🏋️ Slide 5: Fine-Tuning Pipeline (Domain Adaptation)
To adapt **Gemma 2 2B** from a general-purpose assistant to a structured legal AI that complies with ReAct format constraints, a custom fine-tuning and conversion pipeline was executed.

| Phase | Description | Components / Parameters |
|---|---|---|
| **1. Dataset Extraction** | Downloads and parses the **CUAD (Contract Understanding Atticus Dataset)**. | Converts contract text into Gemma instruction format templates. |
| **2. BitsAndBytes Quantization** | Loads the base model in 4-bit precision to fit within consumer GPU limits. | NF4 quantization, double quantization enabled, `bfloat16` compute dtype. |
| **3. LoRA Configuration** | Injects low-rank adapters into the attention and projection layers. | Rank ($r$) = 16, Alpha ($\alpha$) = 32, Target: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. |
| **4. Supervised Fine-Tuning** | Trains the adapters on the tokenized dataset using SFTTrainer. | LR = 2e-4, Cosine scheduler, batch size = 2, gradient accumulation = 4. |
| **5. Merge & Export** | Merges the adapter weights back into the float16 base model, exporting it to GGUF. | `PeftModel.merge_and_unload()` followed by `llama.cpp` quantization to `Q4_K_M`. |

---

## 📊 Slide 6: Performance Benchmarks & Observability
System performance measured on an **Intel i5 12th Gen (CPU-only execution)**:

### Latency Profiles
*   **Vector Search (Bi-Encoder Retrieval + Cross-Encoder Re-rank):** **~150ms (P50)** / **~343ms (P95)**.
*   **Full Agentic RAG Loop (Multi-step ReAct):** **~56s (P50)** / **~73s (P95)**.
*   **PDF Ingest Pipeline (10 pages):** **~4s (P50)**.

> [!NOTE]
> The RAG query latency is highly dependent on CPU thread allocation (`MODEL_THREADS=8`) and the number of steps inside the ReAct loop. However, database retrieval, caching, and document rendering operate in sub-300ms timeframes.

### Observability Log Schema (`logs/lexai.log`)
Each query generates a structured JSON trace mapping exactly how the system degraded, cache utilization, and duration breakdown:
```json
{
  "trace_id": "a3f2b1c9d4e5",
  "question": "Calculate the renewal penalty: 4500 * 0.12",
  "total_latency_ms": 18520.1,
  "cache_hit": false,
  "tool_iterations": 2,
  "steps": [
    {"step": 1, "type": "routing", "tool": "calculator", "input": "4500 * 0.12", "latency_ms": 9100.5},
    {"step": 2, "type": "tool_execution", "tool": "calculator", "input": "4500 * 0.12", "output": "540.0", "latency_ms": 15.2},
    {"step": 3, "type": "synthesis", "output": "The renewal penalty is $540.00.", "latency_ms": 9404.4}
  ],
  "error": ""
}
```

---

## 🌐 Slide 7: UI / UX & PDF Highlight Pipeline
LexAI sports a high-fidelity dark-mode user interface with interactive elements:
1.  **Sidebar Management:** Upload PDFs and view current vector database density.
2.  **PDF Viewport Viewer:** Renders PDF pages on the fly as high-resolution PNGs.
3.  **Active Bounding Box Highlighting:** Uses PyMuPDF's `search_for` coordinate maps on the backend to dynamically draw yellow translucent highlight annotations (`stroke=[1.0, 0.85, 0.0]`) on the exact text snippet referenced in the citation, then streams the annotated PNG directly back to the frontend.
4.  **Trace Panel:** Allows administrators to view the JSON step-by-step reasoning logs directly within the UI, making agent behavior fully transparent.
