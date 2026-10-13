# System Architecture & Technical Review Document
**Project Title:** Usage-Aware Adaptive Forgetting: A Lifecycle Framework for AI Agent Memory  
**Repository:** `LongTermMemoryAI`  
**Date:** September 2026  
**Document Version:** 1.0.0  
**Prepared For:** Technical Project Review & Architecture Evaluation  

---

## Executive Summary

**Long-Term Memory AI** is an advanced conversational AI agent architecture designed to overcome the memory limits of modern Large Language Models (LLMs). While traditional RAG (Retrieval-Augmented Generation) systems naively accumulate conversation turns indefinitely—leading to memory bloat, context contamination, retrieval degradation, and compute inefficiencies—this system introduces **Usage-Aware Adaptive Forgetting**.

The system extracts enduring user-specific facts, stores them as dense vector embeddings in **ChromaDB**, retrieves contextually relevant memories to augment prompt generation using **Ollama (Llama 3.2)**, and tracks access dynamics (frequency, recency) to model biological-inspired memory consolidation and decay.

```
+-----------------------------------------------------------------------------------+
|                               SYSTEM HIGHLIGHTS                                  |
+-----------------------------------------------------------------------------------+
|  * End-to-End Modular Architecture: Frontend (Vanilla Web) <-> FastAPI <-> Ollama |
|  * Semantic Vector Memory: ChromaDB + all-MiniLM-L6-v2 384-d Cosine Embeddings    |
|  * Automated Memory Extraction: Deterministic zero-temp JSON LLM fact extractor   |
|  * Non-blocking Ingestion: Background task memory processing for low latency     |
|  * Usage Tracking & Lifecycle Foundation: Access-count & timestamp logging       |
|  * Deduplication Guard: Cosine distance thresholding (< 0.2) against redundancy  |
+-----------------------------------------------------------------------------------+
```

---

## 1. System Architecture & Component Design

The system follows a clean multi-tiered architecture separating client presentation, API routing, LLM inference, vector storage, and memory lifecycle orchestration.

### 1.1 High-Level Architecture Diagram

```
                             +-----------------------+
                             |   Web Chat Client     |
                             | (HTML5 / CSS3 / JS)   |
                             +-----------+-----------+
                                         |
                                  HTTP / JSON (REST)
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                                FASTAPI BACKEND                                    |
|                                                                                   |
|   +-------------------+       +-----------------------+       +---------------+   |
|   |  CORS Middleware  | ----> | /chat Router (chat.py)| ----> | Pydantic DTOs |   |
|   +-------------------+       +-----------+-----------+       +---------------+   |
|                                           |                                       |
|               +---------------------------+---------------------------+           |
|               | (Synchronous Turn Flow)                               | (Background Task)
|               v                                                       v           |
|   +-----------------------+                               +-------------------+   |
|   |   MemoryRetriever     |                               |  MemoryExtractor  |   |
|   | (retriever.py)        |                               |  (extractor.py)   |   |
|   +-----------+-----------+                               +---------+---------+   |
|               |                                                     |             |
|               v                                                     v             |
|   +-----------------------+       +-------------------+   +-------------------+   |
|   |     OllamaClient      |       |   MemoryManager   |   | ChromaMemoryStore |   |
|   | (Llama 3.2 via HTTP)  |       | (memory_manager)  |   | (ChromaDB Vector) |   |
|   +-----------------------+       +-------------------+   +---------+---------+   |
+---------------------------------------------------------------------|-------------+
                                                                      |
                                                                      v
                                                            +-------------------+
                                                            | Persistent SQLite |
                                                            |  + HNSW Index     |
                                                            | (./data/chroma)   |
                                                            +-------------------+
```

---

## 2. Component Breakdown & Source File Mapping

| Module / Component | Source File Path | Key Responsibilities |
| :--- | :--- | :--- |
| **API Entrypoint** | [`backend/main.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/main.py) | Application initialization, CORS middleware configuration, route registration, `/health` endpoint. |
| **Chat & API Routes** | [`backend/routes/chat.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/routes/chat.py) | `/chat` conversational endpoint, `/chat/memories` CRUD endpoints, `/chat/stats` telemetry. |
| **LLM Interface** | [`backend/llm/llama.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/llm/llama.py) | Wrapper around Ollama Python SDK; supports structured JSON parsing, system prompt injection, parameter configuration. |
| **Memory Coordinator** | [`backend/memory/memory_manager.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/memory_manager.py) | Central singleton orchestrating retrieval, extraction, deduplication, and database writes. |
| **Vector Storage** | [`backend/memory/store.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/store.py) | Persistent ChromaDB client wrapper handling collections, vector querying, metadata indexing, and CRUD. |
| **Semantic Retriever** | [`backend/memory/retriever.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/retriever.py) | Cosine similarity query execution, distance filtering, access count updates, prompt context serialization. |
| **Fact Extractor** | [`backend/memory/extractor.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/extractor.py) | Few-shot, zero-temperature structured LLM fact extraction from conversation turns with regex fallback. |
| **Vector Embedder** | [`backend/memory/embedder.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/embedder.py) | Embedder factory utilizing `all-MiniLM-L6-v2` (384-dimensional embeddings). |
| **Frontend UI** | [`frontend/index.html`](file:///c:/Users/abiji/LongTermMemoryAI/frontend/index.html) | Responsive chat UI with header controls, conversation log container, auto-resizing input box. |
| **Frontend Styling** | [`frontend/css/style.css`](file:///c:/Users/abiji/LongTermMemoryAI/frontend/css/style.css) | Custom CSS layout, dark header theme, bubble styling, loading indicators, scrollbar stylings. |
| **Frontend Logic** | [`frontend/js/chat.js`](file:///c:/Users/abiji/LongTermMemoryAI/frontend/js/chat.js) | Asynchronous `fetch` calls, dynamic DOM message rendering, auto-scrolling, thinking state indicators. |
| **Unit & Integration Tests**| [`tests/test_memory.py`](file:///c:/Users/abiji/LongTermMemoryAI/tests/test_memory.py) | Complete test suite verifying ChromaDB CRUD, retrieval scoring, JSON parsing fallbacks, and FastAPI endpoints. |

---

## 3. End-to-End Conversational Execution Flow

When a user sends a message in the chat interface, the system executes a dual-phase synchronous retrieval & asynchronous extraction flow:

```
User Message: "I want to prepare for my medical entrance exam"
       │
       ▼
[1. POST /chat] ─────────────► [2. MemoryManager.retrieve_context()]
                                      │
                                      ▼
                               [3. ChromaMemoryStore.query_memories()]
                               (Cosine Distance Query: "medical entrance exam")
                                      │
                                      ├─ Match Found: "User's goal is to become a doctor" (dist: 0.28)
                                      ▼
                               [4. Update Metadata: access_count += 1, last_accessed_at = now()]
                                      │
                                      ▼
                               [5. Format System Prompt]
                               "### Relevant Past Memories & User Context:
                                - User's goal is to become a doctor"
                                      │
                                      ▼
                               [6. OllamaClient.chat(messages, system_prompt)]
                                      │
                                      ▼
[7. Return ChatResponse] ◄──── Response Generated: "That's exciting! To prepare for your medical exam..."
       │
       ▼ (User receives instant response)
[8. BackgroundTasks.add_task()]
       │
       ▼ (Asynchronous / Non-blocking)
[9. MemoryExtractor.extract_memories()]
       │  Prompt: Extract Identity, Goals, Preferences (format="json", temp=0.0)
       ▼
       Extracted: ["User is preparing for medical entrance exam"]
       │
       ▼
[10. Deduplication Check (Cosine dist < 0.2)]
       │
       ▼
[11. ChromaMemoryStore.add_memory()]
       Persist new vector + metadata:
       {created_at: T, last_accessed_at: T, access_count: 0, decay_score: 1.0, category: "user_fact"}
```

---

## 4. Deep Dive: Memory Extraction & Storage Engine

### 4.1 Schema & Metadata Structure
Each memory entry in ChromaDB contains:
- **`id`** (`str`): Unique UUIDv4 identifier.
- **`document`** (`str`): Normalized factual statement (e.g., *"User loves Python for machine learning"*).
- **`embedding`** (`List[float]`): 384-dimensional dense float vector generated via `all-MiniLM-L6-v2`.
- **`metadata`** (`Dict[str, Any]`):
  - `created_at`: ISO 8601 UTC timestamp of creation.
  - `last_accessed_at`: ISO 8601 UTC timestamp of most recent retrieval.
  - `access_count`: Integer recording the total number of times this memory was retrieved.
  - `category`: Classification label (`"fact"`, `"preference"`, `"goal"`, `"identity"`).
  - `decay_score`: Float value representing memory retention / current strength (starts at `1.0`).

### 4.2 Deterministic Fact Extraction
In [`backend/memory/extractor.py`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/extractor.py), memory extraction is governed by a strict system prompt and deterministic LLM configuration (`temperature=0.0`, `format="json"`).

The extractor classifies information into three core domains:
1. **Identity & Profile:** Name, occupation, location, relationships.
2. **Goals & Ambitions:** Aims, targets, future plans, career ambitions.
3. **Preferences & Skills:** Tech stack, dietary preferences, hobbies, habits.

**Resilient Fallback Mechanism:**
If the LLM returns slightly malformed JSON or markdown codeblocks, `_parse_json_facts()` runs a secondary regular expression matcher (`r'\{\s*"facts"\s*:\s*\[(.*?)\]\s*\}'`) and checks for raw JSON arrays before gracefully returning an empty list without crashing the request.

---

## 5. Usage-Aware Adaptive Forgetting Framework (Research Core)

### 5.1 The Problem with Static Memory
In naive RAG and persistent agent memory:
- Old, outdated, or one-off facts never expire (e.g., *"User is looking for a plumber today"*).
- The vector space becomes cluttered with irrelevant noise, increasing cosine false-positives.
- Long context windows fill up with redundant memories, increasing token costs and model latency.

### 5.2 Theoretical Framework: Adaptive Decay & Reinforcement
The research component builds upon the **Ebbinghaus Forgetting Curve** augmented with **Usage-Based Reinforcement**.

#### 1. Base Retention Function:
$$R(t) = e^{-\lambda(u) \cdot \Delta t}$$

Where:
- $\Delta t = t_{\text{current}} - t_{\text{last\_accessed}}$ is the time elapsed since the last retrieval.
- $\lambda(u)$ is the adaptive decay rate, which decreases dynamically as memory access count $u$ increases:
$$\lambda(u) = \frac{\lambda_0}{1 + \alpha \cdot \ln(1 + u)}$$
- $\lambda_0$: Base decay coefficient.
- $u$: `access_count`.
- $\alpha$: Reinforcement factor.

#### 2. Composite Memory Utility Score:
$$Score(m) = w_1 \cdot R(t) + w_2 \cdot \text{Sim}(q, m) + w_3 \cdot \text{BaseImportance}(m)$$

- Frequently accessed memories become **consolidated** (decay very slowly).
- Memories created but never accessed again suffer **accelerated decay**.
- When $Score(m) < \theta_{\text{prune}}$, the memory is flagged for pruning or archiving.

### 5.3 Planned Implementation Modules

```
backend/memory/
├── usage_tracker.py   # Records fine-grained query-memory interaction logs
├── scorer.py          # Calculates composite utility & relevance scores
├── decay.py           # Implements mathematical decay algorithms (Exponential / Ebbinghaus)
└── pruner.py          # Automated background job for purging sub-threshold memories
```

---

## 6. REST API Specification

### Base URL: `http://localhost:8000`

#### `POST /chat`
Sends a message to the agent, triggers semantic memory retrieval, and returns the response.
- **Request Body:**
  ```json
  {
    "message": "What is my goal?"
  }
  ```
- **Response (200 OK):**
  ```json
  {
    "response": "Your goal is to become a medical doctor!",
    "retrieved_memories": [
      {
        "id": "c4b3f81e-128a-4d76-92c1-9f2026848d21",
        "content": "User wants to become a doctor",
        "metadata": {
          "access_count": 3,
          "category": "user_fact",
          "created_at": "2026-09-06T18:00:00Z",
          "last_accessed_at": "2026-09-06T18:05:00Z",
          "decay_score": 1.0
        },
        "distance": 0.241
      }
    ]
  }
  ```

#### `GET /chat/memories?limit=50`
Retrieves all stored memories currently in the ChromaDB collection.

#### `POST /chat/memories`
Directly injects a fact into the memory database.
- **Request Body:**
  ```json
  {
    "content": "User is fluent in English and German",
    "category": "skill"
  }
  ```

#### `DELETE /chat/memories`
Clears the entire active ChromaDB memory collection.

#### `GET /chat/stats`
Returns vector database metadata and total active memory count.

---

## 7. Verification & Automated Testing

The system includes test coverage across all layers in [`tests/test_memory.py`](file:///c:/Users/abiji/LongTermMemoryAI/tests/test_memory.py).

### 7.1 Test Suites Implemented

1. **`test_store_crud`**:
   - Tests isolated temporary ChromaDB creation (`tempfile.mkdtemp()`).
   - Verifies Add, Get, Query, Update (metadata & access counts), and Delete operations.
2. **`test_semantic_retrieval_and_prompt_formatting`**:
   - Injects diverse facts (AI job, pet dog Max, peanut allergy).
   - Queries semantically for "Tell me about the user's pets".
   - Verifies that only relevant memories are retrieved and formatted into system prompt context.
   - Verifies automatic incrementation of `access_count` metadata.
3. **`test_extractor_json_parsing`**:
   - Tests valid structured JSON extraction.
   - Tests malformed and array fallback regex extraction.
4. **`test_chat_api_endpoints`**:
   - Uses FastAPI `TestClient(app)` to validate `/chat`, `/chat/memories`, and `/chat/stats` end-to-end.

---

## 8. LOCOMO & Baseline Evaluation Strategy

To empirically validate the research framework, the repository includes an evaluation structure in `evaluation/`:

### 8.1 Benchmarks & Datasets
- **LOCOMO (Long-Context Conversational Memory)**: Multi-session benchmark testing multi-turn factual recall, temporal reasoning, and contradiction resolution.

### 8.2 Baseline Comparisons
| Baseline Name | Description | Expected Weakness |
| :--- | :--- | :--- |
| **No-Memory Baseline** | Standard zero-shot LLM without memory augmentation. | Cannot recall previous sessions. |
| **Naive Full-Buffer** | Appends all past conversation history directly into the prompt. | Exceeds context window; high latency; high token cost. |
| **Standard RAG (No Decay)** | ChromaDB vector search without forgetting or decay. | Memory bloat; obsolete facts cause hallucinations. |
| **Proposed: Adaptive Forgetting** | ChromaDB + Usage tracking + Adaptive Ebbinghaus decay. | **Optimal balance of precision, compact memory size, and relevance.** |

---

## 9. Tomorrow's Review: Key Talking Points & FAQ

### Q1: Why use ChromaDB over relational databases or simple JSON files?
> **Answer:** Vector databases enable semantic retrieval via dense embeddings (`all-MiniLM-L6-v2`). A user asking *"What pet do I have?"* semantically matches *"User has a dog named Max"* with cosine distance < 0.3, even though exact keyword overlap is zero. ChromaDB is lightweight, runs locally in-process with SQLite persistence, and avoids external server dependencies.

### Q2: Why is memory extraction done in a background task?
> **Answer:** In modern conversational systems, user perceived latency is critical. By performing memory extraction asynchronously in FastAPI `BackgroundTasks`, the user receives the AI response immediately (~1.5s). Memory extraction and embedding persistence happen concurrently in the background.

### Q3: How do you prevent duplicate memories from filling up the database?
> **Answer:** In [`MemoryManager.process_and_store_interaction`](file:///c:/Users/abiji/LongTermMemoryAI/backend/memory/memory_manager.py#L38-L68), each newly extracted fact is checked against the database with `n_results=1`. If an existing entry has a cosine distance `< 0.2`, the system skips duplicate insertion.

### Q4: What makes this research novel compared to standard MemGPT or LangChain Memory?
> **Answer:** While tools like MemGPT treat memory as hierarchical virtual memory (OS paging), our framework specifically models **biological adaptive decay based on actual utilization frequency**. Memories that prove useful across multiple conversation sessions strengthen, while one-off trivia automatically fades, simulating natural human memory consolidation.

---

## 10. Technology Stack Summary

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2
- **Vector Database:** ChromaDB 0.4+, SQLite persistence, HNSW cosine index
- **Embeddings:** `all-MiniLM-L6-v2` (SentenceTransformers / Chroma default)
- **Inference Engine:** Ollama (Llama 3.2 3B/8B local model)
- **Frontend:** Vanilla HTML5, Modern CSS3 Flexbox/Grid, Vanilla JavaScript (Fetch API)
- **Testing:** Python `unittest`, FastAPI `TestClient`, Starlette HTTP test runner
- **Benchmarking:** LOCOMO Dataset, Custom Evaluation Pipeline (`scripts/run_evaluation.py`)
