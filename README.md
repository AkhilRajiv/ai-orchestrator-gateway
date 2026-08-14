# Universal AI Response Orchestrator Gateway (Hybrid Edition)

An enterprise-grade, high-availability AI orchestration gateway designed to manage, route, and cache Large Language Model (LLM) inference. This system seamlessly bridges local hardware acceleration  with cloud failovers, featuring autonomous semantic caching, strict PII data masking, and deterministic circuit breakers.

## 🚀 Key Features

* **Hybrid Decision Routing:** Dynamically evaluates system load, intent confidence, and data privacy to route prompts either to a local PyTorch inference engine (RTX) or a Groq Cloud API.
* **Semantic Vector Caching:** Utilizes Qdrant to perform vector embeddings on incoming prompts. Exact matches bypass the GPU entirely for sub-100ms responses, while near-misses trigger automated Retrieval-Augmented Generation (RAG) injections.
* **Deterministic Circuit Breaker:** Protects the cloud API from rate limits. If the cloud fails, the breaker trips to a `HALF-OPEN` canary state and autonomously fails over all traffic to the local GPU.
* **PII Privacy Lock:** An inbound NLP guardrail scans for sensitive financial/personal data. If found, the payload is masked, and the router engages a "Privacy Lock" to enforce local-only GPU processing.
* **Stateful Session Memory:** Leverages Redis `lrange` injection to maintain conversation history entirely on the backend, decoupling memory state from the client browser.
* **Dead Letter Queue (DLQ) & Auditing:** Celery background workers asynchronously audit LLM outputs against strict JSON guardrails, pushing failures to a Redis DLQ for manual inspection.

## 🏗️ System Architecture

The gateway operates across four distinct operational tiers:

1. **Tier 1: Client Gateway (React/Vite)**
   A decoupled frontend featuring a live Command Center, Datadog-style Prometheus Observability dashboard, and DLQ Inspector.
2. **Tier 2: Defense & Orchestration (FastAPI)**
   Handles CORS, rate limiting via Redis IP tracking, PII regex scrubbing, and lightweight embedding for intent classification.
3. **Tier 3: Cache & Context (Redis + Qdrant)**
   Manages session state, the Dead Letter Queue, and the anti-poison semantic cache. 
4. **Tier 4: Compute Engine (Local + Cloud)**
   Executes inference via local GPU hardware with strict semaphore thread locking, falling back to cloud APIs during high traffic.

## 💻 Tech Stack

* **Backend:** FastAPI, Python, PyTorch, Celery, Prometheus Instrumentator
* **Frontend:** React, Vite, Tailwind CSS, shadcn/ui, Lucide Icons
* **Infrastructure:** Docker, Redis, Qdrant Vector Database
* **AI/ML:** Local Hugging Face Models (RTX 4050 6GB VRAM), Groq Cloud API

## ⚙️ Local Development Setup

Ensure Docker Desktop is running, then boot the infrastructure in separate terminal instances:

**1. Start the Databases (Docker)**
`docker start redis-server qdrant-server`

**2. Start the Celery Background Worker**
`celery -A app.tasks worker --loglevel=info --pool=solo`

**3. Start the FastAPI Orchestrator**
`uvicorn app.main:app --reload --port 8000`

**4. Start the React UI**
`npm run dev`

Navigate to `http://localhost:5173` to access the Orchestrator Command Center.

---
*Architected and developed as a high-performance orchestration gateway demonstrating production-ready AI engineering.*