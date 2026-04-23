# Meyar - Local-First Legal Audit Prototype

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-121212?style=for-the-badge" />
  <img alt="Ollama" src="https://img.shields.io/badge/Ollama-Local%20LLM-111111?style=for-the-badge" />
  <img alt="ChromaDB" src="https://img.shields.io/badge/ChromaDB-7B61FF?style=for-the-badge" />
  <img alt="Neo4j" src="https://img.shields.io/badge/Neo4j-4581C3?style=for-the-badge&logo=neo4j&logoColor=white" />
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
</p>

<p align="center">
  <img src="assets/screenshots/dashboard-main.png" alt="Meyar dashboard" width="900"/>
</p>

## Table of Contents

- [Project Status](#project-status)
- [What Is Implemented](#what-is-implemented)
- [Architecture Summary](#architecture-summary)
- [Quick Start (Docker)](#quick-start-docker)
- [API Endpoints](#api-endpoints)
- [Local Development](#local-development)
- [Running Tests](#running-tests)
- [Results and Validation](#results-and-validation)
- [Security and Configuration Notes](#security-and-configuration-notes)
- [Repository Layout](#repository-layout)

## Project Status

This repository is an experimental AI/LLM prototype for contract auditing.

It has real implementation (FastAPI service, workflow orchestration, retrieval, guardrails, evaluation logs), but it is not production-ready.

## What Is Implemented

- **FastAPI API**: with sync and async audit endpoints.
- **Workflow orchestration**: using LangGraph with nodes:
  - input guard
  - retrieval (vector + optional graph context)
  - generation
  - critic loop
- **Chroma vector retrieval**: built from CUAD-derived clause data.
- **Optional Neo4j graph**: ingestion and retrieval augmentation.
- **Input and output guardrails**.
- **Structured report schema**: with discrepancy-level evidence source IDs.
- **Semantic cache**: with cache safety policy.
- **Trace logging**: and heuristic evaluation logging.
- **Docker Compose stack**: (API, UI, Neo4j).

<p align="center">
  <img src="assets/screenshots/discrepancies-table.png" alt="Meyar discrepancy mapping" width="900"/>
</p>

## Architecture Summary

```text
Frontend (Nginx static UI)
    -> FastAPI API
        -> Parser (PDF text extraction + chunking)
        -> LangGraph workflow
            input_guard -> retrieve -> generate -> critic -> (optional regenerate)
        -> Observability trace logger
        -> Heuristic evaluation logger
        -> Semantic cache
        -> Optional Neo4j graph retrieval
```

## Quick Start (Docker)

### Prerequisites
* **Docker Desktop**
* **Local Ollama** with models: `llama3`, `nomic-embed-text`

### Steps

```bash
# 1) Pull local models
ollama pull llama3
ollama pull nomic-embed-text

# 2) Build vector store (first time)
python -m src.vector_store

# 3) Start services
docker compose up --build

# 4) Optional: ingest graph data after Neo4j is up
python -m src.ingest_neo4j
```

### Access
* **Frontend**: `http://localhost`
* **API docs**: `http://localhost:8000/docs`
* **Health endpoint**: `http://localhost:8000/api/health`
* **Neo4j browser**: `http://localhost:7474`

---

## API Endpoints
* `POST /api/audit`
* `POST /api/audit/async`
* `GET /api/audit/status/{task_id}`
* `GET /api/health`

## Local Development

```bash
# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.venv/Scripts/activate  

# Install dependencies
pip install -r requirements.txt

# Run the API
python -m src.api

```
## Running Tests
```bash
pytest
```
Test suite coverage is intentionally minimal and practical:

* **Parser behavior**: Validating text extraction.
* **Guardrail behavior**: Ensuring safety filters work.
* **Schema validation**: Checking JSON output structures.
* **Cache safety policy**: Testing semantic cache logic.
* **API health smoke test**: Basic availability check.

## Repository Layout

```text
src/
  api.py
  workflow.py
  parser.py
  guardrails.py
  cache.py
  evaluation.py
  observability.py
  vector_store.py
  ingest_neo4j.py
  middleware.py
  models/schema.py
  frontend/index.html

tests/
  test_parser.py
  test_guardrails.py
  test_schema.py
  test_cache_policy.py
  test_api_health.py
  ```