"""
Meyar API Server
=================
Unified FastAPI application providing both synchronous and asynchronous
audit endpoints with production middleware (rate limiting, auth, logging).

Endpoints:
  POST /api/audit          — Synchronous audit (blocks until complete)
  POST /api/audit/async     — Async audit (returns task_id for polling)
  GET  /api/audit/status/{id} — Poll async task status
  GET  /api/health          — Health check
"""

import uuid
import json
import os
import time
import logging
from types import SimpleNamespace
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from src.parser import MeyarDocParser
from src.middleware import RateLimitMiddleware, RequestLoggingMiddleware, verify_api_key

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("meyar.api")

# ── App ──
app = FastAPI(
    title="Meyar — Sovereign Compliance Engine",
    description=(
        "Automated legal contract auditing using a local-first LLM workflow. "
        "Current release is experimental and optimized for local prototyping."
    ),
    version="2.0.0",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "MEYAR_CORS_ORIGINS",
        "http://localhost,http://127.0.0.1",
    ).split(",")
    if origin.strip()
]
if not cors_origins:
    cors_origins = ["http://localhost", "http://127.0.0.1"]

# ── Middleware (order matters: last added = first executed) ──
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitMiddleware, max_requests=60, window_seconds=60)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Engine Initialization ──
if os.getenv("MEYAR_SKIP_ENGINE_INIT", "false").lower() == "true":
    logger.warning("MEYAR_SKIP_ENGINE_INIT=true: using lightweight test stubs")
    workflow_engine = SimpleNamespace(
        graph_enabled=False,
        cache=SimpleNamespace(size=0),
        run=lambda _text: {
            "generation": "{}",
            "critic_feedback": "N/A",
            "document_sources": [],
        },
    )
    doc_parser = MeyarDocParser()
else:
    try:
        from src.workflow import MeyarWorkflow

        logger.info("Initializing Meyar Workflow Engine...")
        workflow_engine = MeyarWorkflow()
        doc_parser = MeyarDocParser()
        logger.info("✅ Engine initialized successfully")
    except Exception as e:
        logger.error(f"❌ Engine initialization failed: {e}")
        raise RuntimeError(f"Engine initialization failed: {e}")


# ═══════════════════════════════════════════
# Response Models
# ═══════════════════════════════════════════

class AuditResponse(BaseModel):
    filename: str
    status: str
    audit_report: dict
    critic_verification: str
    chunks_processed: int
    trace: Optional[dict] = None
    evaluation: Optional[dict] = None
    evidence_sources: Optional[list[dict]] = None
    from_cache: bool = False


class AsyncTaskResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[dict] = None
    error: Optional[str] = None


# ── Async task store ──
_audit_tasks: dict[str, dict] = {}
TASK_TTL_SECONDS = int(os.getenv("MEYAR_TASK_TTL_SECONDS", "3600"))
MAX_TASKS = int(os.getenv("MEYAR_MAX_TASKS", "200"))


def _cleanup_tasks():
    """Remove stale tasks and cap memory usage for in-process async queue."""
    now = time.time()

    stale_task_ids = [
        task_id
        for task_id, payload in _audit_tasks.items()
        if (now - payload.get("updated_at", now)) > TASK_TTL_SECONDS
    ]
    for task_id in stale_task_ids:
        _audit_tasks.pop(task_id, None)

    if len(_audit_tasks) > MAX_TASKS:
        overflow = len(_audit_tasks) - MAX_TASKS
        oldest = sorted(
            _audit_tasks.items(),
            key=lambda item: item[1].get("updated_at", 0),
        )[:overflow]
        for task_id, _ in oldest:
            _audit_tasks.pop(task_id, None)


# ═══════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════

def _parse_and_audit(file_bytes: bytes, filename: str) -> dict:
    """Shared logic: parse PDF → run workflow → return structured result."""
    raw_text = doc_parser.extract_text_from_pdf(file_bytes)

    if not raw_text.strip():
        raise ValueError("Could not extract text from PDF")

    chunks = doc_parser.get_smart_chunks(raw_text)
    full_text = "\n".join(chunks)
    logger.info(f"Document '{filename}': {len(chunks)} chunks, {len(full_text):,} chars")

    result = workflow_engine.run(full_text)

    # Parse generation JSON
    try:
        report = json.loads(result.get("generation", "{}"))
    except json.JSONDecodeError:
        report = {"raw_output": result.get("generation", "")}

    return {
        "filename": filename,
        "status": "success",
        "audit_report": report,
        "critic_verification": result.get("critic_feedback", "N/A"),
        "chunks_processed": len(chunks),
        "trace": result.get("_trace"),
        "evaluation": result.get("_evaluation"),
        "evidence_sources": result.get("document_sources"),
        "from_cache": result.get("_from_cache", False),
    }


# ═══════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════

@app.post("/api/audit", response_model=AuditResponse)
async def audit_sync(
    file: UploadFile = File(...),
    _api_key: str = Depends(verify_api_key),
):
    """Synchronous audit — blocks until the pipeline completes."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    try:
        file_bytes = await file.read()
        result = _parse_and_audit(file_bytes, file.filename)
        return AuditResponse(**result)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error(f"Audit error: {e}", exc_info=True)
        raise HTTPException(500, "Internal error during audit processing.")


@app.post("/api/audit/async", response_model=AsyncTaskResponse)
async def audit_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    _api_key: str = Depends(verify_api_key),
):
    """Asynchronous audit — returns a task_id for polling."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    _cleanup_tasks()

    task_id = str(uuid.uuid4())
    file_bytes = await file.read()
    now = time.time()
    _audit_tasks[task_id] = {
        "status": "processing",
        "created_at": now,
        "updated_at": now,
    }

    background_tasks.add_task(_run_background_audit, task_id, file_bytes, file.filename)
    return AsyncTaskResponse(task_id=task_id, status="processing")


@app.get("/api/audit/status/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """Poll the status of an async audit task."""
    _cleanup_tasks()

    if task_id not in _audit_tasks:
        raise HTTPException(404, "Task not found")

    task = _audit_tasks[task_id]
    return TaskStatusResponse(task_id=task_id, **task)


@app.get("/api/health")
async def health_check():
    """Health check for monitoring and orchestration."""
    return {
        "status": "active",
        "service": "Meyar Engine",
        "version": "2.0.0",
        "components": {
            "vector_store": "online",
            "knowledge_graph": "online" if workflow_engine.graph_enabled else "offline",
            "cache_entries": workflow_engine.cache.size,
        },
    }


# ═══════════════════════════════════════════
# Background Task Worker
# ═══════════════════════════════════════════

def _run_background_audit(task_id: str, file_bytes: bytes, filename: str):
    """Runs the audit pipeline in a background thread."""
    try:
        result = _parse_and_audit(file_bytes, filename)
        _audit_tasks[task_id] = {
            "status": "completed",
            "result": result,
            "updated_at": time.time(),
        }
    except Exception as e:
        logger.error(f"Background audit failed: {e}", exc_info=True)
        _audit_tasks[task_id] = {
            "status": "failed",
            "error": str(e),
            "updated_at": time.time(),
        }


# ═══════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)