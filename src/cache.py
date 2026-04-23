"""
Meyar Semantic Cache
=====================
Reduces redundant LLM calls by caching audit results for semantically
similar documents. Uses cosine similarity on embeddings to detect
near-duplicate queries.
"""

import json
import hashlib
import logging
import numpy as np
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def is_cacheable_result(result: dict, min_quality: float = 0.0) -> tuple[bool, str]:
    """
    Determine whether an audit result is safe to cache.

    Returns:
        (True, "ok") if cacheable, otherwise (False, reason)
    """
    generation = result.get("generation")
    if not generation:
        return False, "missing_generation"

    try:
        report = json.loads(generation)
    except (json.JSONDecodeError, TypeError):
        return False, "invalid_generation_json"

    if result.get("_generation_degraded"):
        return False, "generation_marked_degraded"

    guardrail_status = str(result.get("guardrail_status", ""))
    if guardrail_status.startswith("REJECTED"):
        return False, "guardrail_rejected"

    doc_type = str(report.get("document_type", "")).strip().lower()
    if doc_type in {"analysis incomplete", "rejected by guardrail"}:
        return False, "degraded_document_type"

    missing = report.get("missing_critical_clauses", []) or []
    if any("unable to parse" in str(item).lower() for item in missing):
        return False, "parse_failure_marker"

    eval_payload = result.get("_evaluation")
    if isinstance(eval_payload, dict):
        score = (eval_payload.get("scores") or {}).get("overall_quality")
        if isinstance(score, (int, float)) and score < min_quality:
            return False, f"overall_quality_below_threshold:{score:.3f}"

    return True, "ok"


class SemanticCache:
    """
    Embedding-based cache that returns previous results when a 
    semantically similar query is detected (above the threshold).
    
    Args:
        embeddings: Embedding model instance (must have .embed_query method)
        threshold: Cosine similarity threshold for cache hit (0.0 - 1.0)
        cache_dir: Directory to persist cache entries
        max_entries: Maximum cache size (oldest evicted first)
    """

    def __init__(
        self,
        embeddings,
        threshold: float = 0.92,
        cache_dir: str = "data/cache",
        max_entries: int = 500
    ):
        self.embeddings = embeddings
        self.threshold = threshold
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries

        # In-memory index: list of {key, embedding, path, timestamp}
        self._index: list[dict] = []
        self._load_index()

        logger.info(
            f"[Cache] Initialized: {len(self._index)} entries, "
            f"threshold={threshold}, dir={cache_dir}"
        )

    def _load_index(self):
        """Load cache index from disk."""
        index_file = self._index_path
        if index_file.exists():
            try:
                raw = json.loads(index_file.read_text(encoding="utf-8"))
                self._index = raw
                logger.info(f"[Cache] Loaded {len(self._index)} cached entries")
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"[Cache] Failed to load index: {e}")
                self._index = []

    def _save_index(self):
        """Persist cache index to disk."""
        self._index_path.write_text(
            json.dumps(self._index, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    @property
    def _index_path(self) -> Path:
        return self.cache_dir / "cache_index.json"

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        a_arr = np.array(a)
        b_arr = np.array(b)
        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (norm_a * norm_b))

    def get(self, query: str) -> Optional[dict]:
        """
        Check if a semantically similar query exists in cache.
        
        Args:
            query: Input text to search for
            
        Returns:
            Cached result dict if found, None otherwise
        """
        if not self._index:
            return None

        try:
            query_embedding = self.embeddings.embed_query(query[:3000])
        except Exception as e:
            logger.warning(f"[Cache] Embedding failed: {e}")
            return None

        best_sim = 0.0
        best_entry = None

        for entry in self._index:
            sim = self._cosine_similarity(query_embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_sim >= self.threshold and best_entry:
            result_path = self.cache_dir / best_entry["path"]
            if result_path.exists():
                try:
                    cached = json.loads(result_path.read_text(encoding="utf-8"))
                    logger.info(
                        f"[Cache] HIT — similarity={best_sim:.4f} "
                        f"(threshold={self.threshold}) key={best_entry['key']}"
                    )
                    print(f"[Cache] ✅ Cache HIT (similarity: {best_sim:.3f})")
                    return cached
                except Exception as e:
                    logger.warning(f"[Cache] Failed to read cached result: {e}")

        logger.info(
            f"[Cache] MISS — best similarity={best_sim:.4f} "
            f"(threshold={self.threshold})"
        )
        return None

    def put(self, query: str, result: dict):
        """
        Store a query result in the cache.
        
        Args:
            query: Input text
            result: Audit result dict to cache
        """
        try:
            embedding = self.embeddings.embed_query(query[:3000])
        except Exception as e:
            logger.warning(f"[Cache] Embedding failed, skipping cache store: {e}")
            return

        # Generate unique key
        key = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        path = f"{key}.json"

        # Store result
        result_file = self.cache_dir / path
        result_to_cache = {
            "generation": result.get("generation"),
            "critic_feedback": result.get("critic_feedback"),
            "document_sources": result.get("document_sources", []),
            "_evaluation": result.get("_evaluation"),
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "_from_cache": True
        }
        result_file.write_text(
            json.dumps(result_to_cache, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # Add to index
        self._index.append({
            "key": key,
            "embedding": embedding,
            "path": path,
            "timestamp": datetime.now(timezone.utc).isoformat()
        })

        # Evict oldest if over limit
        if len(self._index) > self.max_entries:
            evicted = self._index.pop(0)
            evicted_file = self.cache_dir / evicted["path"]
            if evicted_file.exists():
                evicted_file.unlink()
            logger.info(f"[Cache] Evicted oldest entry: {evicted['key']}")

        self._save_index()
        logger.info(f"[Cache] Stored result: key={key}, total={len(self._index)}")

    @property
    def size(self) -> int:
        return len(self._index)

    def clear(self):
        """Clear all cache entries."""
        for entry in self._index:
            f = self.cache_dir / entry["path"]
            if f.exists():
                f.unlink()
        self._index.clear()
        self._save_index()
        logger.info("[Cache] Cleared all entries")
