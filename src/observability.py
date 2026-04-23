"""
Meyar Observability Module
===========================
Per-node latency tracing, token estimation, and structured audit logging
for monitoring agentic workflow performance in production.
"""

import time
import json
import uuid
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class NodeTrace:
    """Records execution metadata for a single workflow node."""
    node_name: str
    start_time: float = 0.0
    end_time: float = 0.0
    input_chars: int = 0
    output_chars: int = 0
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        """Execution time in milliseconds."""
        if self.end_time and self.start_time:
            return round((self.end_time - self.start_time) * 1000, 2)
        return 0.0

    @property
    def input_tokens_est(self) -> int:
        """Rough token estimate (~4 chars per token for English)."""
        return self.input_chars // 4

    @property
    def output_tokens_est(self) -> int:
        return self.output_chars // 4


@dataclass
class WorkflowTrace:
    """Aggregates traces for an entire workflow execution run."""
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    traces: list = field(default_factory=list)
    total_revisions: int = 0
    final_score: Optional[int] = None
    guardrail_status: str = "N/A"
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def add_trace(self, trace: NodeTrace):
        """Add a completed node trace."""
        self.traces.append(trace)
        logger.info(
            f"[Trace:{self.run_id}] Node '{trace.node_name}' completed "
            f"in {trace.latency_ms}ms | "
            f"Input: ~{trace.input_tokens_est} tokens | "
            f"Output: ~{trace.output_tokens_est} tokens"
            + (f" | ERROR: {trace.error}" if trace.error else "")
        )

    @property
    def total_latency_ms(self) -> float:
        """Total pipeline execution time."""
        return round(sum(t.latency_ms for t in self.traces), 2)

    @property
    def total_input_tokens(self) -> int:
        return sum(t.input_tokens_est for t in self.traces)

    @property
    def total_output_tokens(self) -> int:
        return sum(t.output_tokens_est for t in self.traces)

    @property
    def node_count(self) -> int:
        return len(self.traces)

    def summary(self) -> dict:
        """Returns a human-readable summary of the workflow execution."""
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "total_latency_ms": self.total_latency_ms,
            "total_latency_readable": f"{self.total_latency_ms / 1000:.1f}s",
            "nodes_executed": self.node_count,
            "total_revisions": self.total_revisions,
            "guardrail_status": self.guardrail_status,
            "final_score": self.final_score,
            "estimated_tokens": {
                "input": self.total_input_tokens,
                "output": self.total_output_tokens,
                "total": self.total_input_tokens + self.total_output_tokens
            },
            "node_breakdown": [
                {
                    "node": t.node_name,
                    "latency_ms": t.latency_ms,
                    "input_tokens": t.input_tokens_est,
                    "output_tokens": t.output_tokens_est,
                    "error": t.error
                }
                for t in self.traces
            ]
        }

    def to_log(self) -> str:
        """Serialized JSON string for structured logging."""
        return json.dumps(self.summary(), indent=2, ensure_ascii=False)

    def print_summary(self):
        """Pretty-print the execution summary to console."""
        s = self.summary()
        print("\n" + "=" * 60)
        print(f"  WORKFLOW TRACE — Run ID: {s['run_id']}")
        print("=" * 60)
        print(f"  Timestamp:    {s['timestamp']}")
        print(f"  Total Time:   {s['total_latency_readable']}")
        print(f"  Nodes Run:    {s['nodes_executed']}")
        print(f"  Revisions:    {s['total_revisions']}")
        print(f"  Guardrail:    {s['guardrail_status']}")
        print(f"  Final Score:  {s['final_score']}")
        print(f"  Est. Tokens:  {s['estimated_tokens']['total']:,} total "
              f"({s['estimated_tokens']['input']:,} in / "
              f"{s['estimated_tokens']['output']:,} out)")
        print("-" * 60)
        for node in s["node_breakdown"]:
            status = "✅" if not node["error"] else "❌"
            print(f"  {status} {node['node']:15s} | {node['latency_ms']:>8.1f}ms | "
                  f"~{node['input_tokens']:>5} → ~{node['output_tokens']:>5} tokens")
        print("=" * 60 + "\n")


class TraceLogger:
    """
    Persists workflow traces to a JSON Lines file for historical analysis.
    Each line is one complete workflow execution trace.
    """

    def __init__(self, log_dir: str = "data/traces"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "workflow_traces.jsonl"

    def save(self, trace: WorkflowTrace):
        """Append a workflow trace to the log file."""
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace.summary(), ensure_ascii=False) + "\n")
        logger.info(f"[TraceLogger] Saved trace {trace.run_id} to {self.log_file}")

    def get_recent(self, n: int = 10) -> list:
        """Read the last N traces from the log."""
        if not self.log_file.exists():
            return []
        lines = self.log_file.read_text(encoding="utf-8").strip().split("\n")
        recent = lines[-n:]
        return [json.loads(line) for line in recent if line.strip()]
