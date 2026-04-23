"""
Meyar Agentic Workflow
=======================
Multi-node LangGraph pipeline for sovereign compliance auditing.

Architecture:
  input_guard → retrieve (hybrid: vector + graph) → generate (+ output guard) → critic → END
                                                        ↑_______________________________|
                                                         (self-correction loop, max 2)
Production Features:
  - Input/Output Guardrails (prompt injection, schema enforcement)
  - Per-node observability tracing with token estimation
  - Automated 5-metric evaluation pipeline
  - Semantic cache for near-duplicate documents
"""

import os
import time
import json
import logging
from typing import TypedDict, List, Optional

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.graphs import Neo4jGraph

from src.models.schema import AuditReportSchema
from src.guardrails import InputGuard, OutputGuard
from src.observability import NodeTrace, WorkflowTrace, TraceLogger
from src.evaluation import MeyarEvaluator
from src.cache import SemanticCache, is_cacheable_result

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════
# State Definition
# ═══════════════════════════════════════════════════════

class MeyarState(TypedDict):
    question: str
    documents: List[str]
    document_sources: List[dict]
    generation: str
    critic_feedback: str
    is_valid: bool
    revision_count: int
    guardrail_status: Optional[str]
    _generation_degraded: bool


# ═══════════════════════════════════════════════════════
# Workflow Engine
# ═══════════════════════════════════════════════════════

class MeyarWorkflow:
    """
    End-to-end agentic RAG workflow for legal document auditing.
    Uses LangGraph for multi-node orchestration with self-correction.
    """

    def __init__(self):
        ollama_base_url = os.getenv(
            "OLLAMA_BASE_URL", "http://host.docker.internal:11434"
        )

        # ── LLM & Embeddings ──
        self.llm = ChatOllama(
            model="llama3",
            temperature=0.0,
            num_ctx=8192,
            base_url=ollama_base_url,
        )
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=ollama_base_url,
        )

        # ── 1. Vector Store (ChromaDB) ──
        self.vector_store = Chroma(
            persist_directory="data/chroma_db",
            embedding_function=self.embeddings,
            collection_name="meyar_clauses",
        )
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})

        # ── 2. Knowledge Graph (Neo4j) ──
        try:
            self.graph = Neo4jGraph(
                url=os.getenv("NEO4J_URI", "bolt://neo4j:7687"),
                username=os.getenv("NEO4J_USER", "neo4j"),
                password=os.getenv("NEO4J_PASSWORD", "meyar_password"),
            )
            self.graph_enabled = True
            logger.info("[Init] Neo4j connected successfully")
        except Exception as e:
            logger.warning(f"[Init] Neo4j unavailable: {e}")
            self.graph_enabled = False

        # ── 3. Guardrails ──
        self.input_guard = InputGuard()
        self.output_guard = OutputGuard()

        # ── 4. Observability ──
        self.trace_logger = TraceLogger()
        self._current_trace: Optional[WorkflowTrace] = None

        # ── 5. Evaluation ──
        self.evaluator = MeyarEvaluator(llm=self.llm)

        # ── 6. Semantic Cache ──
        self.cache = SemanticCache(
            embeddings=self.embeddings,
            threshold=float(os.getenv("MEYAR_CACHE_THRESHOLD", "0.92")),
            cache_dir="data/cache",
        )
        self.cache_min_quality = float(
            os.getenv("MEYAR_CACHE_MIN_QUALITY", "0.40")
        )

        # ── Build LangGraph ──
        self.workflow = StateGraph(MeyarState)
        self._build_graph()

    # ───────────────────────────────────────────────
    # Node 1: Input Guard
    # ───────────────────────────────────────────────

    def input_guard_node(self, state: MeyarState):
        """Validates and sanitizes input before processing."""
        trace = NodeTrace(node_name="input_guard", start_time=time.time())
        question = state["question"]
        trace.input_chars = len(question)
        print("\n[Node: InputGuard] Validating document input...")

        sanitized = self.input_guard.sanitize(question)
        is_valid, message = self.input_guard.validate(sanitized)

        if not is_valid:
            print(f"[Node: InputGuard] ❌ REJECTED: {message}")
            trace.error = message
            trace.end_time = time.time()
            if self._current_trace:
                self._current_trace.add_trace(trace)
                self._current_trace.guardrail_status = "REJECTED"
            return {
                "question": sanitized,
                "guardrail_status": f"REJECTED: {message}",
                "generation": json.dumps({
                    "document_type": "Rejected by Guardrail",
                    "overall_compliance_score": 0,
                    "discrepancies": [],
                    "missing_critical_clauses": [],
                    "is_compliant": False,
                }),
                "is_valid": True,
            }

        print(f"[Node: InputGuard] ✅ Passed ({len(sanitized):,} chars)")
        trace.end_time = time.time()
        if self._current_trace:
            self._current_trace.add_trace(trace)
            self._current_trace.guardrail_status = "PASSED"
        return {"question": sanitized, "guardrail_status": "PASSED"}

    # ───────────────────────────────────────────────
    # Node 2: Hybrid Retrieval (Vector + Graph)
    # ───────────────────────────────────────────────

    def retrieve_node(self, state: MeyarState):
        """Retrieves relevant clauses using semantic search + knowledge graph."""
        trace = NodeTrace(node_name="retrieve", start_time=time.time())

        if state.get("guardrail_status", "").startswith("REJECTED"):
            trace.end_time = time.time()
            if self._current_trace:
                self._current_trace.add_trace(trace)
            return {"documents": [], "document_sources": [], "revision_count": 0}

        question = state["question"]
        trace.input_chars = len(question)
        print("\n[Node: Retrieve] Hybrid retrieval (Vector + Graph)...")

        # A. Semantic Retrieval (ChromaDB)
        semantic_docs = self.retriever.invoke(question)
        documents = []
        document_sources = []

        for doc in semantic_docs:
            content = (doc.page_content or "").strip()
            if not content:
                continue

            source_id = f"SRC-{len(document_sources) + 1}"
            documents.append(f"[{source_id}] {content}")
            document_sources.append({
                "source_id": source_id,
                "source_type": "vector",
                "metadata": dict(getattr(doc, "metadata", {}) or {}),
            })

        print(f"  → Vector: {len(document_sources)} documents retrieved")

        # B. Graph Retrieval (Neo4j)
        if self.graph_enabled:
            try:
                entity_prompt = (
                    "Extract 3 core legal entities or contractual subjects "
                    "from the following text. Return ONLY a comma-separated "
                    "list of keywords. No explanations.\n"
                    f"Text: {question[:800]}"
                )
                response = self.llm.invoke(entity_prompt)
                content = response.content if hasattr(response, "content") else str(response)
                entities = [e.strip() for e in content.split(",") if e.strip()]

                graph_context = []
                for entity in entities[:3]:
                    cypher = """
                    MATCH (n)
                    WHERE any(k in keys(n) WHERE toString(n[k]) CONTAINS $entity)
                    OPTIONAL MATCH (n)-[r]-(m)
                    RETURN labels(n) AS type, n.id AS source,
                           type(r) AS relationship, m.id AS target
                    LIMIT 3
                    """
                    results = self.graph.query(cypher, params={"entity": entity})
                    for rec in results:
                        if rec.get("relationship") and rec.get("target"):
                            graph_context.append({
                                "entity": entity,
                                "relation": (
                                    f"{rec['source']} -> {rec['relationship']} -> {rec['target']}"
                                ),
                            })

                if graph_context:
                    for rel in graph_context:
                        source_id = f"SRC-{len(document_sources) + 1}"
                        documents.append(f"[{source_id}] GRAPH_RELATION {rel['relation']}")
                        document_sources.append({
                            "source_id": source_id,
                            "source_type": "graph",
                            "entity": rel["entity"],
                            "relation": rel["relation"],
                        })
                    print(f"  → Graph: {len(graph_context)} relations for {entities}")

            except Exception as e:
                logger.warning(f"[Retrieve] Graph query skipped: {e}")

        trace.output_chars = sum(len(d) for d in documents)
        trace.end_time = time.time()
        if self._current_trace:
            self._current_trace.add_trace(trace)
        return {
            "documents": documents,
            "document_sources": document_sources,
            "revision_count": 0,
        }

    # ───────────────────────────────────────────────
    # Node 3: Generate (with Output Guard)
    # ───────────────────────────────────────────────

    def generate_node(self, state: MeyarState):
        """Generates structured audit report with schema enforcement."""
        trace = NodeTrace(node_name="generate", start_time=time.time())

        question = state["question"]
        documents = state["documents"]
        document_sources = state.get("document_sources", [])
        available_source_ids = {
            src.get("source_id")
            for src in document_sources
            if isinstance(src, dict) and src.get("source_id")
        }
        feedback = state.get("critic_feedback", "")
        revision = state.get("revision_count", 0)

        print(f"\n[Node: Generate] Iteration {revision + 1}...")
        context = "\n---\n".join(documents)
        trace.input_chars = len(context) + len(question)

        # Explicit JSON schema in the prompt — much more reliable
        # than Ollama tool calling for local models
        json_schema = '''{
  "document_type": "string — legal nature of the contract (e.g., NDA, License Agreement)",
  "overall_compliance_score": "integer 0-100",
  "discrepancies": [
    {
      "clause_name": "string — name of the clause",
      "standard_requirement": "string — what the standard requires",
      "user_document_status": "string — what the document actually states",
      "severity": "LOW | MEDIUM | HIGH",
            "recommendation": "string — actionable fix",
            "evidence_source_ids": ["string — source IDs like SRC-1, SRC-2"]
    }
  ],
  "missing_critical_clauses": ["string — clauses that are entirely absent"],
  "is_compliant": "boolean — true if score > 80 and no HIGH severity"
}'''

        system_instruction = (
            "You are Meyar, a technical compliance NLP engine.\n"
            "TASK: Compare the Target Document against the Standard References.\n"
            "OUTPUT: Respond with ONLY a valid JSON object matching this schema:\n"
            f"{json_schema}\n\n"
            "RULES:\n"
            "- document_type: State the legal nature. NEVER put errors here.\n"
            "- overall_compliance_score: Realistic integer 0-100.\n"
            "- severity: MUST be exactly 'LOW', 'MEDIUM', or 'HIGH'.\n"
            "- Include at least 2-3 discrepancies if any exist.\n"
            "- evidence_source_ids: cite available source IDs (SRC-*) when possible.\n"
            "- If evidence is unclear, return an empty list for evidence_source_ids.\n"
            "- Respond with ONLY the JSON. No markdown, no explanation.\n"
        )

        if revision > 0:
            prompt = (
                f"{system_instruction}\n"
                f"ALERT: Your previous output was rejected.\n"
                f"FEEDBACK: {feedback}\n\n"
                f"Standard References:\n{context}\n\n"
                f"Target Document:\n{question}\n\n"
                "Corrected JSON:"
            )
        else:
            prompt = (
                f"{system_instruction}\n"
                f"Standard References:\n{context}\n\n"
                f"Target Document:\n{question}\n\n"
                "JSON:"
            )

        try:
            # Direct LLM call — no tool calling, just raw text
            response = self.llm.invoke(prompt)
            raw_text = (
                response.content
                if hasattr(response, "content")
                else str(response)
            )
            print(f"  → Raw LLM response: {len(raw_text)} chars")

            # Extract JSON from the response (handles markdown fences, etc.)
            report_dict = self._extract_json(raw_text)

            # Validate with Pydantic
            validated = AuditReportSchema(**report_dict)
            report_dict = validated.model_dump()

            # Apply Output Guardrail
            report_dict = self.output_guard.validate_report(report_dict)
            corrections = report_dict.pop("_guardrail_corrections", [])

            # Keep only evidence references that exist in current retrieval context.
            if available_source_ids:
                for i, disc in enumerate(report_dict.get("discrepancies", [])):
                    raw_sources = disc.get("evidence_source_ids", [])
                    if not isinstance(raw_sources, list):
                        raw_sources = [raw_sources]

                    filtered_sources = [
                        src for src in raw_sources if src in available_source_ids
                    ]
                    if len(filtered_sources) != len(raw_sources):
                        corrections.append(
                            f"Discrepancy [{i}] dropped unknown evidence_source_ids"
                        )
                    disc["evidence_source_ids"] = filtered_sources

            if corrections:
                print(f"  → Output Guard: {len(corrections)} corrections applied")

            generation_json = json.dumps(report_dict, indent=2)
            print(f"  → ✅ Valid structured report generated")
            generation_degraded = False

        except Exception as e:
            logger.error(f"[Generate] Generation failed: {e}")
            print(f"  → ❌ Generation error: {e}")

            # Fallback: try to salvage partial data
            fallback = AuditReportSchema(
                document_type="Analysis Incomplete",
                overall_compliance_score=0,
                discrepancies=[],
                missing_critical_clauses=["Unable to parse — review manually"],
                is_compliant=False,
            )
            generation_json = fallback.model_dump_json()
            generation_degraded = True

        trace.output_chars = len(generation_json)
        trace.end_time = time.time()
        if self._current_trace:
            self._current_trace.add_trace(trace)
        return {
            "generation": generation_json,
            "_generation_degraded": generation_degraded,
        }

    @staticmethod
    def _extract_json(text: str) -> dict:
        """
        Robustly extract a JSON object from LLM output.
        Handles: raw JSON, ```json fences, mixed text with embedded JSON.
        """
        import re

        # 1. Try direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # 2. Try inside markdown code fences
        fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        if fence_match:
            try:
                return json.loads(fence_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # 3. Find the first { ... } block (greedy from first { to last })
        brace_match = re.search(r'\{.*\}', text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        # 4. Nothing worked
        raise ValueError(
            f"Could not extract valid JSON from LLM response "
            f"(length={len(text)}, preview={text[:200]})"
        )

    # ───────────────────────────────────────────────
    # Node 4: Critic (Self-Verification)
    # ───────────────────────────────────────────────

    def critic_node(self, state: MeyarState):
        """QA verification of the generated audit report."""
        trace = NodeTrace(node_name="critic", start_time=time.time())

        generation = state["generation"]
        documents = state["documents"]
        revision = state.get("revision_count", 0)

        print("\n[Node: Critic] Verifying audit quality...")
        context = "\n---\n".join(documents)
        trace.input_chars = len(context) + len(generation)

        prompt = (
            "Task: QA Verification of Compliance Audit.\n"
            "Criteria: Does the JSON audit accurately map discrepancies "
            "between standard references and target documents?\n"
            "Requirement: Flag hallucinated clauses or weak analysis.\n\n"
            f"Reference Data:\n{context}\n\n"
            f"JSON Audit:\n{generation}\n\n"
            "Evaluation (YES/NO) and Reasoning:"
        )

        critic_response = self.llm.invoke(prompt)
        content = (
            critic_response.content
            if hasattr(critic_response, "content")
            else str(critic_response)
        )

        is_valid = "YES" in content.upper()
        revision += 1

        if is_valid:
            print("  → Status: ✅ Validation Passed")
        elif revision >= 2:
            print("  → Status: ⚠️ Max revisions reached, accepting")
            is_valid = True
        else:
            print("  → Status: ❌ Failed, routing to re-generation")

        trace.output_chars = len(content)
        trace.end_time = time.time()
        if self._current_trace:
            self._current_trace.add_trace(trace)
            self._current_trace.total_revisions = revision
        return {
            "is_valid": is_valid,
            "critic_feedback": content,
            "revision_count": revision,
        }

    # ───────────────────────────────────────────────
    # Graph Construction
    # ───────────────────────────────────────────────

    def _should_skip_after_guard(self, state: MeyarState):
        if state.get("guardrail_status", "").startswith("REJECTED"):
            return "rejected"
        return "accepted"

    def _build_graph(self):
        self.workflow.add_node("input_guard", self.input_guard_node)
        self.workflow.add_node("retrieve", self.retrieve_node)
        self.workflow.add_node("generate", self.generate_node)
        self.workflow.add_node("critic", self.critic_node)

        self.workflow.set_entry_point("input_guard")

        self.workflow.add_conditional_edges(
            "input_guard",
            self._should_skip_after_guard,
            {"accepted": "retrieve", "rejected": END},
        )

        self.workflow.add_edge("retrieve", "generate")
        self.workflow.add_edge("generate", "critic")

        self.workflow.add_conditional_edges(
            "critic",
            lambda s: "valid" if s["is_valid"] else "invalid",
            {"valid": END, "invalid": "generate"},
        )

        self.app = self.workflow.compile()

    # ───────────────────────────────────────────────
    # Public API
    # ───────────────────────────────────────────────

    def run(self, question: str) -> dict:
        """
        Execute the full audit pipeline on a document.

        Returns dict with keys:
          - generation: JSON audit report
          - critic_feedback: QA verification text
          - _trace: execution trace summary
          - _evaluation: quality metrics
          - _from_cache: True if served from cache
                    - _cache_eligible: True when result passed cache quality policy
        """
        # 1. Check cache
        cached = self.cache.get(question)
        if cached:
            cached["_from_cache"] = True
            return cached

        # 2. Run pipeline
        self._current_trace = WorkflowTrace()

        result = self.app.invoke({
            "question": question,
            "revision_count": 0,
            "critic_feedback": "",
        })

        # 3. Extract score for trace
        try:
            report = json.loads(result.get("generation", "{}"))
            self._current_trace.final_score = report.get(
                "overall_compliance_score"
            )
        except (json.JSONDecodeError, AttributeError):
            pass

        # 4. Print and persist trace
        self._current_trace.print_summary()
        self.trace_logger.save(self._current_trace)
        result["_trace"] = self._current_trace.summary()

        # 5. Evaluate (skip if rejected)
        guardrail_rejected = str(
            result.get("guardrail_status", "")
        ).startswith("REJECTED")

        if not guardrail_rejected:
            eval_result = self.evaluator.evaluate(
                question=question,
                generation=result.get("generation", "{}"),
                contexts=result.get("documents", []),
                run_id=self._current_trace.run_id,
            )
            result["_evaluation"] = eval_result.to_dict()

        # 6. Cache result only if it passes quality policy
        cache_eligible, cache_reason = is_cacheable_result(
            result,
            min_quality=self.cache_min_quality,
        )
        result["_cache_eligible"] = cache_eligible
        result["_cache_skip_reason"] = None if cache_eligible else cache_reason

        if cache_eligible:
            self.cache.put(question, result)
        else:
            logger.info(f"[Cache] Skipped caching result: {cache_reason}")

        return result