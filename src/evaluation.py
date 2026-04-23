"""
Meyar Evaluation Module
========================
Automated quality evaluation pipeline for the RAG audit system.
Includes RAGAS-inspired metrics and custom domain-specific metrics.

Metrics:
  - Faithfulness: Does the generation stick to retrieved context?
  - Answer Relevancy: Is the output relevant to the input question?
  - Context Precision: Are the retrieved documents relevant?
  - Clause Coverage: Custom metric for legal compliance domain.
  - Schema Validity: Does the output match the expected schema?
"""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Holds evaluation scores for a single audit run."""
    run_id: str = ""
    evaluation_mode: str = "heuristic"
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    clause_coverage: float = 0.0
    schema_validity: float = 0.0
    overall_quality: float = 0.0
    details: dict = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "evaluation_mode": self.evaluation_mode,
            "scores": {
                "faithfulness": self.faithfulness,
                "answer_relevancy": self.answer_relevancy,
                "context_precision": self.context_precision,
                "clause_coverage": self.clause_coverage,
                "schema_validity": self.schema_validity,
                "overall_quality": self.overall_quality,
            },
            "details": self.details
        }


class MeyarEvaluator:
    """
    Evaluates Meyar audit outputs using lightweight heuristic metrics.
    This module does not currently run LLM-as-judge evaluation.
    """

    # Expected schema fields for a valid audit report
    REQUIRED_FIELDS = [
        "document_type", "overall_compliance_score", "discrepancies",
        "missing_critical_clauses", "is_compliant"
    ]
    REQUIRED_DISCREPANCY_FIELDS = [
        "clause_name", "standard_requirement", "user_document_status",
        "severity", "recommendation"
    ]

    # Standard clause categories that should be checked
    STANDARD_CLAUSES = [
        "Governing Law", "Confidentiality", "Termination",
        "Indemnification", "Limitation of Liability",
        "Intellectual Property", "Non-Compete", "Non-Solicitation",
        "Force Majeure", "Dispute Resolution", "Assignment",
        "Insurance", "Warranty", "Audit Rights"
    ]

    def __init__(self, llm=None):
        """
        Args:
            llm: Optional placeholder for future LLM-as-judge evaluation.
                 Current implementation uses heuristic-only scoring.
        """
        self.llm = llm
        if llm is not None:
            logger.info("[Eval] llm parameter received but not used in heuristic mode")
        self.eval_log_dir = Path("data/evaluations")
        self.eval_log_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        question: str,
        generation: str,
        contexts: list[str],
        run_id: str = ""
    ) -> EvaluationResult:
        """
        Run full evaluation pipeline on an audit output.

        Args:
            question: Original input document text
            generation: Generated audit report (JSON string)
            contexts: Retrieved context documents
            run_id: Optional run identifier

        Returns:
            EvaluationResult with all metric scores
        """
        result = EvaluationResult(run_id=run_id)
        result.details["evaluation_mode"] = result.evaluation_mode

        # Parse generation
        try:
            report = json.loads(generation)
        except (json.JSONDecodeError, TypeError):
            logger.error("[Eval] Generation is not valid JSON")
            result.details["parse_error"] = "Generation is not valid JSON"
            return result

        # 1. Schema Validity
        result.schema_validity = self._eval_schema_validity(report)

        # 2. Faithfulness (context grounding)
        result.faithfulness = self._eval_faithfulness(report, contexts)

        # 3. Answer Relevancy
        result.answer_relevancy = self._eval_answer_relevancy(
            question, report
        )

        # 4. Context Precision
        result.context_precision = self._eval_context_precision(
            question, contexts
        )

        # 5. Clause Coverage (domain-specific)
        result.clause_coverage = self._eval_clause_coverage(report)

        # 6. Overall quality (weighted average)
        weights = {
            "faithfulness": 0.30,
            "answer_relevancy": 0.20,
            "context_precision": 0.15,
            "clause_coverage": 0.15,
            "schema_validity": 0.20,
        }
        result.overall_quality = round(
            result.faithfulness * weights["faithfulness"]
            + result.answer_relevancy * weights["answer_relevancy"]
            + result.context_precision * weights["context_precision"]
            + result.clause_coverage * weights["clause_coverage"]
            + result.schema_validity * weights["schema_validity"],
            3
        )

        # Log results
        self._log_result(result)
        self._print_result(result)

        return result

    def _eval_schema_validity(self, report: dict) -> float:
        """Check if the report contains all required fields with valid values."""
        total_checks = 0
        passed_checks = 0
        issues = []

        # Top-level field presence
        for f in self.REQUIRED_FIELDS:
            total_checks += 1
            if f in report:
                passed_checks += 1
            else:
                issues.append(f"Missing field: {f}")

        # Score range check
        total_checks += 1
        score = report.get("overall_compliance_score", -1)
        if isinstance(score, (int, float)) and 0 <= score <= 100:
            passed_checks += 1
        else:
            issues.append(f"Invalid score: {score}")

        # is_compliant type check
        total_checks += 1
        if isinstance(report.get("is_compliant"), bool):
            passed_checks += 1
        else:
            issues.append("is_compliant is not boolean")

        # Discrepancy fields check
        for i, disc in enumerate(report.get("discrepancies", [])):
            for df in self.REQUIRED_DISCREPANCY_FIELDS:
                total_checks += 1
                if df in disc and disc[df]:
                    passed_checks += 1
                else:
                    issues.append(f"Discrepancy[{i}] missing: {df}")

            # Severity validation
            total_checks += 1
            if str(disc.get("severity", "")).upper() in ("LOW", "MEDIUM", "HIGH"):
                passed_checks += 1
            else:
                issues.append(f"Discrepancy[{i}] invalid severity: {disc.get('severity')}")

        if issues:
            logger.info(f"[Eval:Schema] Issues: {issues[:5]}")

        return round(passed_checks / max(total_checks, 1), 3)

    def _eval_faithfulness(self, report: dict, contexts: list[str]) -> float:
        """
        Checks if claims in the report are grounded in the retrieved contexts.
        Heuristic approach: checks if key phrases from the report appear in contexts.
        """
        if not contexts:
            return 0.0

        context_text = " ".join(contexts).lower()
        grounded_claims = 0
        total_claims = 0

        # Check discrepancy standard_requirement against context
        for disc in report.get("discrepancies", []):
            total_claims += 1
            std_req = str(disc.get("standard_requirement", "")).lower()

            # Extract key terms (3+ character words)
            key_terms = [w for w in re.findall(r'\b\w{3,}\b', std_req)]
            if not key_terms:
                continue

            # Check if majority of key terms appear in context
            matches = sum(1 for term in key_terms if term in context_text)
            if len(key_terms) > 0 and (matches / len(key_terms)) >= 0.3:
                grounded_claims += 1

        # Check document_type against context
        total_claims += 1
        doc_type = str(report.get("document_type", "")).lower()
        if any(word in context_text for word in doc_type.split() if len(word) > 3):
            grounded_claims += 1

        return round(grounded_claims / max(total_claims, 1), 3)

    def _eval_answer_relevancy(self, question: str, report: dict) -> float:
        """
        Checks if the audit report is relevant to the input document.
        Heuristic: overlap between question key terms and report content.
        """
        question_lower = question.lower()
        report_text = json.dumps(report, ensure_ascii=False).lower()

        # Extract significant terms from question (4+ chars, top 50)
        q_terms = set(re.findall(r'\b\w{4,}\b', question_lower))
        if not q_terms:
            return 0.5  # Neutral if no terms

        # Sample up to 50 terms
        q_sample = list(q_terms)[:50]
        matches = sum(1 for term in q_sample if term in report_text)

        relevancy = matches / len(q_sample)
        return round(min(relevancy * 2, 1.0), 3)  # Scale up, cap at 1.0

    def _eval_context_precision(
        self, question: str, contexts: list[str]
    ) -> float:
        """
        Checks if retrieved contexts are relevant to the question.
        Higher score = more relevant contexts.
        """
        if not contexts:
            return 0.0

        question_lower = question.lower()
        q_terms = set(re.findall(r'\b\w{4,}\b', question_lower))

        if not q_terms:
            return 0.5

        q_sample = list(q_terms)[:30]
        relevant_contexts = 0

        for ctx in contexts:
            ctx_lower = ctx.lower()
            overlap = sum(1 for t in q_sample if t in ctx_lower)
            if overlap / len(q_sample) >= 0.1:
                relevant_contexts += 1

        return round(relevant_contexts / len(contexts), 3)

    def _eval_clause_coverage(self, report: dict) -> float:
        """
        Domain-specific metric: What percentage of standard clause categories
        are addressed in the report (either as discrepancies or missing clauses)?
        """
        addressed = set()

        # From discrepancies
        for disc in report.get("discrepancies", []):
            clause = str(disc.get("clause_name", "")).lower()
            for std in self.STANDARD_CLAUSES:
                if std.lower() in clause or clause in std.lower():
                    addressed.add(std)
                    break

        # From missing clauses
        for missing in report.get("missing_critical_clauses", []):
            missing_lower = str(missing).lower()
            for std in self.STANDARD_CLAUSES:
                if std.lower() in missing_lower or missing_lower in std.lower():
                    addressed.add(std)
                    break

        coverage = len(addressed) / len(self.STANDARD_CLAUSES)
        return round(coverage, 3)

    def _log_result(self, result: EvaluationResult):
        """Persist evaluation result to JSONL log file."""
        log_file = self.eval_log_dir / "evaluation_log.jsonl"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        logger.info(f"[Eval] Result saved: overall={result.overall_quality}")

    def _print_result(self, result: EvaluationResult):
        """Pretty-print evaluation results."""
        print("\n" + "─" * 50)
        print("  📊 EVALUATION RESULTS")
        print("─" * 50)

        def bar(score: float, width: int = 20) -> str:
            filled = int(score * width)
            return "█" * filled + "░" * (width - filled)

        scores = [
            ("Faithfulness", result.faithfulness),
            ("Answer Relevancy", result.answer_relevancy),
            ("Context Precision", result.context_precision),
            ("Clause Coverage", result.clause_coverage),
            ("Schema Validity", result.schema_validity),
        ]

        for name, score in scores:
            pct = f"{score*100:.1f}%"
            print(f"  {name:20s} {bar(score)} {pct:>6s}")

        print("─" * 50)
        overall_pct = f"{result.overall_quality*100:.1f}%"
        print(f"  {'OVERALL QUALITY':20s} {bar(result.overall_quality)} {overall_pct:>6s}")
        print("─" * 50 + "\n")
