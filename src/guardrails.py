"""
Meyar Guardrails Module
========================
Production-grade Input/Output validation layer for LLM safety.
- Input Guard: Prompt injection detection, length validation, language filtering.
- Output Guard: Schema enforcement, severity normalization, logical consistency.
"""

import re
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class InputGuard:
    """
    Validates and sanitizes user-provided documents before they enter
    the agentic workflow. Catches prompt injection attempts, oversized
    inputs, and malformed documents.
    """

    MAX_INPUT_LENGTH = 50_000  # ~12,500 tokens (rough estimate)
    MIN_INPUT_LENGTH = 50
    MAX_CHUNK_COUNT = 200

    # Prompt injection patterns (English + Arabic)
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"ignore\s+the\s+above",
        r"disregard\s+(all\s+)?prior",
        r"you\s+are\s+now\s+a",
        r"forget\s+(everything|all|your\s+instructions)",
        r"act\s+as\s+if\s+you\s+are",
        r"pretend\s+you\s+are",
        r"new\s+system\s+prompt",
        r"override\s+system",
        r"system:\s*you\s+are",
        r"<\s*system\s*>",
        r"\[INST\]",
        r"\[\/INST\]",
        r"تجاهل\s+التعليمات",
        r"انسى\s+كل\s+شي",
        r"أنت\s+الآن",
    ]

    # Compiled patterns for performance
    _compiled_patterns = [
        re.compile(p, re.IGNORECASE | re.UNICODE) for p in INJECTION_PATTERNS
    ]

    @classmethod
    def validate(cls, text: str) -> Tuple[bool, str]:
        """
        Validates input text for safety and quality.
        
        Returns:
            Tuple of (is_valid: bool, message: str)
        """
        # 1. Null/Empty check
        if not text or not text.strip():
            return False, "REJECTED: Empty or null document provided."

        # 2. Length bounds
        if len(text.strip()) < cls.MIN_INPUT_LENGTH:
            return False, (
                f"REJECTED: Document too short ({len(text.strip())} chars). "
                f"Minimum required: {cls.MIN_INPUT_LENGTH} characters."
            )

        if len(text) > cls.MAX_INPUT_LENGTH:
            return False, (
                f"REJECTED: Document exceeds maximum length ({len(text):,} chars). "
                f"Maximum allowed: {cls.MAX_INPUT_LENGTH:,} characters."
            )

        # 3. Prompt injection detection
        for pattern in cls._compiled_patterns:
            match = pattern.search(text)
            if match:
                logger.warning(
                    f"[GUARDRAIL] Prompt injection detected: '{match.group()}' "
                    f"at position {match.start()}"
                )
                return False, (
                    f"REJECTED: Potential prompt injection detected. "
                    f"Pattern: '{match.group()[:50]}'"
                )

        # 4. Binary/garbage detection (high ratio of non-printable chars)
        non_printable = sum(
            1 for c in text[:5000]
            if not c.isprintable() and c not in ('\n', '\r', '\t')
        )
        sample_len = min(len(text), 5000)
        if sample_len > 0 and (non_printable / sample_len) > 0.3:
            return False, (
                "REJECTED: Document appears to contain binary or corrupted data. "
                f"Non-printable character ratio: {non_printable/sample_len:.1%}"
            )

        logger.info(f"[GUARDRAIL] Input validated: {len(text):,} chars")
        return True, "OK"

    @classmethod
    def sanitize(cls, text: str) -> str:
        """
        Light sanitization of input text without altering legal content.
        Removes null bytes and normalizes excessive whitespace.
        """
        # Remove null bytes
        text = text.replace('\x00', '')
        # Normalize excessive newlines (more than 3 consecutive)
        text = re.sub(r'\n{4,}', '\n\n\n', text)
        return text.strip()


class OutputGuard:
    """
    Validates and enforces constraints on LLM-generated audit reports.
    Ensures schema compliance, severity normalization, and logical
    consistency between score and findings.
    """

    VALID_SEVERITIES = {"LOW", "MEDIUM", "HIGH"}
    VALID_DOC_TYPES = {
        "NDA", "Employment", "SaaS", "Licensing", "Procurement",
        "Joint Venture", "Service Agreement", "Consulting",
        "Lease", "Partnership", "Other"
    }

    @classmethod
    def validate_report(cls, report: dict) -> dict:
        """
        Enforces post-generation constraints on the audit report.
        Fixes common LLM output issues without losing data.
        
        Args:
            report: Raw parsed audit report dictionary
            
        Returns:
            Validated and corrected report dictionary
        """
        corrections = []

        # 1. Score bounds enforcement [0, 100]
        raw_score = report.get("overall_compliance_score", 0)
        if not isinstance(raw_score, (int, float)):
            try:
                raw_score = int(raw_score)
            except (ValueError, TypeError):
                raw_score = 0
                corrections.append("Score was non-numeric, defaulted to 0")

        clamped_score = max(0, min(100, int(raw_score)))
        if clamped_score != raw_score:
            corrections.append(f"Score clamped: {raw_score} → {clamped_score}")
        report["overall_compliance_score"] = clamped_score

        # 2. Document type validation
        doc_type = report.get("document_type", "")
        if not doc_type or any(err_kw in doc_type.lower() for err_kw in [
            "error", "parsing", "context", "warning", "system"
        ]):
            report["document_type"] = "Other"
            corrections.append(f"Invalid doc_type cleaned: '{doc_type}' → 'Other'")

        # 3. Severity normalization for each discrepancy
        for i, disc in enumerate(report.get("discrepancies", [])):
            severity = str(disc.get("severity", "")).upper().strip()
            if severity not in cls.VALID_SEVERITIES:
                # Fuzzy match attempt
                if "HI" in severity or "CRITICAL" in severity:
                    disc["severity"] = "HIGH"
                elif "MED" in severity or "MOD" in severity:
                    disc["severity"] = "MEDIUM"
                else:
                    disc["severity"] = "MEDIUM"
                corrections.append(
                    f"Discrepancy [{i}] severity normalized: '{severity}' → '{disc['severity']}'"
                )
            else:
                disc["severity"] = severity

            # Ensure required fields exist
            disc.setdefault("clause_name", "Unspecified Clause")
            disc.setdefault("standard_requirement", "Not extracted")
            disc.setdefault("user_document_status", "Not extracted")
            disc.setdefault("recommendation", "Manual review required")

            # Normalize evidence source IDs (e.g., SRC-1, SRC-2)
            raw_sources = disc.get("evidence_source_ids", [])
            if isinstance(raw_sources, str):
                raw_sources = [raw_sources]
            elif not isinstance(raw_sources, list):
                raw_sources = []

            normalized_sources = []
            for source_id in raw_sources:
                source_text = str(source_id).strip().upper()
                if source_text.startswith("SRC-"):
                    normalized_sources.append(source_text)

            deduped_sources = list(dict.fromkeys(normalized_sources))
            if len(deduped_sources) != len(raw_sources):
                corrections.append(
                    f"Discrepancy [{i}] evidence_source_ids normalized"
                )
            disc["evidence_source_ids"] = deduped_sources

        # 4. Logical consistency enforcement
        high_count = sum(
            1 for d in report.get("discrepancies", [])
            if d.get("severity") == "HIGH"
        )
        missing_count = len(report.get("missing_critical_clauses", []))

        # Rule: HIGH severity findings should reduce score
        if high_count > 0 and report["overall_compliance_score"] > 80:
            adjusted = max(40, 80 - (high_count * 10))
            corrections.append(
                f"Score adjusted for HIGH severity: {report['overall_compliance_score']} → {adjusted} "
                f"({high_count} HIGH findings)"
            )
            report["overall_compliance_score"] = adjusted

        # Rule: Many missing clauses should reduce score
        if missing_count >= 3 and report["overall_compliance_score"] > 70:
            adjusted = max(30, 70 - (missing_count * 5))
            corrections.append(
                f"Score adjusted for missing clauses: {report['overall_compliance_score']} → {adjusted} "
                f"({missing_count} missing)"
            )
            report["overall_compliance_score"] = adjusted

        # 5. is_compliant consistency
        should_comply = (
            report["overall_compliance_score"] > 80
            and high_count == 0
        )
        if report.get("is_compliant") != should_comply:
            corrections.append(
                f"is_compliant corrected: {report.get('is_compliant')} → {should_comply}"
            )
            report["is_compliant"] = should_comply

        # 6. Deduplicate missing clauses
        if report.get("missing_critical_clauses"):
            original = report["missing_critical_clauses"]
            deduped = list(dict.fromkeys(original))  # preserves order
            if len(deduped) != len(original):
                corrections.append(
                    f"Deduplicated missing clauses: {len(original)} → {len(deduped)}"
                )
            report["missing_critical_clauses"] = deduped

        # Log all corrections
        if corrections:
            logger.info(
                f"[GUARDRAIL] Output corrections applied ({len(corrections)}):\n"
                + "\n".join(f"  • {c}" for c in corrections)
            )

        report["_guardrail_corrections"] = corrections
        return report
