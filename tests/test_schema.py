import pytest
from pydantic import ValidationError

from src.models.schema import AuditReportSchema


def test_schema_allows_missing_evidence_ids_with_default():
    report = AuditReportSchema(
        document_type="NDA",
        overall_compliance_score=88,
        discrepancies=[
            {
                "clause_name": "Termination",
                "standard_requirement": "Termination must define notice period",
                "user_document_status": "Notice period is missing",
                "severity": "MEDIUM",
                "recommendation": "Add notice duration",
            }
        ],
        missing_critical_clauses=["Governing Law"],
        is_compliant=False,
    )

    assert report.discrepancies[0].evidence_source_ids == []


def test_schema_rejects_non_numeric_score():
    with pytest.raises(ValidationError):
        AuditReportSchema(
            document_type="NDA",
            overall_compliance_score="high",
            discrepancies=[],
            missing_critical_clauses=[],
            is_compliant=True,
        )
