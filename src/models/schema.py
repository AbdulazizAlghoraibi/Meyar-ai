# src/models/schema.py
from pydantic import BaseModel, Field
from typing import List

class ClauseDiscrepancy(BaseModel):
    clause_name: str = Field(description="The name or subject of the clause (e.g., Confidentiality)")
    standard_requirement: str = Field(description="What the standard regulatory clause requires")
    user_document_status: str = Field(description="What the user document actually states")
    severity: str = Field(description="Risk level: LOW, MEDIUM, or HIGH")
    recommendation: str = Field(description="Actionable advice to fix the discrepancy")
    evidence_source_ids: List[str] = Field(
        default_factory=list,
        description=(
            "Source IDs from retrieved context that support this discrepancy "
            "(for example: SRC-1, SRC-2)."
        ),
    )

class AuditReportSchema(BaseModel):
    document_type: str = Field(description="Classified type of the document (e.g., NDA, Employment)")
    overall_compliance_score: int = Field(description="Score from 0 to 100 representing compliance")
    discrepancies: List[ClauseDiscrepancy] = Field(description="List of found discrepancies")
    missing_critical_clauses: List[str] = Field(description="List of required clauses entirely missing")
    is_compliant: bool = Field(description="True if score > 80 and no HIGH severity discrepancies")