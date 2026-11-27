from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class InvoiceLineItem(BaseModel):
    description: str
    hours: float = Field(default=0.0, description="Number of hours billed, 0 if fixed fee")
    rate: float = Field(default=0.0, description="Unit rate or hourly rate")
    amount: float = Field(description="Total line item amount")


class NormalizedInvoice(BaseModel):
    invoice_id: str
    customer_id: str = Field(default="UNKNOWN")
    customer_name: str = Field(default="UNKNOWN")
    site_id: str = Field(default="UNKNOWN")
    work_order_id: str = Field(default="UNKNOWN")
    total_amount: float
    line_items: List[InvoiceLineItem]


class Layer1RiskOutput(BaseModel):
    invoice_id: str
    risk_score: int = Field(description="Risk score from 0 to 100")
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    reason_codes: List[str] = Field(
        description="Allowed codes: CANCELLED_JOB, RATE_MISMATCH, CONTRACT_COVERAGE_MISMATCH, SITE_MISMATCH, INCOMPLETE_MILESTONE"
    )
    flagged_items: List[str] = Field(description="Specific line items or fields causing the risk")


class Layer2ExplanationOutput(BaseModel):
    invoice_id: str
    summary: str = Field(description="Clear executive summary of why the invoice is risky")
    violated_clauses: List[str] = Field(description="Exact contract or policy clauses cited")
    estimated_leakage_amount: float = Field(description="Dollar amount of billing error or revenue at risk")


class Layer3ActionOutput(BaseModel):
    invoice_id: str
    recommended_action: Literal["HOLD_INVOICE", "ISSUE_CREDIT_MEMO", "REVISE_AND_REISSUE", "APPROVE"]
    corrected_invoice_total: float
    billing_adjustment_steps: List[str] = Field(description="Step-by-step ERP/billing fixes")
    escalation_email_draft: str = Field(description="Ready-to-send email to Operations or Account Manager")