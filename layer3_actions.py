import json
from typing import List, Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from schemas import Layer1RiskOutput, Layer2ExplanationOutput, Layer3ActionOutput

TEXT_MODEL = "llama3.2"


class BillingFix(BaseModel):
    recommended_action: Literal["HOLD_INVOICE", "ISSUE_CREDIT_MEMO", "REVISE_AND_REISSUE", "APPROVE"]
    corrected_invoice_total: float
    billing_adjustment_steps: List[str] = Field(description="Concrete steps for the ERP/billing team")


def generate_corrective_actions(
    risk_output: Layer1RiskOutput,
    explanation_output: Layer2ExplanationOutput,
    invoice_data: dict
) -> Layer3ActionOutput:
    """
    Layer 3 Multi-Agent Coordinator using local Llama 3.2:
    Sub-Agent A computes the financial/ERP adjustment.
    Sub-Agent B drafts the operational escalation email based on Sub-Agent A's fix.
    """
    llm = ChatOllama(model=TEXT_MODEL, temperature=0)

    # --- SUB-AGENT A: Billing Reconciliation Agent ---
    billing_llm = llm.with_structured_output(BillingFix)
    billing_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Senior Billing Reconciliation Agent in an Order-to-Cash Control Tower. "
            "Based on the detected risk and contract audit, determine the required invoice disposition, "
            "compute the exact corrected invoice total, and list step-by-step ERP corrections."
        ),
        (
            "human",
            "Original Invoice Total: {original_total}\n"
            "Invoice Details: {invoice}\n"
            "Risk Output: {risk}\n"
            "Audit Explanation: {explanation}"
        )
    ])

    billing_fix: BillingFix = (billing_prompt | billing_llm).invoke({
        "original_total": invoice_data.get("total_amount", 0.0),
        "invoice": json.dumps(invoice_data, indent=2),
        "risk": risk_output.model_dump_json(indent=2),
        "explanation": explanation_output.model_dump_json(indent=2)
    })

    # --- SUB-AGENT B: Operations & Communications Agent ---
    comms_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an Operations Escalation Agent. Write a concise, professional internal email "
            "to the Service Delivery Manager and Billing Lead summarizing the billing discrepancy, "
            "citing the violated policy, and stating the required corrective action before the invoice reaches the client."
        ),
        (
            "human",
            "Invoice ID: {invoice_id}\n"
            "Customer: {customer_name}\n"
            "Audit Summary: {summary}\n"
            "Violated Clauses: {clauses}\n"
            "Recommended Action: {action}\n"
            "Corrected Total: ${corrected_total:.2f}"
        )
    ])

    email_response = (comms_prompt | llm).invoke({
        "invoice_id": risk_output.invoice_id,
        "customer_name": invoice_data.get("customer_name", "Client"),
        "summary": explanation_output.summary,
        "clauses": ", ".join(explanation_output.violated_clauses),
        "action": billing_fix.recommended_action,
        "corrected_total": billing_fix.corrected_invoice_total
    })

    return Layer3ActionOutput(
        invoice_id=risk_output.invoice_id,
        recommended_action=billing_fix.recommended_action,
        corrected_invoice_total=billing_fix.corrected_invoice_total,
        billing_adjustment_steps=billing_fix.billing_adjustment_steps,
        escalation_email_draft=email_response.content
    )