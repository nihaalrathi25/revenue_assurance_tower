import os
import json
import base64
from typing import Union, Tuple
import fitz  # PyMuPDF
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from schemas import NormalizedInvoice, Layer1RiskOutput

TEXT_MODEL = "llama3.2"
VISION_MODEL = "qwen2.5vl:3b"  # Changed from "llama3.2-vision"

def _encode_image_base64(image_path: str) -> str:
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def _extract_from_text(raw_text: str) -> dict:
    """Uses local Ollama (llama3.2) to parse unstructured text/PDF content into NormalizedInvoice."""
    llm = ChatOllama(model=TEXT_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(NormalizedInvoice)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract structured invoice fields from the raw invoice text below. "
            "If a field like customer_id, site_id, or work_order_id is missing, set it to 'UNKNOWN'."
        ),
        ("human", "Raw Invoice Text:\n{raw_text}")
    ])
    parsed: NormalizedInvoice = (prompt | structured_llm).invoke({"raw_text": raw_text})
    return parsed.model_dump()


def _extract_from_image_base64(b64_data: str, mime_type: str = "image/jpeg") -> dict:
    """Uses local Ollama Vision (llama3.2-vision) to extract structured invoice fields from an image."""
    vision_llm = ChatOllama(model=VISION_MODEL, temperature=0)
    structured_vision = vision_llm.with_structured_output(NormalizedInvoice)

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "Extract all structured invoice details from this invoice image. "
                    "Ensure invoice_id, customer_id, customer_name, site_id, work_order_id, "
                    "total_amount, and all line_items are accurately captured."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
            },
        ]
    )
    parsed: NormalizedInvoice = structured_vision.invoke([message])
    return parsed.model_dump()


def ingest_invoice(invoice_input: Union[str, dict]) -> dict:
    """
    Accepts a Python dict OR a file path (.json, .txt, .pdf, .png, .jpg, .jpeg)
    and returns a standardized invoice dictionary.
    """
    if isinstance(invoice_input, dict):
        return NormalizedInvoice(**invoice_input).model_dump()

    if not os.path.exists(invoice_input):
        raise FileNotFoundError(f"Invoice file not found: {invoice_input}")

    ext = os.path.splitext(invoice_input)[1].lower()

    if ext == ".json":
        with open(invoice_input, "r", encoding="utf-8") as f:
            data = json.load(f)
        return NormalizedInvoice(**data).model_dump()

    elif ext == ".txt":
        with open(invoice_input, "r", encoding="utf-8") as f:
            raw_text = f.read()
        return _extract_from_text(raw_text)

    elif ext == ".pdf":
        doc = fitz.open(invoice_input)
        extracted_text = "\n".join([page.get_text("text") for page in doc]).strip()
        if len(extracted_text) > 30:
            return _extract_from_text(extracted_text)
        else:
            pix = doc[0].get_pixmap(dpi=200)
            b64_png = base64.b64encode(pix.tobytes("png")).decode("utf-8")
            return _extract_from_image_base64(b64_png, mime_type="image/png")

    elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
        mime = "image/png" if ext == ".png" else "image/jpeg"
        b64_img = _encode_image_base64(invoice_input)
        return _extract_from_image_base64(b64_img, mime_type=mime)

    else:
        raise ValueError(f"Unsupported invoice format '{ext}'. Use .json, .txt, .pdf, .png, or .jpg.")


def detect_invoice_risk(
    invoice_input: Union[str, dict],
    work_order_data: dict,
    contract_summary: dict
) -> Tuple[Layer1RiskOutput, dict]:
    """
    Layer 1 Entrypoint:
    1. Normalizes any supported invoice format (.json, .txt, .pdf, image) into a dict.
    2. Runs deterministic rules + local Llama 3.2 risk analysis.
    """
    invoice_data = ingest_invoice(invoice_input)

    # 1. Deterministic Python checks
    pre_detected_flags = []
    if work_order_data.get("status", "").upper() == "CANCELLED":
        pre_detected_flags.append("CANCELLED_JOB")
    if invoice_data.get("site_id") != work_order_data.get("site_id"):
        pre_detected_flags.append("SITE_MISMATCH")
    if invoice_data.get("customer_id") != work_order_data.get("customer_id"):
        pre_detected_flags.append("SITE_MISMATCH")

    # 2. Local LLM Auditor for rate mismatches, contract coverage, and milestones
    llm = ChatOllama(model=TEXT_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(Layer1RiskOutput)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Revenue Assurance Detection Agent for industrial service operations. "
            "Compare the Invoice against the Work Order and Contract Summary to detect revenue leakage.\n"
            "Check for:\n"
            "1. CANCELLED_JOB: Billing for a cancelled work order.\n"
            "2. CONTRACT_COVERAGE_MISMATCH: Billing separately for preventive/routine service already covered by AMC/SLA.\n"
            "3. SITE_MISMATCH: Wrong customer or site ID mapped.\n"
            "4. RATE_MISMATCH: Billed hourly rate or part price differs from agreed rate card.\n"
            "5. INCOMPLETE_MILESTONE: Milestone billed before completion percentage meets contract threshold.\n\n"
            "Mandatory pre-detected flags to include: {pre_detected_flags}\n"
            "Assign a risk_score (0-100) and risk_level (LOW: 0-30, MEDIUM: 31-70, HIGH: 71-100)."
        ),
        (
            "human",
            "Invoice JSON:\n{invoice}\n\nWork Order JSON:\n{work_order}\n\nContract Summary:\n{contract}"
        )
    ])

    risk_output = (prompt | structured_llm).invoke({
        "pre_detected_flags": pre_detected_flags,
        "invoice": json.dumps(invoice_data, indent=2),
        "work_order": json.dumps(work_order_data, indent=2),
        "contract": json.dumps(contract_summary, indent=2)
    })

    return risk_output, invoice_data