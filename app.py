import os
import json
import tempfile
import streamlit as st

from dummy_data import load_policy_documents, TEST_SCENARIOS
from layer1_detection import detect_invoice_risk
from layer2_rag import build_policy_vectorstore, get_vectorstore, explain_invoice_risk
from layer3_actions import generate_corrective_actions

st.set_page_config(
    page_title="AI Revenue Assurance Control Tower",
    page_icon="🛡️",
    layout="wide"
)

# Cache ChromaDB initialization so policies aren't re-embedded on every UI click
@st.cache_resource
def init_vectorstore():
    if os.path.exists("./chroma_revenue_db") and os.listdir("./chroma_revenue_db"):
        return get_vectorstore()
    docs = load_policy_documents("./policies")
    return build_policy_vectorstore(docs)

vectorstore = init_vectorstore()

# ==============================================================================
# HEADER & SIDEBAR CONTROLS
# ==============================================================================
st.title("🛡️ AI Revenue Assurance Control Tower")
st.caption("Order-to-Cash Leakage Detection • Policy RAG Audit • Agentic Resolution (Local Ollama)")

with st.sidebar:
    st.header("1. Invoice Input")
    input_mode = st.radio(
        "Choose Invoice Source:",
        ["Upload Invoice File", "Use Dummy Scenario (INV001–INV005)"]
    )

    uploaded_file = None
    selected_scenario_key = "INV004"

    if input_mode == "Upload Invoice File":
        uploaded_file = st.file_uploader(
            "Upload Invoice (.pdf, .txt, .json, .png, .jpg)",
            type=["pdf", "txt", "json", "png", "jpg", "jpeg"]
        )
    else:
        selected_scenario_key = st.selectbox(
            "Select Test Scenario:",
            options=list(TEST_SCENARIOS.keys()),
            format_func=lambda k: f"{k} — {TEST_SCENARIOS[k]['scenario_name']}"
        )

    st.divider()
    st.header("2. Work Order & Contract Context")
    st.caption("Edit the matching ERP Work Order & Contract record to test against the invoice:")

    default_scenario = TEST_SCENARIOS[selected_scenario_key]
    wo_text = st.text_area(
        "Work Order JSON",
        value=json.dumps(default_scenario["work_order"], indent=2),
        height=200
    )
    contract_text = st.text_area(
        "Contract Summary JSON",
        value=json.dumps(default_scenario["contract_summary"], indent=2),
        height=130
    )

    run_btn = st.button("🚀 Run 3-Layer Audit", type="primary", use_container_width=True)

# ==============================================================================
# MAIN WORKSPACE: PREVIEW + 3-LAYER PIPELINE EXECUTION
# ==============================================================================
if not run_btn:
    st.info("👈 Upload an invoice file (or select a dummy scenario) in the sidebar and click **Run 3-Layer Audit**.")
    if uploaded_file is not None:
        st.subheader(f"Preview: {uploaded_file.name}")
        if uploaded_file.type.startswith("image/"):
            st.image(uploaded_file, width=450)
        elif uploaded_file.type in ["application/json", "text/plain"]:
            st.code(uploaded_file.getvalue().decode("utf-8"), language="json" if uploaded_file.name.endswith(".json") else "text")
        else:
            st.write(f"PDF ready for ingestion ({uploaded_file.size / 1024:.1f} KB)")

else:
    # Validate JSON context inputs from sidebar
    try:
        work_order_data = json.loads(wo_text)
        contract_summary = json.loads(contract_text)
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON in Work Order or Contract Context: {e}")
        st.stop()

    temp_path = None
    try:
        # Prepare invoice input (temp file for uploads, dict for dummy scenarios)
        if input_mode == "Upload Invoice File":
            if uploaded_file is None:
                st.warning("Please upload an invoice file first.")
                st.stop()
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name
            invoice_source = temp_path
        else:
            invoice_source = default_scenario["invoice"]

        # ----------------------------------------------------------------------
        # EXECUTE LAYER 1, LAYER 2, AND LAYER 3
        # ----------------------------------------------------------------------
        with st.status("Running Multi-Agent Control Tower Pipeline...", expanded=True) as status:
            st.write("🔍 **Layer 1:** Ingesting invoice & running hybrid risk detection...")
            risk, normalized_invoice = detect_invoice_risk(
                invoice_source, work_order_data, contract_summary
            )

            st.write("📚 **Layer 2:** Retrieving contract & policy clauses from ChromaDB...")
            explanation = explain_invoice_risk(risk, normalized_invoice, vectorstore)

            st.write("⚡ **Layer 3:** Coordinating Billing & Escalation agents...")
            actions = generate_corrective_actions(risk, explanation, normalized_invoice)

            status.update(label="Audit Complete!", state="complete", expanded=False)

        # ----------------------------------------------------------------------
        # EXECUTIVE KPI SUMMARY BAR
        # ----------------------------------------------------------------------
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Invoice ID", risk.invoice_id)
        col2.metric("Risk Score", f"{risk.risk_score} / 100", delta=risk.risk_level, delta_color="inverse")
        col3.metric("Revenue at Risk", f"${explanation.estimated_leakage_amount:,.2f}")
        col4.metric("Recommended Action", actions.recommended_action)

        st.divider()

        # ----------------------------------------------------------------------
        # LAYER-BY-LAYER OUTPUT TABS
        # ----------------------------------------------------------------------
        tab1, tab2, tab3, tab4 = st.tabs([
            "🔍 Layer 1: Risk Detection",
            "📚 Layer 2: RAG Policy Audit",
            "⚡ Layer 3: Corrective Actions",
            "📄 Extracted Invoice JSON"
        ])

        with tab1:
            st.subheader("Detected Reason Codes & Flagged Items")
            if risk.reason_codes:
                for code in risk.reason_codes:
                    st.error(f"**{code}**")
            else:
                st.success("No revenue leakage flags detected.")

            st.markdown("**Flagged Line Items / Discrepancies:**")
            for item in risk.flagged_items:
                st.write(f"- {item}")

        with tab2:
            st.subheader("Contract & Policy Audit Explanation")
            st.write(explanation.summary)

            st.markdown("**Cited Contract & Policy Clauses:**")
            for clause in explanation.violated_clauses:
                st.info(f"📜 {clause}")

        with tab3:
            st.subheader("Multi-Agent Resolution Plan")
            c1, c2 = st.columns(2)
            c1.metric("Original Billed Total", f"${normalized_invoice.get('total_amount', 0):,.2f}")
            c2.metric("Corrected Invoice Total", f"${actions.corrected_invoice_total:,.2f}")

            st.markdown("**ERP / Billing Adjustment Steps:**")
            for idx, step in enumerate(actions.billing_adjustment_steps, 1):
                st.write(f"{idx}. {step}")

            st.markdown("**Draft Escalation Email (Ready to Send):**")
            st.text_area("Email Body", value=actions.escalation_email_draft, height=220)

        with tab4:
            st.subheader("Normalized Invoice Schema (Extracted by Layer 1)")
            st.json(normalized_invoice)

    finally:
        # Clean up temporary uploaded file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)