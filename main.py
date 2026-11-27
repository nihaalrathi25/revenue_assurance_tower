from dummy_data import load_policy_documents, TEST_SCENARIOS
from layer1_detection import detect_invoice_risk
from layer2_rag import build_policy_vectorstore, explain_invoice_risk
from layer3_actions import generate_corrective_actions

policy_docs = load_policy_documents("./policies")
vectorstore = build_policy_vectorstore(policy_docs)

scenario = TEST_SCENARIOS["INV004"]

# You can now pass a dict OR a file path like "sample_invoices/INV004.pdf" or "INV004.png"
risk, normalized_invoice = detect_invoice_risk(
    scenario["invoice"],  # or "./invoices/INV004.pdf"
    scenario["work_order"],
    scenario["contract_summary"]
)

explanation = explain_invoice_risk(risk, normalized_invoice, vectorstore)
actions = generate_corrective_actions(risk, explanation, normalized_invoice)

print(risk.model_dump_json(indent=2))
print(explanation.model_dump_json(indent=2))
print(actions.model_dump_json(indent=2))