import os
from typing import List
from langchain_core.documents import Document


def load_policy_documents(policy_dir: str = "./policies") -> List[Document]:
    """Reads all .txt policy files from the policies/ folder into LangChain Documents."""
    docs = []
    for filename in sorted(os.listdir(policy_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(policy_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            docs.append(Document(page_content=content, metadata={"source": filename}))
    return docs


# ==============================================================================
# 5 REVENUE LEAKAGE TEST SCENARIOS (INV001 - INV005)
# ==============================================================================
TEST_SCENARIOS = {
    # Scenario 1: Cancelled job gets invoiced (Section 5.1)
    "INV001": {
        "scenario_name": "Cancelled Work Order Invoiced",
        "invoice": {
            "invoice_id": "INV001",
            "customer_id": "CUST-101",
            "customer_name": "Apex Heavy Industries Ltd.",
            "site_id": "SITE-PUNE-01",
            "work_order_id": "WO-5001",
            "total_amount": 960.00,
            "line_items": [
                {"description": "Compressor Breakdown Repair Labor", "hours": 8, "rate": 120.00, "amount": 960.00}
            ]
        },
        "work_order": {
            "work_order_id": "WO-5001",
            "customer_id": "CUST-101",
            "site_id": "SITE-PUNE-01",
            "status": "CANCELLED",
            "cancellation_notice_hours": 36,
            "notes": "Client cancelled 36 hours before dispatch due to plant shutdown."
        },
        "contract_summary": {
            "contract_id": "MSA-2026-IND",
            "preventive_maintenance_included": True,
            "standard_labor_rate": 120.00
        }
    },

    # Scenario 2: Service already covered by AMC gets billed separately (Section 1.1 & 1.2)
    "INV002": {
        "scenario_name": "AMC Covered Service Billed Separately",
        "invoice": {
            "invoice_id": "INV002",
            "customer_id": "CUST-101",
            "customer_name": "Apex Heavy Industries Ltd.",
            "site_id": "SITE-PUNE-01",
            "work_order_id": "WO-5002",
            "total_amount": 720.00,
            "line_items": [
                {"description": "Quarterly Turbine Diagnostics & Routine Filter Replacement", "hours": 6, "rate": 120.00, "amount": 720.00}
            ]
        },
        "work_order": {
            "work_order_id": "WO-5002",
            "customer_id": "CUST-101",
            "site_id": "SITE-PUNE-01",
            "status": "COMPLETED",
            "job_category": "SCHEDULED_PREVENTIVE_MAINTENANCE",
            "notes": "Routine Q3 preventive maintenance completed as per AMC schedule. No Change Request."
        },
        "contract_summary": {
            "contract_id": "MSA-2026-IND",
            "preventive_maintenance_included": True,
            "standard_labor_rate": 120.00
        }
    },

    # Scenario 3: Incorrect site mapped on invoice (Section 6.1 & 6.2)
    "INV003": {
        "scenario_name": "Incorrect Customer Site Mapped",
        "invoice": {
            "invoice_id": "INV003",
            "customer_id": "CUST-101",
            "customer_name": "Apex Heavy Industries Ltd.",
            "site_id": "SITE-MUM-02",
            "work_order_id": "WO-5003",
            "total_amount": 600.00,
            "line_items": [
                {"description": "Hydraulic Press Valve Replacement", "hours": 5, "rate": 120.00, "amount": 600.00}
            ]
        },
        "work_order": {
            "work_order_id": "WO-5003",
            "customer_id": "CUST-101",
            "site_id": "SITE-PUNE-01",
            "status": "COMPLETED",
            "job_category": "OUT_OF_SCOPE_REPAIR",
            "notes": "Work executed at Pune Plant (SITE-PUNE-01)."
        },
        "contract_summary": {
            "contract_id": "MSA-2026-IND",
            "preventive_maintenance_included": True,
            "standard_labor_rate": 120.00
        }
    },

    # Scenario 4: Incorrect pricing / unauthorized overtime rate applied (Section 3.1 & 3.2)
    "INV004": {
        "scenario_name": "Unauthorized Overtime Rate Applied",
        "invoice": {
            "invoice_id": "INV004",
            "customer_id": "CUST-101",
            "customer_name": "Apex Heavy Industries Ltd.",
            "site_id": "SITE-PUNE-01",
            "work_order_id": "WO-5004",
            "total_amount": 1500.00,
            "line_items": [
                {"description": "Conveyor Motor Alignment (Billed at Overtime Rate)", "hours": 10, "rate": 150.00, "amount": 1500.00}
            ]
        },
        "work_order": {
            "work_order_id": "WO-5004",
            "customer_id": "CUST-101",
            "site_id": "SITE-PUNE-01",
            "status": "COMPLETED",
            "job_category": "OUT_OF_SCOPE_REPAIR",
            "dispatch_type": "STANDARD_DAYTIME",
            "overtime_approved": False,
            "notes": "Completed during regular weekday hours (10:00 - 15:00, 2 technicians)."
        },
        "contract_summary": {
            "contract_id": "MSA-2026-IND",
            "preventive_maintenance_included": True,
            "standard_labor_rate": 120.00
        }
    },

    # Scenario 5: Milestone-based billing is incomplete (Section 2.1 & 2.2)
    "INV005": {
        "scenario_name": "Premature Milestone Billing",
        "invoice": {
            "invoice_id": "INV005",
            "customer_id": "CUST-101",
            "customer_name": "Apex Heavy Industries Ltd.",
            "site_id": "SITE-CHN-03",
            "work_order_id": "WO-5005",
            "total_amount": 40000.00,
            "line_items": [
                {"description": "Boiler Retrofit Project - Milestone 2 (40% Installation Gate)", "hours": 0, "rate": 40000.00, "amount": 40000.00}
            ]
        },
        "work_order": {
            "work_order_id": "WO-5005",
            "customer_id": "CUST-101",
            "site_id": "SITE-CHN-03",
            "status": "IN_PROGRESS",
            "job_category": "CAPITAL_PROJECT",
            "physical_completion_percentage": 45,
            "notes": "Piping installation at 45% completion; 75% threshold not yet met."
        },
        "contract_summary": {
            "contract_id": "MSA-2026-IND",
            "milestone_2_required_completion_pct": 75
        }
    }
}