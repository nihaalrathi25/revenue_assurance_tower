import json
from typing import List
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from schemas import Layer1RiskOutput, Layer2ExplanationOutput

CHROMA_DIR = "./chroma_revenue_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_MODEL = "llama3.2"


def build_policy_vectorstore(documents: List[Document]) -> Chroma:
    """Chunks contracts/policies and persists embeddings in ChromaDB."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    return vectorstore


def get_vectorstore() -> Chroma:
    """Loads an existing ChromaDB instance."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def explain_invoice_risk(
    risk_output: Layer1RiskOutput,
    invoice_data: dict,
    vectorstore: Chroma
) -> Layer2ExplanationOutput:
    """
    Layer 2 Agent: Queries ChromaDB using Layer 1 reason codes and generates
    a grounded, clause-cited explanation via local Llama 3.2.
    """
    search_query = (
        f"Contract rules and billing policies for {', '.join(risk_output.reason_codes)}. "
        f"Service details: {json.dumps(invoice_data.get('line_items', []))}"
    )
    retrieved_docs = vectorstore.similarity_search(search_query, k=4)

    context_blocks = []
    for doc in retrieved_docs:
        source = doc.metadata.get("source", "Unknown Policy")
        context_blocks.append(f"[{source}]:\n{doc.page_content}")
    retrieved_context = "\n\n---\n\n".join(context_blocks)

    llm = ChatOllama(model=TEXT_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(Layer2ExplanationOutput)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the GenAI Revenue Assurance Copilot. Explain why the invoice was flagged "
            "using ONLY the retrieved contract and policy documents below. "
            "Cite exact section numbers or policy names, and calculate the exact financial discrepancy."
        ),
        (
            "human",
            "Layer 1 Risk Output:\n{risk_json}\n\n"
            "Invoice Data:\n{invoice_json}\n\n"
            "Retrieved Contract & Policy Clauses:\n{context}"
        )
    ])

    chain = prompt | structured_llm
    return chain.invoke({
        "risk_json": risk_output.model_dump_json(indent=2),
        "invoice_json": json.dumps(invoice_data, indent=2),
        "context": retrieved_context
    })