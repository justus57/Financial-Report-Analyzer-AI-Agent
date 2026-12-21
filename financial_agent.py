"""Financial Report Analyzer AI Agent (LangChain + Groq).

Extracts text from a financial report PDF, then runs a conversational agent
that answers questions about revenue, trends, and key metrics while
remembering earlier turns.

Usage:
    set GROQ_API_KEY=...            (PowerShell: $env:GROQ_API_KEY="...")
    python financial_agent.py path/to/report.pdf
"""

import os
import re
import sys

import pymupdf as fitz  # PyMuPDF
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHUNK_CHARS = 1500
TOP_K = 6


# 1. Extract text from the PDF
def extract_text_from_pdf(pdf_path: str) -> str:
    with fitz.open(pdf_path) as doc:
        return "\n".join(f"[Page {i + 1}]\n{page.get_text()}" for i, page in enumerate(doc))


def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    paragraphs, chunks, current = text.split("\n\n"), [], ""
    for p in paragraphs:
        if len(current) + len(p) > size and current:
            chunks.append(current)
            current = ""
        current += p + "\n\n"
    if current.strip():
        chunks.append(current)
    return chunks


def build_agent(report_text: str):
    chunks = chunk_text(report_text)

    # 2. Financial analysis tool: retrieves the report sections most relevant
    #    to a query so the model reasons over real figures, not guesses.
    @tool
    def analyze_financial_report(query: str) -> str:
        """Search the loaded financial report and return the sections most
        relevant to the query (e.g. 'revenue', 'net income', 'operating
        margin', 'cash flow', 'guidance'). Use it before answering any
        question about the report's numbers or trends."""
        terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
        if not terms:
            return chunks[0][:CHUNK_CHARS]
        scored = sorted(
            ((sum(c.lower().count(t) for t in terms), i) for i, c in enumerate(chunks)),
            reverse=True,
        )
        hits = [chunks[i] for score, i in scored[:TOP_K] if score > 0]
        return "\n---\n".join(hits) if hits else "No matching sections found in the report."

    # 3. Model + memory
    llm = ChatGroq(model=MODEL, temperature=0)
    system_prompt = (
        "You are a meticulous financial analyst. Use the analyze_financial_report "
        "tool to look up figures before answering. Quote exact numbers with units "
        "and periods, compute year-over-year changes when both periods are given, "
        "and say plainly when the report does not contain something. Structure "
        "answers with short headings and bullet points."
    )
    return create_react_agent(
        llm, [analyze_financial_report], prompt=system_prompt, checkpointer=MemorySaver()
    )


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Usage: python financial_agent.py <report.pdf>")
    pdf_path = sys.argv[1]
    if not os.path.isfile(pdf_path):
        sys.exit(f"File not found: {pdf_path}")
    if not os.getenv("GROQ_API_KEY"):
        sys.exit("Set the GROQ_API_KEY environment variable first.")

    print(f"Extracting text from {pdf_path} ...")
    agent = build_agent(extract_text_from_pdf(pdf_path))
    config = {"configurable": {"thread_id": "session-1"}}  # memory across turns

    print("Ask about the report (e.g. 'Summarize revenue trends'). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = agent.invoke({"messages": [("user", question)]}, config)
        print(f"\nAnalyst: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
