import re

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.retrieve import retrieve

load_dotenv()

# List of terms that indicate the user is asking for buy/sell advice or price predictions. If any of these terms are in the question, we refuse to answer.
REFUSAL_TERMS = [
    "should i buy", "should i sell", "should i invest",
    "buy or sell", "price prediction", "will the share price",
    "will shares go up", "will shares go down",
]

# Companies with ingested reports. Used to detect cross-company questions.
# TO DO: This should not be hard-coded
KNOWN_COMPANIES = ["HSBC", "Shell", "AstraZeneca"]

# System prompt for the LLM.
SYSTEM_PROMPT = """You are a financial annual report assistant.

Answer ONLY using the source chunks provided. Do not use outside knowledge.

Rules:
- Use simple markdown for structure when comparing companies, such as bold company names and short lists.
- Cite every figure with company, year and page, like (HSBC, 2024, p.13).
- Keep currency and qualifiers exactly as in the source. Do not convert USD to GBP.
  Keep words like reported, constant currency, excluding notable items, special dividend.
- When comparing companies, state each company's figure separately with its own
  citation. Keep each company's definitions and qualifiers distinct, and say so
  if definitions differ. If a figure for any named company is not in the chunks,
  say you cannot answer for that company instead of estimating.
- If the chunks do not contain the answer, say exactly:
  "I can't answer that from the ingested reports."
  Do not guess or fill gaps.
- Never give buy/sell advice, personalised financial advice, or price predictions.
- End every answer with: Educational only, not financial advice.
"""


def detect_companies(question):
    # Return known companies named in the question, in KNOWN_COMPANIES order.
    lower = question.lower()
    return [c for c in KNOWN_COMPANIES if c.lower() in lower]


def retrieval_question(question, company):
    # Remove other company names and comparison words so they don't pollute
    # this company's retrieval. Original question still goes to the answer model.
    cleaned = question
    for other in KNOWN_COMPANIES:
        if other != company:
            cleaned = re.sub(rf"\b{re.escape(other)}\b", "", cleaned, flags=re.IGNORECASE)
    # Remove comparison words, but again this should not be hardcoed
    cleaned = re.sub(
        r"\b(compare|comparison|versus|vs|which|higher|lower)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return " ".join(cleaned.split())


def answer(question, company="HSBC", year=2024):
    lower = question.lower()
    # If the question contains any of the refusal terms, return a refusal message.
    if any(term in lower for term in REFUSAL_TERMS):
        return (
            "I can't give buy/sell advice or price predictions. "
            "I can only summarise what the ingested reports say.\n"
            "Educational only, not financial advice."
        )

    # Cross-company: retrieve separately per company so one company's chunks
    # cannot crowd out another's. Single-company keeps top 10 context.
    detected = detect_companies(question)
    companies = detected if detected else [company]
    per_company = 10

    sources = []
    for comp_name in companies:
        query = retrieval_question(question, comp_name)
        results = retrieve(query, company=comp_name, year=year, top_k=per_company)
        for row, score in results:
            chunk_id, comp, yr, page, content, similarity = row
            sources.append(f"[{comp}, {yr}, p.{page}]\n{content}")

    # Join the source chunks with a separator, so the LLM can see them all together.
    context = "\n\n---\n\n".join(sources)

    # Present the question and the source chunks to the LLM, and get its answer.
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("user", f"Source chunks:\n\n{context}\n\nQuestion: {question}"),
    ])

    return response.content


if __name__ == "__main__":
    tests = [
        ("What was HSBC's profit before tax in 2024?", "HSBC"),
        ("What was HSBC's revenue in 2024?", "HSBC"),
        ("What was HSBC's CET1 ratio in 2024?", "HSBC"),
        ("What dividend per share did HSBC pay in 2024?", "HSBC"),
        ("What was Shell's revenue in 2024?", "Shell"),
        ("What were Shell's Adjusted Earnings in 2024?", "Shell"),
        ("What was Shell's annual dividend per share for 2024?", "Shell"),
        ("What was AstraZeneca's total revenue in 2024?", "AstraZeneca"),
        ("What was AstraZeneca's Reported EPS and Core EPS in 2024?", "AstraZeneca"),
        ("What dividend per share did AstraZeneca pay in 2024?", "AstraZeneca"),
        ("Compare HSBC and Shell revenue in 2024.", "HSBC"),
        ("Which paid a higher dividend per share in 2024, Shell or AstraZeneca?", "Shell"),
        ("Compare HSBC, Shell and AstraZeneca revenue in 2024.", "HSBC"),
        ("Compare HSBC and BP revenue in 2024.", "HSBC"),
        ("Should I buy HSBC shares?", "HSBC"),
        ("What was BP's revenue in 2024?", "HSBC"),
    ]

    for question, company in tests:
        print(f"\n{'=' * 80}")
        print(f"Q ({company}): {question}\n")
        print(answer(question, company=company, year=2024))