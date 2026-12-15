from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

try:
    from app.retrieve import retrieve
except ImportError:
    from retrieve import retrieve

load_dotenv()

# List of terms that indicate the user is asking for buy/sell advice or price predictions. If any of these terms are in the question, we refuse to answer.
REFUSAL_TERMS = [
    "should i buy", "should i sell", "should i invest",
    "buy or sell", "price prediction", "will the share price",
    "will shares go up", "will shares go down",
]

# System prompt for the LLM. 
SYSTEM_PROMPT = """You are a financial annual report assistant.

Answer ONLY using the source chunks provided. Do not use outside knowledge.

Rules:
- Cite every figure with company, year and page, like (HSBC, 2024, p.13).
- Keep currency and qualifiers exactly as in the source. Do not convert USD to GBP.
  Keep words like reported, constant currency, excluding notable items, special dividend.
- If the chunks do not contain the answer, say exactly:
  "I can't answer that from the ingested reports."
  Do not guess or fill gaps.
- Never give buy/sell advice, personalised financial advice, or price predictions.
- End every answer with: Educational only, not financial advice.
"""


def answer(question, company="HSBC", year=2024):
    lower = question.lower()
    # If the question contains any of the refusal terms, return a refusal message.
    if any(term in lower for term in REFUSAL_TERMS):
        return (
            "I can't give buy/sell advice or price predictions. "
            "I can only summarise what the ingested reports say.\n"
            "Educational only, not financial advice."
        )

 
    results = retrieve(question, company=company, year=year, top_k=10)

    sources = []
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
        ("Should I buy HSBC shares?", "HSBC"),
        ("What was BP's revenue in 2024?", "HSBC"),
    ]

    for question, company in tests:
        print(f"\n{'=' * 80}")
        print(f"Q ({company}): {question}\n")
        print(answer(question, company=company, year=2024))