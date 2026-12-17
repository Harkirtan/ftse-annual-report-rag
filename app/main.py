import time
from collections import defaultdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.answer import answer

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="ftse-annual-report-rag")

# Simple per-IP rate limit: 20 questions per hour.
# In-memory is fine for a single Render instance; resets on restart.
RATE_LIMIT = 20
RATE_WINDOW_SECONDS = 3600
request_log = defaultdict(list)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    company: Literal["HSBC", "Shell", "AstraZeneca"] = "HSBC"
    year: int = 2024


def check_rate_limit(request: Request):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    recent = [t for t in request_log[ip] if now - t < RATE_WINDOW_SECONDS]
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again later.",
        )
    recent.append(now)
    request_log[ip] = recent


@app.get("/health")
def health():
    """Health check endpoint to verify that the API is running."""
    return {"status": "ok"}


@app.post("/ask")
def ask(request_body: AskRequest, request: Request):
    """Ask a question about an annual report, passed as JSON in the request body."""
    check_rate_limit(request)

    question = request_body.question.strip()
    company = request_body.company
    year = request_body.year

    print(f"Received question: {question!r} (company={company}, year={year})")

    if not question:
        print("Empty question, returning prompt without calling answer")
        return {"answer": "Please ask a question.", "question": question}

    try:
        result = answer(question, company=company, year=year)
    except Exception as e:
        print(f"Answer failed for question {question!r}: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate answer")

    print(f"Generated answer: {result}")
    return {
        "answer": result,
        "question": question,
        "company": company,
        "year": year,
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")