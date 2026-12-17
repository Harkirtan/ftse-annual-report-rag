from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from fastapi.responses import FileResponse
 
from app.answer import answer


STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="ftse-annual-report-rag")

class AskRequest(BaseModel):
    question: str
    company: str = "HSBC"
    year: int = 2024


@app.get("/health")
def health():
    """Health check endpoint to verify that the API is running."""
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    """Ask a question about an annual report, passed as JSON in the request body."""
    question = request.question.strip()
    company = request.company.strip()
    year = request.year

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
    return {"answer": result, "question": question}

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")