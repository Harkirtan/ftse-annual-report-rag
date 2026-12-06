from fastapi import FastAPI

app = FastAPI(title="ftse-annual-report-rag")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(payload: dict):
    question = (payload.get("question") or "").strip()
    if not question:
        return {"answer": "Please ask a question.", "sources": []}
    return {"answer": "Retrieval is not wired up yet.", "sources": [], "question": question}
