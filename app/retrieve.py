import os
import re

import psycopg
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# Words to ignore when building the keyword query. These are common words that don't add much meaning to the search.
STOPWORDS = {
    "what", "was", "were", "the", "did", "does", "how", "much",
    "many", "per", "for", "and", "with", "from", "that", "this",
}

# Convert User wording -> report terminology
EXPANSIONS = {
    "revenue": "net operating income before change in expected credit losses total",
    "sales": "net operating income total revenue",
    "earnings per share": "EPS earnings per share",
    "capital ratio": "CET1 common equity tier 1 ratio",
}

# Expand what we are searching for. For example, "What was HSBC's revenue in 2024?" becomes "What was HSBC's revenue in 2024? net operating income before change in expected credit losses total"
def expand_question(question):
    expanded = question
    lower = question.lower()
    for term, expansion in EXPANSIONS.items():
        if term in lower:
            expanded = f"{expanded} {expansion}"
    return expanded

# Normalise the question into a keyword query for Postgres full-text search. This removes common words and short words, and deduplicates the remaining words.
def keyword_query(question):
    words = re.findall(r"[a-z0-9]+", question.lower())
    terms = [w for w in words if len(w) > 2 and w not in STOPWORDS]
    # Deduplicate, keep order
    terms = list(dict.fromkeys(terms))
    return " | ".join(terms)

# Use the OpenAI embeddings model to embed the question, then use that embedding to find the most similar chunks in the database. Also use a keyword search to find chunks that contain the keywords from the question. Combine the results using Reciprocal Rank Fusion (RRF) to get a final ranking of chunks.
# Reasoning for hybrid search is that it improves recall because semantic and lexical retrieval have complementary failure modes
def retrieve(question, company="HSBC", year=2024, top_k=10, pool=30):
    expanded = expand_question(question)

    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    question_vector = embeddings_model.embed_query(expanded)
    tsquery = keyword_query(expanded)

    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql://rag:rag@localhost:5432/rag",
    )

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, company, year, page, content, 1 - (embedding <=> %s::vector) AS similarity
                FROM documents
                WHERE company = %s AND year = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (str(question_vector), company, year, str(question_vector), pool),
            )
            vector_rows = cur.fetchall()

            cur.execute(
                """
                SELECT id, company, year, page, content,
                       ts_rank(to_tsvector('english', content), %s::tsquery) AS rank
                FROM documents
                WHERE company = %s AND year = %s
                  AND to_tsvector('english', content) @@ %s::tsquery
                ORDER BY rank DESC
                LIMIT %s
                """,
                (tsquery, company, year, tsquery, pool),
            )
            keyword_rows = cur.fetchall()

    scores = {}
    chunks = {}

    # Use Reciprocal Rank Fusion (RRF) to combine the results from the vector search and the keyword search. RRF gives higher scores to chunks that appear higher in the ranking, and combines the scores from both searches.
    # Formula: score = 1 / (k + rank), where k is a constant (60) and rank is the position in the ranking (1-based). This means that the top-ranked chunk gets a score of 1/61, the second-ranked chunk gets a score of 1/62, etc. The scores from both searches are added together for each chunk.
    for rank, row in enumerate(vector_rows, start=1):
        chunk_id = row[0]
        chunks[chunk_id] = row
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

    for rank, row in enumerate(keyword_rows, start=1):
        chunk_id = row[0]
        chunks.setdefault(chunk_id, row)
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [(chunks[i], scores[i]) for i in ranked_ids]

# Main execution block for testing
if __name__ == "__main__":
    tests = [
        ("What was HSBC's profit before tax in 2024?", ["32.3"]),
        ("What was HSBC's revenue in 2024?", ["65.9", "65,854"]),
        ("What was HSBC's CET1 ratio in 2024?", ["14.9"]),
        ("What dividend per share did HSBC pay in 2024?", ["0.87"]),
    ]

    for question, expected_forms in tests:
        # Print current test case
        print(f"\n{'=' * 80}")
        print(f"Question: {question}")
        print(f"Expanded: {expand_question(question)}")
        print(f"Looking for: {expected_forms}")

        results = retrieve(question, top_k=10)
        found_at = None

        for rank, (row, score) in enumerate(results, start=1):
            chunk_id, company, year, page, content, similarity = row
            hits = [form for form in expected_forms if form in content]
            if hits and found_at is None:
                found_at = rank
            marker = f"  <-- contains {hits}" if hits else ""
            print(f"Rank {rank}: page {page}, rrf score {score:.4f}{marker}")

        if found_at:
            print(f"RESULT: expected figure found at rank {found_at}")
        else:
            print("RESULT: expected figure NOT in top 10")