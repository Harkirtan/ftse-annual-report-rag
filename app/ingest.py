# Ingest a PDF annual report into Postgres/pgvector.
# Usage:
#   python -m app.ingest --company HSBC --year 2024 --path data/hsbc-2024.pdf
#   python -m app.ingest --company Shell --year 2024 --path data/shell-2024.pdf
#   python -m app.ingest --company AstraZeneca --year 2024 --path data/astrazeneca-2024.pdf

import argparse
import os

import psycopg
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    length_function=len,
)


def extract_chunks(path):
    reader = PdfReader(path)
    arr = []
    page_count = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            for chunk in text_splitter.split_text(text):
                arr.append((page_num, chunk))
            page_count += 1

    print(f"Pages with text: {page_count}")
    print(f"Total chunks: {len(arr)}")
    return arr


def embed_chunks(arr, batch_size=100):
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    texts = [chunk for page_num, chunk in arr]

    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vectors.extend(embeddings_model.embed_documents(batch))
        print(f"Embedded {len(vectors)}/{len(texts)}")

    print(f"Total vectors: {len(vectors)}")
    print(f"First vector length: {len(vectors[0])}")
    assert len(vectors) == len(arr), "Vector count does not match chunk count"
    return vectors


def store_chunks(company, year, arr, vectors):
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql://rag:rag@localhost:5432/rag",
    )

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    company TEXT NOT NULL,
                    year INT NOT NULL,
                    page INT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1536) NOT NULL
                )
            """)

            # re-runs: replace this company/year only
            cur.execute(
                "DELETE FROM documents WHERE company = %s AND year = %s",
                (company, year),
            )
            print(f"Deleted existing rows for {company} {year}: {cur.rowcount}")

            for (page_num, chunk), vector in zip(arr, vectors):
                cur.execute(
                    """
                    INSERT INTO documents (company, year, page, content, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (company, year, page_num, chunk, str(vector)),
                )

        conn.commit()

    print(f"Stored {len(arr)} chunks for {company} {year}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--company", required=True, help="e.g. HSBC, Shell, AstraZeneca")
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--path", required=True, help="Path to the PDF")
    args = parser.parse_args()

    print(f"Ingesting {args.company} {args.year} from {args.path}")
    chunks = extract_chunks(args.path)
    vectors = embed_chunks(chunks)
    store_chunks(args.company, args.year, chunks, vectors)