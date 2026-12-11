# This Python file will ingest the data from the PDF files into the Postgres database.

import os

import psycopg
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# Text splitter configuration
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    length_function=len
)

if __name__ == "__main__":
    arr = []
    # Start off with 1 PDF
    reader = PdfReader("../data/hsbc-2024.pdf")
    page_count = 0

    # For each page in the PDF, extract the text and split it into chunks
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            chunks = text_splitter.split_text(text)
            for chunk in chunks:
                arr.append((page_num, chunk))
            page_count += 1

    print(f"Pages with text: {page_count}")
    print(f"Total chunks: {len(arr)}")

    # embed the chunk texts, in batches of 100
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
    texts = [chunk for page_num, chunk in arr]

    vectors = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_vectors = embeddings_model.embed_documents(batch)
        vectors.extend(batch_vectors)
        print(f"Embedded {len(vectors)}/{len(texts)}")

    print(f"Total vectors: {len(vectors)}")
    print(f"First vector length: {len(vectors[0])}")

    # store in Postgres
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

            # Clear out any existing documents for HSBC 2024 before inserting new ones
            cur.execute(
                "DELETE FROM documents WHERE company = %s AND year = %s",
                ("HSBC", 2024),
            )

            for (page_num, chunk), vector in zip(arr, vectors):
                cur.execute(
                    """
                    INSERT INTO documents (company, year, page, content, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    ("HSBC", 2024, page_num, chunk, str(vector)),
                )

        conn.commit()

    print(f"Stored {len(arr)} chunks for HSBC 2024")