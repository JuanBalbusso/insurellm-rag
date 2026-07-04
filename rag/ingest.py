"""
Ingestion Pipeline — InsureLLM RAG Knowledge Worker
=====================================================
Loads documents from the knowledge base, splits them into smart chunks
using an LLM, generates embeddings, and stores everything in ChromaDB.

Run once to build the vector database:
    uv run rag/ingest.py

Cost estimate: ~$0.10–0.20 in OpenAI API calls for the full knowledge base.
"""

from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from chromadb import PersistentClient
from tqdm import tqdm
from litellm import completion
from multiprocessing import Pool
from tenacity import retry, wait_exponential


load_dotenv(override=True)

# ── Configuration ──────────────────────────────────────────────────────────────

MODEL = "openai/gpt-4.1-nano"
EMBEDDING_MODEL = "text-embedding-3-large"

DB_NAME = str(Path(__file__).parent.parent / "vector_db")
COLLECTION_NAME = "insurellm_docs"
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge-base"

AVERAGE_CHUNK_SIZE = 100   # guides how many chunks per document
WORKERS = 3                # parallel processing (reduce to 1 if rate limited)

wait = wait_exponential(multiplier=1, min=10, max=240)
openai = OpenAI()


# ── Data models ────────────────────────────────────────────────────────────────

class Chunk(BaseModel):
    """A single chunk of a document, enriched by the LLM with a headline and summary."""
    headline: str = Field(
        description="A brief heading (a few words) most likely to surface in a query"
    )
    summary: str = Field(
        description="A few sentences summarizing the chunk's content"
    )
    original_text: str = Field(
        description="The exact original text of this chunk, unchanged"
    )

    def to_text(self, source: str, doc_type: str) -> dict:
        """Combines headline + summary + original text for maximum retrieval coverage."""
        return {
            "page_content": f"{self.headline}\n\n{self.summary}\n\n{self.original_text}",
            "metadata": {"source": source, "type": doc_type},
        }


class Chunks(BaseModel):
    chunks: list[Chunk]


# ── Step 1: Load documents ─────────────────────────────────────────────────────

def load_documents() -> list[dict]:
    """Reads all markdown files from the knowledge base."""
    documents = []
    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        if not folder.is_dir():
            continue
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({
                    "type": doc_type,
                    "source": file.as_posix(),
                    "text": f.read(),
                })
    print(f"Loaded {len(documents)} documents from {KNOWLEDGE_BASE_PATH}")
    return documents


# ── Step 2: Smart chunking with LLM ───────────────────────────────────────────

def build_prompt(document: dict) -> str:
    estimated_chunks = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    return f"""
You split documents into overlapping chunks for a RAG knowledge base.

The document is from the shared drive of a company called InsureLLM.
Document type: {document["type"]}
Document source: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
Split the document into approximately {estimated_chunks} chunks (more or less as needed).
Include ~25% overlap between consecutive chunks (~50 words) for better retrieval.
Cover the entire document — do not omit any content.

For each chunk provide:
- headline: a short, specific heading (most likely to match a search query)
- summary: 2–3 sentences summarizing the chunk
- original_text: the exact text from the document, unchanged

Document content:
{document["text"]}
"""


@retry(wait=wait)
def process_document(document: dict) -> list[dict]:
    """Sends a document to the LLM for smart chunking. Returns a list of enriched chunks."""
    response = completion(
        model=MODEL,
        messages=[{"role": "user", "content": build_prompt(document)}],
        response_format=Chunks,
    )
    raw_chunks = Chunks.model_validate_json(response.choices[0].message.content).chunks
    return [chunk.to_text(document["source"], document["type"]) for chunk in raw_chunks]


def create_chunks(documents: list[dict]) -> list[dict]:
    """Processes all documents in parallel (or sequentially if WORKERS=1)."""
    chunks = []
    with Pool(processes=WORKERS) as pool:
        for result in tqdm(
            pool.imap_unordered(process_document, documents),
            total=len(documents),
            desc="Chunking documents",
        ):
            chunks.extend(result)
    print(f"Created {len(chunks)} chunks total")
    return chunks


# ── Step 3: Embed and store in ChromaDB ───────────────────────────────────────

def build_vector_store(chunks: list[dict]) -> None:
    """Embeds all chunks and stores them in ChromaDB."""
    chroma = PersistentClient(path=DB_NAME)

    # Clear existing collection if it exists
    if COLLECTION_NAME in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(COLLECTION_NAME)

    texts = [c["page_content"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings_response = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [e.embedding for e in embeddings_response.data]

    collection = chroma.get_or_create_collection(COLLECTION_NAME)
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=vectors,
        documents=texts,
        metadatas=metadatas,
    )
    print(f"Vector store ready — {collection.count()} documents in '{COLLECTION_NAME}'")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    documents = load_documents()
    chunks = create_chunks(documents)
    build_vector_store(chunks)
    print("\nIngestion complete. Run `uv run app.py` to start the chatbot.")
