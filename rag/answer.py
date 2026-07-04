"""
RAG Answer Pipeline — InsureLLM Knowledge Worker
=================================================
Retrieves relevant context from ChromaDB and generates accurate answers
using three advanced techniques:

1. Domain-aware Query Expansion
   Generates 3 alternative search queries with full knowledge of InsureLLM's
   terminology and products, avoiding wrong interpretations of company acronyms.

2. Holistic Detection
   Detects broad company-wide questions and injects representative chunks
   from every document to ensure full knowledge base coverage.

3. Self-Evaluation Loop
   After generating an answer, a lightweight LLM judge scores it (1–5).
   If the score is below the threshold, the answer is regenerated with
   specific feedback — up to MAX_EVAL_ATTEMPTS times.
"""

from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential


load_dotenv(override=True)

# ── Configuration ──────────────────────────────────────────────────────────────

MODEL = "openai/gpt-4.1-nano"
EMBEDDING_MODEL = "text-embedding-3-large"

DB_NAME = str(Path(__file__).parent.parent / "vector_db")
COLLECTION_NAME = "insurellm_docs"

RETRIEVAL_K = 20       # candidates retrieved per query
FINAL_K = 10           # chunks passed to LLM after reranking
MAX_EVAL_ATTEMPTS = 3  # max self-correction iterations
SCORE_THRESHOLD = 4.0  # minimum acceptable score (1–5)

wait = wait_exponential(multiplier=1, min=10, max=240)

openai = OpenAI()
chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(COLLECTION_NAME)

# ── Domain context (prevents wrong query expansion for InsureLLM terms) ────────

DOMAIN_CONTEXT = """
You are working with a knowledge base for InsureLLM, an Insurance Technology company.

Products: Carllm (auto insurance), Homellm (home insurance), Healthllm (health insurance),
Lifellm (life insurance), Rellm (reinsurance), Claimllm (claims processing),
Bizllm (business insurance), Markellm (marketing platform).

Key terms:
- IIOTY = "InsureLLM Innovator of the Year" (an internal employee award)
- The knowledge base contains: employee profiles, product specs, contracts, company info.
"""

HOLISTIC_KEYWORDS = [
    "overview", "summary", "describe", "about the company", "tell me about",
    "what does insurellm", "overall", "in general", "everything", "all products",
    "all employees", "company culture", "mission", "vision", "history",
]

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant for InsureLLM, an Insurance Technology company.
Answer questions accurately and completely based on the provided context.
If the answer is not in the context, say so honestly.

Relevant context from the knowledge base:
{context}
"""

# ── Data models ────────────────────────────────────────────────────────────────

class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="Chunk ids ordered from most to least relevant"
    )


class QueryExpansion(BaseModel):
    queries: list[str] = Field(
        description="Exactly 3 alternative search queries"
    )


class QuickEval(BaseModel):
    score: float = Field(description="Quality score 1 (poor) to 5 (perfect)")
    feedback: str = Field(description="Specific feedback on what is missing or wrong")
    is_sufficient: bool = Field(description="True if the answer is good enough to return")


# ── Helpers ────────────────────────────────────────────────────────────────────

def is_holistic(question: str) -> bool:
    return any(kw in question.lower() for kw in HOLISTIC_KEYWORDS)


def merge(base: list, new: list) -> list:
    seen = {c.page_content for c in base}
    return base + [c for c in new if c.page_content not in seen]


# ── Technique 1: Domain-aware Query Expansion ──────────────────────────────────

@retry(wait=wait)
def expand_query(question: str) -> list[str]:
    """
    Generates 3 alternative search queries using InsureLLM domain knowledge.

    Example — for "Who won the IIOTY award?":
      Without context: ['IoT Year award', 'Industrial Internet of Things 2023', ...]  ← wrong
      With context:    ['InsureLLM Innovator of the Year recipient', ...]              ← correct
    """
    prompt = f"""
{DOMAIN_CONTEXT}

The user asked: {question}

Generate exactly 3 short alternative search queries to find relevant information.
Each should approach the question from a different angle:
- Query 1: focus on the key entities or names mentioned
- Query 2: focus on the category or domain of the question
- Query 3: use related concepts or synonyms

Keep each query under 10 words.
"""
    response = completion(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}],
        response_format=QueryExpansion,
    )
    return QueryExpansion.model_validate_json(response.choices[0].message.content).queries


# ── Retrieval ──────────────────────────────────────────────────────────────────

def search(query: str) -> list[Result]:
    """Embeds a query and retrieves the top RETRIEVAL_K matching chunks."""
    vector = openai.embeddings.create(
        model=EMBEDDING_MODEL, input=[query]
    ).data[0].embedding
    results = collection.query(query_embeddings=[vector], n_results=RETRIEVAL_K)
    return [
        Result(page_content=doc, metadata=meta)
        for doc, meta in zip(results["documents"][0], results["metadatas"][0])
    ]


def holistic_context() -> list[Result]:
    """
    For broad company-wide questions: returns one representative chunk per
    source document, ensuring the full knowledge base is represented.
    """
    all_data = collection.get(include=["documents", "metadatas"])
    seen, chunks = set(), []
    for doc, meta in zip(all_data["documents"], all_data["metadatas"]):
        src = meta.get("source", "")
        if src not in seen:
            seen.add(src)
            chunks.append(Result(page_content=doc, metadata=meta))
    return chunks[:RETRIEVAL_K]


@retry(wait=wait)
def rerank(question: str, chunks: list[Result]) -> list[Result]:
    """LLM reranks the retrieved chunks by relevance to the question."""
    if not chunks:
        return []
    prompt = (
        "Rank these document chunks by relevance to the question, most relevant first. "
        "Reply ONLY with the chunk ids in order."
    )
    chunk_text = "\n\n".join(
        f"# CHUNK {i + 1}:\n{c.page_content}" for i, c in enumerate(chunks)
    )
    response = completion(
        model=MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Question: {question}\n\n{chunk_text}"},
        ],
        response_format=RankOrder,
    )
    order = RankOrder.model_validate_json(response.choices[0].message.content).order
    valid = [i for i in order if 1 <= i <= len(chunks)]
    return [chunks[i - 1] for i in valid]


def fetch_context(question: str) -> list[Result]:
    """
    Full retrieval pipeline:
    1. Generate 3 domain-aware alternative queries
    2. Search with each query + the original question
    3. Inject holistic context for broad questions
    4. Rerank all candidates and return the best FINAL_K
    """
    queries = expand_query(question)
    candidates = search(question)
    for q in queries:
        candidates = merge(candidates, search(q))

    if is_holistic(question):
        candidates = merge(candidates, holistic_context())

    ranked = rerank(question, candidates)
    return ranked[:FINAL_K]


# ── Technique 2: Self-Evaluation Loop ─────────────────────────────────────────

def build_messages(question: str, history: list, chunks: list[Result]) -> list[dict]:
    context = "\n\n".join(
        f"[{c.metadata.get('source', 'unknown')}]\n{c.page_content}"
        for c in chunks
    )
    return (
        [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait)
def evaluate(question: str, answer: str) -> QuickEval:
    """Lightweight LLM judge: scores the answer and gives actionable feedback."""
    prompt = f"""
{DOMAIN_CONTEXT}

Evaluate this answer about InsureLLM:

Question: {question}
Answer: {answer}

Score 1–5 (accuracy + completeness + relevance). Be strict — only give 5 if perfect.
If below 4, state precisely what specific information is missing or wrong.
"""
    response = completion(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}],
        response_format=QuickEval,
    )
    return QuickEval.model_validate_json(response.choices[0].message.content)


@retry(wait=wait)
def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    """
    Generates an answer using RAG + self-evaluation loop.

    Flow:
    1. Retrieve context (query expansion + reranking)
    2. Generate answer
    3. Evaluate — if score < SCORE_THRESHOLD, regenerate with feedback
    4. Repeat up to MAX_EVAL_ATTEMPTS; return the best answer seen
    """
    chunks = fetch_context(question)
    messages = build_messages(question, history, chunks)

    best_answer, best_score = "", 0.0

    for attempt in range(1, MAX_EVAL_ATTEMPTS + 1):
        response = completion(model=MODEL, messages=messages)
        current_answer = response.choices[0].message.content

        eval_result = evaluate(question, current_answer)

        if eval_result.score > best_score:
            best_score = eval_result.score
            best_answer = current_answer

        if eval_result.score >= SCORE_THRESHOLD or eval_result.is_sufficient:
            break

        if attempt < MAX_EVAL_ATTEMPTS:
            messages.append({"role": "assistant", "content": current_answer})
            messages.append({
                "role": "user",
                "content": (
                    f"Your answer scored {eval_result.score}/5. "
                    f"Please improve it. Feedback: {eval_result.feedback}"
                ),
            })

    return best_answer, chunks
