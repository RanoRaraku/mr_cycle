import json
from pathlib import Path
import numpy as np
import ollama

CHAT_MODEL = "mr-cycle-32k"
EMBED_MODEL = "qwen3-embedding"
DB_DIR = Path.home() / "mr_cycle" / "rag_memory"
VECTORS_FILE = DB_DIR / "vectors.npy"
CHUNKS_FILE = DB_DIR / "chunks.json"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split study material into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def load_store() -> tuple[np.ndarray | None, list[dict]]:
    if VECTORS_FILE.exists() and CHUNKS_FILE.exists():
        vectors = np.load(VECTORS_FILE)
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        return vectors, chunks
    return None, []


def save_store(vectors: np.ndarray, chunks: list[dict]) -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(VECTORS_FILE, vectors)
    CHUNKS_FILE.write_text(json.dumps(chunks, indent=2), encoding="utf-8")


def learn_from_text(text: str, source: str = "manual_note") -> int:
    """Embed new material and append it to mr_cycle's persistent memory."""
    new_pieces = chunk_text(text)
    if not new_pieces:
        return 0

    # Batch embed all chunks in a single Ollama call
    res = ollama.embed(model=EMBED_MODEL, input=new_pieces)
    new_vecs = np.array(res["embeddings"], dtype=np.float32)
    # L2-normalize so dot product == cosine similarity
    new_vecs /= np.linalg.norm(new_vecs, axis=1, keepdims=True) + 1e-10

    old_vecs, chunks = load_store()
    if old_vecs is not None:
        vectors = np.vstack([old_vecs, new_vecs])
    else:
        vectors = new_vecs

    for piece in new_pieces:
        chunks.append({"source": source, "text": piece})

    save_store(vectors, chunks)
    return len(new_pieces)


def learn_from_file(filepath: str | Path) -> int:
    """Ingest a .txt, .md, or .py file into mr_cycle's memory."""
    path = Path(filepath)
    content = path.read_text(encoding="utf-8")
    return learn_from_text(content, source=path.name)


def ask_mr_cycle(question: str, top_k: int = 4) -> str:
    """Retrieve matching material and generate a grounded response."""
    vectors, chunks = load_store()
    context_block = "No saved reference material yet."

    if vectors is not None and len(chunks) > 0:
        q_res = ollama.embed(model=EMBED_MODEL, input=question)
        q_vec = np.array(q_res["embeddings"][0], dtype=np.float32)
        q_vec /= np.linalg.norm(q_vec) + 1e-10

        scores = vectors @ q_vec
        top_indices = np.argsort(scores)[::-1][:top_k]

        retrieved = [
            f"[{chunks[i]['source']} | Score: {scores[i]:.2f}]\n{chunks[i]['text']}"
            for i in top_indices
        ]
        context_block = "\n\n---\n\n".join(retrieved)

    prompt = (
        "Use the following reference material from my personal trading playbook "
        "to ground your response. Cite the source file when applying specific rules.\n\n"
        f"=== REFERENCE MATERIAL ===\n{context_block}\n\n"
        f"=== QUESTION ===\n{question}"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


if __name__ == "__main__":
    # 1. Teach mr_cycle a custom rule (or call learn_from_file("notes/elliott_rules.md"))
    added = learn_from_text(
        "My Pitchfork + Fib Confluence Rule: Only enter a Wave 3 or Wave C reversal "
        "when price touches the lower Andrews' Pitchfork median line parallel AND aligns "
        "within 0.5% of the 0.618 or 0.786 Fibonacci retracement of the prior impulse.",
        source="confluence_rules.md",
    )
    print(f"Stored {added} chunk(s) in {DB_DIR}.\n")

    # 2. Query mr_cycle using that learned material
    answer = ask_mr_cycle("When am I allowed to enter a Wave C reversal?")
    print(answer)