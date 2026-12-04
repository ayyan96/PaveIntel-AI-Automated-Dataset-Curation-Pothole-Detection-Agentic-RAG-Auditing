"""Gemini embeddings and persistent, pure-Python cosine vector retrieval."""

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from audit_tools import Auditor, load_inputs
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
EMBEDDING = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-2")
BATCH_SIZE = 50
DELAY = 65
MAX_RETRIES = 5


def make_documents(coco, metrics):
    docs = []
    grouped = defaultdict(list)
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    for a in coco["annotations"]:
        grouped[a.get("image_id")].append(a)
    for image in coco["images"]:
        rows = grouped.pop(image["id"], [])
        for offset in range(0, max(1, len(rows)), 3):
            lines = [
                f"Image ID: {image['id']}. Filename: {image.get('file_name')}. Dimensions: {image.get('width')} x {image.get('height')}. Total annotations: {len(rows)}."
            ]
            for a in rows[offset : offset + 3]:
                lines.append(
                    f"Annotation ID: {a.get('id')}. Category: {categories.get(a.get('category_id'), 'unknown')}. Bounding box: {a.get('bbox')}. Area: {a.get('area')}. Confidence: {a.get('score')}."
                )
            docs.append(
                Document(
                    page_content="\n".join(lines),
                    metadata={
                        "source": "annotations.json",
                        "image_id": image["id"],
                        "chunk": offset // 3,
                    },
                )
            )
    for image_id, rows in grouped.items():
        for a in rows:
            docs.append(
                Document(
                    page_content=f"Orphan annotation: {a.get('id')}, Unknown image ID: {image_id}, Bounding box: {a.get('bbox')}",
                    metadata={"source": "annotations.json", "image_id": image_id},
                )
            )
    for i, record in enumerate(metrics):
        epoch = record.get("epoch", i + 1)
        docs.append(
            Document(
                page_content=f"Training epoch {epoch} metrics: " + json.dumps(record),
                metadata={"source": "training_metrics.json", "epoch": epoch},
            )
        )
    auditor = Auditor(coco, metrics)
    for source, result in [
        ("annotations.json", auditor.get_dataset_statistics()),
        ("training_metrics.json", auditor.analyze_training_metrics()),
    ]:
        docs.append(
            Document(
                page_content="Summary: " + json.dumps(result),
                metadata={"source": source, "type": "summary"},
            )
        )
    return docs


def unit_vector(values):
    vector = [float(v) for v in values]
    norm = math.sqrt(math.fsum(v * v for v in vector))
    if not vector or not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid embedding vector")
    return [v / norm for v in vector]


class PythonVectorStore:
    def __init__(self, docs, vectors, embedding):
        if not docs or len(docs) != len(vectors):
            raise ValueError("Document and vector counts do not match")
        self.docs = docs
        self.vectors = [unit_vector(v) for v in vectors]
        self.embedding = embedding
        self.dimension = len(self.vectors[0])
        if any(len(v) != self.dimension for v in self.vectors):
            raise ValueError("Embedding dimensions do not match")

    def similarity_search(self, query, k=5):
        if k <= 0:
            return []
        q = unit_vector(self.embedding.embed_query(query))
        if len(q) != self.dimension:
            raise ValueError(
                "Query and stored embedding dimensions differ. Check embedding model."
            )
        scores = [math.fsum(a * b for a, b in zip(q, v)) for v in self.vectors]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k]]


def save_json_atomic(path, payload):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(
            payload, f, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
    temp.replace(path)


def load_cache(path, signature, total):
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        vectors = payload["vectors"]
        if (
            payload["signature"] != signature
            or not isinstance(vectors, list)
            or len(vectors) > total
        ):
            return []
        if vectors:
            dim = len(vectors[0])
            for v in vectors:
                if len(v) != dim:
                    raise ValueError("Inconsistent vector dimensions")
                unit_vector(v)
        return vectors
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        print("Ignoring unreadable or invalid embedding cache.")
        return []


def embed_with_retry(embedding, texts):
    for attempt in range(MAX_RETRIES):
        try:
            return embedding.embed_documents(texts)
        except Exception as exc:
            message = str(exc)
            if (
                "429" not in message and "RESOURCE_EXHAUSTED" not in message
            ) or attempt == MAX_RETRIES - 1:
                raise
            seconds = DELAY * (attempt + 1)
            print(f"Rate limit reached; retrying in {seconds} seconds.", flush=True)
            time.sleep(seconds)


def build_index(data_dir, output_dir, *, cached_only=False):
    print("[1/5] Loading JSON files...")
    coco, metrics = load_inputs(data_dir)
    print(
        f"Images: {len(coco['images'])}\nAnnotations: {len(coco['annotations'])}\nTraining epochs: {len(metrics)}"
    )
    print("[2/5] Creating document chunks...")
    docs = make_documents(coco, metrics)
    print(f"Created {len(docs)} documents")
    print("[3/5] Initializing Gemini embeddings...")
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Gemini API key is missing from .env")
    embedding = GoogleGenerativeAIEmbeddings(model=EMBEDDING, google_api_key=api_key)
    records = [{"text": d.page_content, "metadata": d.metadata} for d in docs]
    signature = hashlib.sha256(
        json.dumps(
            {"model": EMBEDDING, "documents": records, "version": 1}, sort_keys=True
        ).encode("utf-8")
    ).hexdigest()
    output_dir = Path(output_dir)
    cache = output_dir / "embedding_checkpoint.json"
    final = output_dir / "vectors.json"
    vectors = load_cache(final, signature, len(docs))
    if cached_only:
        if len(vectors) != len(docs):
            raise ValueError(
                f"No complete matching index at {final}. Restore the saved index "
                "and its exact GEMINI_EMBEDDING_MODEL setting."
            )
        return PythonVectorStore(docs, vectors, embedding), Auditor(coco, metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(vectors) == len(docs):
        print("[4/5] Loading saved document vectors (no embedding API calls).")
    else:
        vectors = load_cache(cache, signature, len(docs))
        print(
            f"[4/5] Generating embeddings in batches. Resuming at {len(vectors)}/{len(docs)}"
        )
        # A resumed run may still share the previous minute's quota; retry handles that.
        for start in range(len(vectors), len(docs), BATCH_SIZE):
            batch = docs[start : start + BATCH_SIZE]
            print(
                f"Embedding documents {start + 1}-{start + len(batch)}...", flush=True
            )
            new = embed_with_retry(embedding, [d.page_content for d in batch])
            if len(new) != len(batch):
                raise ValueError("Embedding count mismatch")
            new = [[float(x) for x in v] for v in new]
            expected = len(vectors[0]) if vectors else len(new[0])
            for v in new:
                if len(v) != expected:
                    raise ValueError("Embedding dimension mismatch")
                unit_vector(v)
            vectors.extend(new)
            save_json_atomic(cache, {"signature": signature, "vectors": vectors})
            print(
                f"Progress: {len(vectors)}/{len(docs)} — checkpoint saved.", flush=True
            )
            if len(vectors) < len(docs):
                print(f"Waiting {DELAY} seconds before next batch...", flush=True)
                time.sleep(DELAY)
    print("[5/5] Creating Python cosine vector store...")
    store = PythonVectorStore(docs, vectors, embedding)
    if not final.exists() or len(load_cache(final, signature, len(docs))) != len(docs):
        save_json_atomic(
            final,
            {
                "signature": signature,
                "model": EMBEDDING,
                "documents": records,
                "vectors": vectors,
            },
        )
    if cache.exists():
        cache.unlink()
    print("Vector store ready!")
    print(
        f"Total documents: {len(docs)}\nTotal vectors: {len(vectors)}\nEmbedding dimensions: {store.dimension}\nSaved at: {final}"
    )
    return store, Auditor(coco, metrics)


if __name__ == "__main__":
    build_index(ROOT / "data", ROOT / "vector_store")
