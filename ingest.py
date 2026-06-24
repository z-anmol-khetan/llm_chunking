#!/usr/bin/env python3
"""
Embed chunks from chunks JSON and store in Weaviate.

Usage:
    python ingest.py chunks_sql.json
    python ingest.py chunks_sql.json --collection PdfChunks --batch 32
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import weaviate
import weaviate.classes as wvc
from sentence_transformers import SentenceTransformer

EMBED_MODEL_PATH = "/opt/models/bge-large-en-v1.5"
DEFAULT_COLLECTION = "PdfChunks"
EMBED_DIM = 1024  # bge-large-en-v1.5 output dim


def load_chunks(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text())
    return data["chunks"] if isinstance(data, dict) else data


def get_or_create_collection(client: weaviate.WeaviateClient, name: str):
    if client.collections.exists(name):
        print(f"Collection '{name}' already exists — reusing.")
        return client.collections.get(name)

    print(f"Creating collection '{name}'...")
    collection = client.collections.create(
        name=name,
        vectorizer_config=wvc.config.Configure.Vectorizer.none(),
        vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
            distance_metric=wvc.config.VectorDistances.COSINE,
        ),
        properties=[
            wvc.config.Property(name="chunk_id",   data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="chunk_type", data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="chunk_text", data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="context",    data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="topic",      data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="section",    data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="page",       data_type=wvc.config.DataType.INT),
            wvc.config.Property(name="doc_id",     data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            wvc.config.Property(name="embed_text", data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            # table chunks
            wvc.config.Property(name="table_json", data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
            # figure chunks
            wvc.config.Property(name="image_data", data_type=wvc.config.DataType.BLOB),
            wvc.config.Property(name="image_mime", data_type=wvc.config.DataType.TEXT,
                                skip_vectorization=True),
        ],
    )
    print(f"Collection '{name}' created.")
    return collection


def build_properties(chunk: dict) -> dict:
    props = {
        "chunk_id":   chunk.get("chunk_id", 0),
        "chunk_type": chunk.get("chunk_type", "prose"),
        "chunk_text": chunk.get("chunk_text", ""),
        "context":    chunk.get("context", ""),
        "topic":      chunk.get("topic", ""),
        "section":    chunk.get("section", ""),
        "page":       chunk.get("page", 0),
        "doc_id":     chunk.get("doc_id", ""),
        "embed_text": chunk.get("embed_text", ""),
    }
    if "table_json" in chunk:
        props["table_json"] = chunk["table_json"]
    if "image_data" in chunk:
        props["image_data"] = chunk["image_data"]
        props["image_mime"] = chunk.get("image_mime", "image/png")
    return props


def ingest(chunks_path: str, collection_name: str, batch_size: int):
    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

    # dedup by content hash
    seen = set()
    deduped = []
    for c in chunks:
        h = hashlib.md5(c.get("chunk_text", "").encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            deduped.append(c)
    if len(deduped) < len(chunks):
        print(f"Deduplicated: {len(chunks)} → {len(deduped)} chunks")
    chunks = deduped

    print(f"Loading embedding model: {EMBED_MODEL_PATH}")
    embedder = SentenceTransformer(EMBED_MODEL_PATH)
    print("Embedding model ready.\n")

    print("Connecting to Weaviate at localhost:8080...")
    client = weaviate.connect_to_local()
    print(f"Weaviate ready: {client.is_ready()}\n")

    collection = get_or_create_collection(client, collection_name)

    # embed in batches
    texts = [c.get("embed_text") or c.get("chunk_text", "") for c in chunks]
    print(f"Embedding {len(texts)} chunks in batches of {batch_size}...")
    vectors = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()

    # insert into Weaviate
    print("\nInserting into Weaviate...")
    inserted = 0
    with collection.batch.fixed_size(batch_size=batch_size) as batch:
        for chunk, vector in zip(chunks, vectors):
            batch.add_object(
                properties=build_properties(chunk),
                vector=vector,
            )
            inserted += 1

    print(f"\nDone. {inserted} chunks inserted into '{collection_name}'.")

    # quick sanity check
    count = collection.aggregate.over_all(total_count=True).total_count
    print(f"Collection now has {count} objects.")
    client.close()


def main():
    parser = argparse.ArgumentParser(description="Embed and ingest PDF chunks into Weaviate")
    parser.add_argument("chunks", help="Path to chunks JSON file")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Weaviate collection name")
    parser.add_argument("--batch", type=int, default=32, help="Embedding + insert batch size")
    args = parser.parse_args()

    ingest(args.chunks, args.collection, args.batch)


if __name__ == "__main__":
    main()
