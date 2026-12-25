"""
Phase 1: Build the vector database.

What this script does, in plain terms:
  1. Loads your 443 abstracts from data/pubmed_abstracts.json
  2. Splits each abstract into smaller "chunks" of text (fixed-size chunking)
  3. Converts each chunk into a vector (a list of numbers representing its meaning) using
     a local embedding model
  4. Stores those vectors in ChromaDB, a local vector database, so we can search them later

Run:
  python src/build_vector_db.py
"""

import json
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/pubmed_abstracts.json"
CHROMA_DB_PATH = "data/chroma_db"          # ChromaDB will create this folder itself
COLLECTION_NAME = "pubmed_alzheimers"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"       # small, fast, free, runs on CPU

# Chunk size in characters (roughly ~100-150 words per chunk)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def load_abstracts():
    with open(DATA_PATH, "r") as f:
        return json.load(f)


def build_chunks(abstracts):
    """Split each abstract's text into overlapping chunks, tagging each chunk
    with metadata so we always know which pmid/title it came from."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    all_chunks = []
    all_metadatas = []
    all_ids = []

    for article in abstracts:
        pmid = article["pmid"]
        title = article["title"]
        text = article["abstract"]

        chunks = splitter.split_text(text)

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "pmid": pmid,
                "title": title,
                "year": article.get("year", "unknown"),
                "chunk_index": i,
            })
            all_ids.append(f"{pmid}_chunk{i}")

    return all_chunks, all_metadatas, all_ids


def main():
    print("Loading abstracts...")
    abstracts = load_abstracts()
    print(f"  Loaded {len(abstracts)} abstracts")

    print("Chunking text...")
    chunks, metadatas, ids = build_chunks(abstracts)
    print(f"  Created {len(chunks)} chunks total")

    print(f"Loading embedding model ({EMBEDDING_MODEL})... this may take a minute the first time")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Generating embeddings for all chunks... this may take a few minutes")
    embeddings = model.encode(chunks, show_progress_bar=True, batch_size=32)

    print("Connecting to ChromaDB (local, persistent)...")
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Delete the collection if it already exists, so re-running this script is safe
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"  Deleted existing collection '{COLLECTION_NAME}' to rebuild fresh")
    except Exception:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    print("Storing chunks + embeddings in ChromaDB...")
    # ChromaDB has a max batch size, so we insert in batches to be safe
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size].tolist(),
            documents=chunks[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )

    print(f"\nDone. Vector DB saved to '{CHROMA_DB_PATH}' with {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
