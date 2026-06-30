import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH       = r"C:\Users\SubashBista\OneDrive - ReUnite\Desktop\cloudcertifieddata.csv"
EMBEDDINGS_PATH = "embeddings.npy"   # saved embeddings (vectors)
INDEX_PATH      = "faiss.index"      # saved FAISS index
RECORDS_PATH    = "records.pkl"      # saved original rows for lookup
MODEL_NAME      = "all-MiniLM-L6-v2" # free local embedding model
# ─────────────────────────────────────────────────────────────────────────────


def load_data(path):
    """Load CSV and drop any rows with missing values."""
    print("Loading data...")
    df = pd.read_csv(path)
    df = df.dropna(subset=["prescribed_drug", "prescribed_sig", "transferred_sig"])
    print(f"  Loaded {len(df):,} rows")
    return df


def build_texts(df):
    """Combine drug + sig into a single string per row for embedding."""
    print("Building combined texts...")
    texts = (
        "Drug: " + df["prescribed_drug"].str.strip() +
        " | Sig: " + df["prescribed_sig"].str.strip()
    )
    return texts.tolist()


def create_embeddings(texts, model_name):
    """Convert all texts into embedding vectors using sentence-transformers."""
    print(f"Loading embedding model '{model_name}'...")
    model = SentenceTransformer(model_name)

    print(f"Embedding {len(texts):,} texts (this may take a few minutes)...")
    embeddings = model.encode(
        texts,
        batch_size=64,        # process 64 texts at a time
        show_progress_bar=True,
        convert_to_numpy=True
    )
    print(f"  Embeddings shape: {embeddings.shape}")
    return embeddings


def build_faiss_index(embeddings):
    """Store embeddings in a FAISS index for fast similarity search."""
    print("Building FAISS index...")
    dimension = embeddings.shape[1]  # size of each vector

    # Normalize vectors so cosine similarity = dot product (faster search)
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(dimension)  # IP = Inner Product (cosine similarity)
    index.add(embeddings)
    print(f"  FAISS index built with {index.ntotal:,} vectors")
    return index


def save_artifacts(embeddings, index, records):
    """Save everything to disk so we never have to redo this step."""
    print("Saving to disk...")
    np.save(EMBEDDINGS_PATH, embeddings)
    faiss.write_index(index, INDEX_PATH)
    with open(RECORDS_PATH, "wb") as f:
        pickle.dump(records, f)
    print(f"  Saved: {EMBEDDINGS_PATH}, {INDEX_PATH}, {RECORDS_PATH}")


def main():
    # Skip if already done
    if os.path.exists(INDEX_PATH) and os.path.exists(RECORDS_PATH):
        print("Embeddings already exist! Delete the files to re-embed.")
        return

    df         = load_data(DATA_PATH)
    texts      = build_texts(df)
    embeddings = create_embeddings(texts, MODEL_NAME)
    index      = build_faiss_index(embeddings)

    # Save the original records for lookup later
    records = df[["prescribed_drug", "prescribed_sig", "transferred_sig"]].to_dict("records")
    save_artifacts(embeddings, index, records)

    print("\nDone! Embedding phase complete.")
    print(f"  Total records indexed: {len(records):,}")


if __name__ == "__main__":
    main()
