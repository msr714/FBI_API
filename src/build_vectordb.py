import pandas as pd
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import os
import torch

def create_vector_database():
    input_csv = "data/intelligence_data.csv"
    
    print(f"Loading data from {input_csv}...")
    if not os.path.exists(input_csv):
        print(f"ERROR: Cannot find {input_csv}.")
        return

    df = pd.read_csv(input_csv)
    print(f"Building Vector Database with {len(df)} comments...")

    # --- HARDWARE CHECK ---
    if torch.cuda.is_available():
        print(f"🚀 Success! Found your GPU: {torch.cuda.get_device_name(0)}. Using CUDA acceleration.")
        device_target = "cuda"
    else:
        print("⚠️ CUDA GPU not fully detected by PyTorch yet. Running safely on CPU.")
        device_target = "cpu"

    # 1. Initialize ChromaDB Persistent Client
    chroma_client = chromadb.PersistentClient(path="./chroma_db")

    # 2. Set up our explicit embedding engine
    gpu_embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2", 
        device=device_target
    )

    # 3. Clear existing collection to completely prevent function mismatch errors
    collection_name = "fbi_youtube_comments"
    try:
        chroma_client.delete_collection(name=collection_name)
        print(f"Cleared old test collection config for '{collection_name}'...")
    except Exception:
        # If it doesn't exist yet, that's perfectly fine!
        pass

    # 4. Create a fresh collection with the new embedding function rules
    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=gpu_embedding_function
    )

    documents = df['final_processed_text'].astype(str).tolist()
    metadatas = [{"sentiment": s, "keywords": k} for s, k in zip(df['sentiment'], df['keywords'])]
    ids = [f"row_{i}" for i in range(len(df))]

    print("Injecting data and calculating math vectors...")
    
    # Batch processing loops
    batch_size = 1000
    for i in range(0, len(documents), batch_size):
        end_idx = min(i + batch_size, len(documents))
        collection.add(
            documents=documents[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )
        print(f"Indexed records {i} to {end_idx}/{len(documents)}...")

    print("SUCCESS! Your complete Vector Database is built.")

if __name__ == "__main__":
    create_vector_database()