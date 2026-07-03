import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

def run_tests():
    print("🧪 Starting System Test Suite...")
    
    # 1. Connect to your built database
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Use the same embedding function as your builder
    embedding_func = SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2", 
        device="cpu" # Uses CPU for quick test execution
    )
    
    collection = chroma_client.get_collection(
        name="fbi_youtube_comments",
        embedding_function=embedding_func
    )
    
    # 2. Define test scenarios
    test_queries = [
        "What do people think about the FBI?",
        "FBI sucks",
        "FBI corruption"
    ]
    
    # 3. Execute tests
    for query in test_queries:
        print(f"\n--- Testing Query: '{query}' ---")
        results = collection.query(query_texts=[query], n_results=3)
        
        for i, doc in enumerate(results['documents'][0]):
            sentiment = results['metadatas'][0][i]['sentiment']
            print(f"Result {i+1}: [{sentiment.upper()}] {doc[:100]}...")

    print("\n✅ Test Suite Complete.")

if __name__ == "__main__":
    run_tests()