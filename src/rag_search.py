import chromadb

def search_comments(query_text, n_results=3):
    # 1. Connect to the database we saved in the last step
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # 2. Open our specific collection
    collection = chroma_client.get_collection(name="fbi_youtube_comments")
    
    # 3. Perform the AI Search
    print(f"\n🔍 Searching your database for: '{query_text}'...\n")
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    
    # 4. Display the results nicely
    documents = results['documents'][0]
    metadatas = results['metadatas'][0]
    
    for i in range(len(documents)):
        print(f"--- Match {i+1} ---")
        print(f"Comment: {documents[i]}")
        # We can also see the sentiment and keywords we extracted earlier!
        print(f"Sentiment: {metadatas[i]['sentiment']}")
        print(f"Keywords: {metadatas[i]['keywords']}\n")

if __name__ == "__main__":
    # You can change this text to search for anything you want!
    my_question = "What do people think about the FBI and the government?"
    
    search_comments(my_question)