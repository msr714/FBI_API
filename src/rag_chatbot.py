import os
import chromadb
from groq import Groq

# 1. Initialize the Groq Client with your free API Key
# Replace the text below with your actual Groq API key!
GROQ_API_KEY = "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"
client = Groq(api_key=GROQ_API_KEY)

def ask_ai_about_data(user_question):
    # 2. Connect to your local ChromaDB memory bank
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_collection(name="fbi_youtube_comments")
    
    # 3. Pull the top 5 most relevant comments based on the question
    results = collection.query(
        query_texts=[user_question],
        n_results=5
    )
    retrieved_comments = results['documents'][0]
    
    # 4. Format those comments into a single string for the AI to read
    context_str = "\n".join([f"- {comment}" for comment in retrieved_comments])
    
    # 5. Build the "System Prompt" instructing the AI how to behave
    system_prompt = (
        "You are an expert AI Data Analyst. Your job is to answer user questions "
        "about public opinion regarding the FBI based ONLY on the provided YouTube comments. "
        "Be objective, clear, and summarize what the community is saying.\n\n"
        f"Here is the relevant data from the comments:\n{context_str}"
    )
    
    print("\n🤖 Thinking...")
    
    # 6. Send the context + the question to Llama 3 on the cloud
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant", # Using a highly optimized, fast open-source model
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question}
        ],
        temperature=0.3 # Low temperature means it stays factual to the comments
    )
    
    # 7. Print the answer!
    print("\n=== AI Analysis ===")
    print(completion.choices[0].message.content)
    print("===================\n")

if __name__ == "__main__":
    print("Welcome to the FBI AI Intelligence Engine!")
    print("-----------------------------------------")
    
    # Try asking a comprehensive question about your data
    prompt = "Summarize what people are saying here about the FBI's focus and purpose."
    
    ask_ai_about_data(prompt)