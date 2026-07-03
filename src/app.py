import streamlit as st
import chromadb
from groq import Groq

# 1. Page Configuration
st.set_page_config(
    page_title="FBI AI Public Intelligence Dashboard", 
    page_icon="🕵️‍♂️", 
    layout="wide"
)

# 2. Initialize Client
# IMPORTANT: Use your actual Groq API key here
GROQ_API_KEY = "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"
client = Groq(api_key=GROQ_API_KEY)

# 3. Connect to ChromaDB
@st.cache_resource
def get_chroma_collection():
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return chroma_client.get_collection(name="fbi_youtube_comments")

# 4. App Header UI
st.title("🕵️‍♂️ FBI YouTube Public Opinion Engine")
st.markdown(
    "This dashboard uses **Retrieval-Augmented Generation (RAG)** to analyze public "
    "sentiment across your 56,711 comment dataset."
)
st.divider()

# 5. User Input
user_question = st.text_input(
    "What would you like to ask the dataset?", 
    value="Summarize the core criticisms and positive points people make about the FBI."
)

# 6. Unified Execution Trigger Button
if st.button("Run AI Data Analysis", type="primary", key="analyze_button"):
    
    # --- AGENT ROUTER (The Smart Logic) ---
    casual_greetings = ["hi", "hello", "hey", "who are you", "help"]
    if any(word in user_question.lower() for word in casual_greetings) and len(user_question) < 20:
        st.subheader("🤖 AI Agent Response")
        st.write("Hello! I am your FBI Public Intelligence Agent. I have access to over 56,000 YouTube comments. Ask me to analyze public sentiment, political ties, or criticisms regarding the FBI!")
        st.stop() 

    # --- DATABASE RETRIEVAL (The RAG Logic) ---
    try:
        collection = get_chroma_collection()
    except Exception as e:
        st.error("🔴 Could not connect to the database. Is build_vectordb.py finished?")
        st.stop()
        
    with st.spinner("🧠 Searching 56,711 comments and synthesizing data..."):
        results = collection.query(query_texts=[user_question], n_results=7)
        retrieved_comments = results['documents'][0]
        metadatas = results['metadatas'][0]
        
        context_str = "\n".join([f"- {comment}" for comment in retrieved_comments])
        system_prompt = (
            "You are an expert AI Data Analyst. Your job is to answer user questions "
            "about public opinion regarding the FBI based ONLY on the provided YouTube comments.\n\n"
            "Formatting Rules:\n"
            "- Break down your findings into clear thematic points.\n"
            "- Use bullet points and bold headers.\n"
            "- Keep your response professional, objective, and analytical.\n\n"
            f"Here is the relevant data from the comments:\n{context_str}"
        )
        
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question}
            ],
            temperature=0.3
        )
        
        # Display Results
        st.subheader("📊 Synthesis & Insights")
        st.write(completion.choices[0].message.content)
        
        st.divider()
        
        # Show Sources
        with st.expander("🔍 Show Source Verbatims (ChromaDB Retrieval)"):
            for idx, (comment, meta) in enumerate(zip(retrieved_comments, metadatas)):
                st.markdown(f"**Source Segment {idx+1}**")
                st.info(f'"{comment}"')
                st.caption(f"Tag: {meta['sentiment']} | Focus: {meta['keywords']}")