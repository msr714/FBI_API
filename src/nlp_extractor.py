import pandas as pd
import spacy
import os

print("Loading spaCy AI model...")
# Load the spaCy English model we downloaded earlier
nlp = spacy.load("en_core_web_sm")

def extract_nlp_insights(text):
    """
    Extracts Named Entities (People, Orgs) and gauges basic sentiment 
    using a lightweight, zero-dependency keyword matching system.
    """
    if not isinstance(text, str) or text.strip() == "":
        return "Neutral", "", ""
        
    doc = nlp(text)
    
    # 1. Extract Named Entities (e.g., "FBI", "Trump", "USA")
    entities = [f"{ent.text} ({ent.label_})" for ent in doc.ents]
    entities_str = ", ".join(list(set(entities))) # Remove duplicates
    
    # 2. Extract Keywords (Main nouns/topics being discussed)
    keywords = [chunk.text.lower() for chunk in doc.noun_chunks if len(chunk.text) > 2]
    keywords_str = ", ".join(list(set(keywords))[:5] )# Keep top 5 unique keywords
    
    # 3. Simple, fast rule-based sentiment calculation
    # (Perfect for social media slang without needing heavy model downloads)
    positive_words = {'good', 'great', 'awesome', 'w', 'right', 'yes', 'love', 'truth', 'based', 'real', 'win'}
    negative_words = {'bad', 'wrong', 'fake', 'corrupt', 'lie', 'lies', 'worst', 'hate', 'l', 'jail', 'stop'}
    
    score = 0
    for token in doc:
        word = token.text.lower()
        if word in positive_words:
            score += 1
        elif word in negative_words:
            score -= 1
            
    if score > 0:
        sentiment = "Positive"
    elif score < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"
        
    return sentiment, entities_str, keywords_str

def run_extraction():
    input_csv = "data/processed_data.csv"
    output_csv = "data/intelligence_data.csv"
    
    print(f"Reading cleaned data from {input_csv}...")
    if not os.path.exists(input_csv):
        print(f"ERROR: Cannot find {input_csv}. Did you run preprocess.py first?")
        return
        
    df = pd.read_csv(input_csv)
    
    print("Extracting AI insights from comments (Sentiment, Entities, Keywords)...")
    
    # Create empty lists to hold our results
    sentiments = []
    entities_list = []
    keywords_list = []
    
    # Loop through the rows and apply our extractor
    for count, text in enumerate(df['final_processed_text']):
        sentiment, entities, keywords = extract_nlp_insights(text)
        sentiments.append(sentiment)
        entities_list.append(entities)
        keywords_list.append(keywords)
        
        # Print a progress update every 10,000 comments so you know it's working
        if (count + 1) % 10000 == 0:
            print(f"Processed {count + 1}/{len(df)} comments...")

    # Add the new intelligence columns to our data frame
    df['sentiment'] = sentiments
    df['named_entities'] = entities_list
    df['keywords'] = keywords_list
    
    # Save the finalized dataset
    print(f"Saving final dataset to {output_csv}...")
    df.to_csv(output_csv, index=False)
    print("SUCCESS! Your intelligence dataset is fully built.")

if __name__ == "__main__":
    run_extraction()