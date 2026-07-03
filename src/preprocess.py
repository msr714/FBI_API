import pandas as pd
import re
import os

def clean_text(text):
    """A lightning-fast cleaner for YouTube comments."""
    if not isinstance(text, str):
        return ""
    
    # 1. Remove web links
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # 2. Remove weird symbols but keep basic punctuation (.,!?')
    text = re.sub(r'[^A-Za-z0-9\s\.,!\?\']+', '', text)
    
    # 3. Remove extra blank spaces and newlines
    text = " ".join(text.split())
    
    return text

def run_preprocessing():
    """Main function to run our high-speed cleaning process."""
    # NOTE: Change this back to data/raw_fbi_comments.csv to run the full 54k!
    input_csv = "data/raw_fbi_comments.csv" 
    output_csv = "data/processed_data.csv"
    column_name = "text" 

    print(f"Loading data from {input_csv}...")
    
    if not os.path.exists(input_csv):
        print(f"ERROR: Cannot find {input_csv}.")
        return

    df = pd.read_csv(input_csv)

    if column_name not in df.columns:
        print(f"ERROR: Cannot find '{column_name}' column.")
        return

    print("Cleaning 54,000 comments (this will only take a few seconds!)...")
    
    # We only need one fast step now!
    df['final_processed_text'] = df[column_name].apply(clean_text)

    df.to_csv(output_csv, index=False)
    print(f"SUCCESS! Cleaned data saved to {output_csv}")

if __name__ == "__main__":
    run_preprocessing()