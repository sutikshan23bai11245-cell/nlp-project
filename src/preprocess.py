import pandas as pd
import re
import os


def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    # Privacy: Replace @mentions and URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '[URL]', text)
    text = re.sub(r'\@\w+', '[USER]', text)
    # Remove special chars but keep basic punctuation
    text = re.sub(r'[^a-zA-Z\s?!.,]', '', text)
    return text.strip()


# CHECK THIS NAME: It must be exactly 'run_cleaning'
def run_cleaning(input_path):
    print(f"--- Loading data from {input_path} ---")
    df = pd.read_csv(input_path)

    # Ensure the 'text' column exists
    if 'text' not in df.columns:
        # If your CSV uses a different name, like 'post', change it here:
        df = df.rename(columns={df.columns[0]: 'text'})

    df['cleaned_text'] = df['text'].apply(clean_text)

    output_path = "data/processed/cleaned_data.csv"
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"--- Cleaned data saved to {output_path} ---")