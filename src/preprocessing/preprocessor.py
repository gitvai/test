import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
import os

# Download NLTK data (optional, can be skipped if already present)
try:
    nltk.download('stopwords', quiet=True)
except Exception:
    pass

class Preprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove stop words
        # text = ' '.join([word for word in text.split() if word not in self.stop_words])
        
        return text

    def process_csv(self, input_path, output_path):
        # Load data with robustness
        df = pd.read_csv(input_path, skip_blank_lines=True)
        
        # If the first column is unnamed or the header is shifted due to a blank line at the top
        if df.columns[0].startswith('Unnamed') or 'display_name' not in df.columns:
            # Re-read while skipping the first few lines if they are problematic
            df = pd.read_csv(input_path, skiprows=lambda x: x == 0 if pd.read_csv(input_path, nrows=0).columns[0].startswith('Unnamed') else False)
            # Simpler: just reload and try to find where the header actually is
            # Actually, just drop rows where all elements are NaN
            df = df.dropna(how='all')
            if 'display_name' not in df.columns:
                 # Backup: search for the row containing 'display_name'
                 raw = pd.read_csv(input_path, header=None)
                 header_idx = raw[raw.apply(lambda r: r.str.contains('display_name', na=False).any(), axis=1)].index[0]
                 df = pd.read_csv(input_path, skiprows=header_idx)
        
        # Standardize columns
        df.columns = [c.strip() for c in df.columns]
        
        # Combine title and descriptions
        df['combined_text'] = df['display_name'].fillna('') + " " + df['title'].fillna('') + " " + df['public_description'].fillna('')
        
        # Clean the combined text
        df['cleaned_text'] = df['combined_text'].apply(self.clean_text)
        
        # Only keep rows with meaningful content
        df = df[df['cleaned_text'].str.strip().str.len() > 0]
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save processed data
        df.to_csv(output_path, index=False)
        print(f"Processed {len(df)} subreddits. Saved to {output_path}")
        return df

if __name__ == "__main__":
    # Test script
    preprocessor = Preprocessor()
    input_file = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_sample.csv"
    output_file = r"C:\Users\Vaibhav\Desktop\test\data\processed\subreddits_processed.csv"
    
    if os.path.exists(input_file):
        preprocessor.process_csv(input_file, output_file)
    else:
        print(f"Error: Could not find {input_file}")
