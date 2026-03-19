from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import pickle
import os

class Embedder:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def generate_embeddings(self, texts):
        return self.model.encode(texts, show_progress_bar=True)

    def save_embeddings(self, df, embeddings, output_dir):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        with open(os.path.join(output_dir, 'embeddings.npy'), 'wb') as f:
            np.save(f, embeddings)
            
        # Optional: Save a lookup table or metadata separately
        # (Though processed CSV already has it).
        print(f"Embeddings saved to {output_dir}")

    def load_embeddings(self, embedding_path):
        return np.load(embedding_path)

if __name__ == "__main__":
    # Test path
    input_file = r"C:\Users\Vaibhav\Desktop\test\data\processed\subreddits_processed.csv"
    output_dir = r"C:\Users\Vaibhav\Desktop\test\models"
    
    if os.path.exists(input_file):
        df = pd.read_csv(input_file)
        texts = df['cleaned_text'].astype(str).tolist()
        
        embedder = Embedder()
        print(f"Generating embeddings for {len(texts)} subreddits...")
        embeddings = embedder.generate_embeddings(texts)
        
        embedder.save_embeddings(df, embeddings, output_dir)
    else:
        print(f"Error: {input_file} not found. Run preprocessor first.")
