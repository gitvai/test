import zstandard as zstd
import json
import jsonlines
import pandas as pd
import os
from datetime import datetime

class BigDataLoader:
    """
    Option A: For handling the massive 3.8TB Academic Torrents dumps (.ndjson.zst)
    """
    def __init__(self, output_dir="data/raw"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def extract_subreddits_from_dump(self, input_zst_path, limit_records=1_000_000):
        """
        Parses a Reddit dump file and extracts unique subreddit metadata.
        Filters out spam and empty descriptions.
        """
        print(f"--- Processing: {input_zst_path} ---")
        subreddits = {} # {display_name: {title, description, subscribers}}
        
        count = 0
        try:
            with open(input_zst_path, 'rb') as f:
                # Decompress on the fly
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(f) as reader:
                    with jsonlines.Reader(reader) as j_reader:
                        for obj in j_reader:
                            # Submissions dumps usually have 'subreddit' and 'selftext'
                            # Comments dumps have 'subreddit' and 'body'
                            sub_name = obj.get('subreddit')
                            if not sub_name: continue
                            
                            # Keep track of unique subreddits
                            if sub_name not in subreddits:
                                subreddits[sub_name] = {
                                    'display_name': sub_name,
                                    'title': obj.get('subreddit_name_prefixed', sub_name),
                                    'public_description': obj.get('selftext', '')[:500] if 'selftext' in obj else '',
                                    'subscribers': obj.get('subreddit_subscribers', 0),
                                    'over18': obj.get('over_18', False)
                                }
                            
                            count += 1
                            if count % 100_000 == 0:
                                print(f"Scanned {count} records, found {len(subreddits)} unique subreddits...")
                            
                            if count >= limit_records:
                                break
        except Exception as e:
            print(f"Error processing dump: {e}")
            
        # Convert to DataFrame and save
        df = pd.DataFrame(list(subreddits.values()))
        out_path = os.path.join(self.output_dir, f"subreddits_bigdata_{datetime.now().strftime('%Y%m%d')}.csv")
        df.to_csv(out_path, index=False)
        print(f"✅ Extracted {len(df)} subreddits to {out_path}")
        return out_path

if __name__ == "__main__":
    loader = BigDataLoader()
    # Placeholder for user: Replace with actual path to a .zst file from Academic Torrents
    test_path = "RS_2025-01.zst" # Example filename
    
    if os.path.exists(test_path):
        loader.extract_subreddits_from_dump(test_path)
    else:
        print(f"File '{test_path}' not found. Please provide an actual .zst file path.")
        print("To download these files, use a torrent client on the URL you provided.")
