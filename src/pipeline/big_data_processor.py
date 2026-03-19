import zstandard as zstd
import os
import json
import logging
import multiprocessing
from datetime import datetime
import pandas as pd
from collections import defaultdict

# Setup logging following the Watchful1/PushshiftDumps pattern
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/big_data_processor.log") if os.path.exists("logs") else logging.StreamHandler()
    ]
)
log = logging.getLogger("big_data")

def process_single_file(file_info):
    """
    Process a single .zst or .ndjson file and extract subreddit metadata.
    Designed for multiprocess execution.
    """
    input_path, output_dir = file_info
    subreddits = {} # {name: {metadata}}
    
    log.info(f"Starting file: {os.path.basename(input_path)}")
    
    try:
        with open(input_path, 'rb') as f:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f) as reader:
                # We read in chunks to handle JSON lines correctly
                buffer = ""
                while True:
                    chunk = reader.read(1024 * 1024 * 16) # 16MB chunk
                    if not chunk:
                        break
                    
                    lines = (buffer + chunk.decode('utf-8', errors='ignore')).split("\n")
                    buffer = lines.pop() # Last element might be incomplete
                    
                    for line in lines:
                        if not line.strip(): continue
                        try:
                            obj = json.loads(line)
                            sub_name = obj.get('subreddit')
                            if not sub_name: continue
                            
                            # Collect metadata
                            if sub_name not in subreddits:
                                subreddits[sub_name] = {
                                    'display_name': sub_name,
                                    'title': obj.get('subreddit_name_prefixed', sub_name),
                                    'public_description': obj.get('selftext', '')[:500] if 'selftext' in obj else obj.get('public_description', ''),
                                    'subscribers': obj.get('subreddit_subscribers', 0),
                                    'over18': obj.get('over_18', False)
                                }
                            else:
                                # Update subscriber count if we find a later record in the same file
                                subreddits[sub_name]['subscribers'] = max(subreddits[sub_name]['subscribers'], obj.get('subreddit_subscribers', 0))
                                
                        except json.JSONDecodeError:
                            continue
                            
    except Exception as e:
        log.error(f"Error in {input_path}: {e}")
        return {}

    log.info(f"Finished file: {os.path.basename(input_path)}. Found {len(subreddits)} subreddits.")
    return subreddits

def run_multiprocess_processor(input_folder, output_file="data/raw/subreddits_merged.csv", max_workers=None):
    """
    Main entry point for high-performance processing.
    """
    if not os.path.exists(input_folder):
        log.error(f"Input folder {input_folder} not found.")
        return

    # Find all .zst files
    files = [os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.endswith('.zst')]
    if not files:
        log.warning(f"No .zst files found in {input_folder}")
        return

    log.info(f"Found {len(files)} files to process using {max_workers or 'all'} CPU cores.")
    
    # Bundle arguments for map
    work_items = [(f, "data/raw") for f in files]
    
    # Execute in parallel
    with multiprocessing.Pool(processes=max_workers) as pool:
        results = pool.map(process_single_file, work_items)
    
    # Merge all results
    log.info("Merging processed results...")
    final_subreddits = {}
    for sub_map in results:
        for name, meta in sub_map.items():
            if name not in final_subreddits:
                final_subreddits[name] = meta
            else:
                # Merge logic: Take the highest subscriber count and longest description
                final_subreddits[name]['subscribers'] = max(final_subreddits[name]['subscribers'], meta['subscribers'])
                if len(meta['public_description']) > len(final_subreddits[name]['public_description']):
                    final_subreddits[name]['public_description'] = meta['public_description']

    # Save to CSV
    df = pd.DataFrame(list(final_subreddits.values()))
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    log.info(f"💾 Successfully saved {len(df)} total unique subreddits to {output_file}")

if __name__ == "__main__":
    # Example usage: Change 'dump_folder' to your downloaded files folder
    DUMP_FOLDER = "reddit_dumps" 
    
    # Create logs directory if it doesn't exist
    if not os.path.exists("logs"): os.makedirs("logs")
    
    if os.path.exists(DUMP_FOLDER):
        run_multiprocess_processor(DUMP_FOLDER)
    else:
        log.info(f"No folder '{DUMP_FOLDER}' found. Put your .zst files there to process.")
