import requests
import pandas as pd
import os
import time
import sys

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))
from pipeline.refresh_engine import run_full_refresh

def enrich_data():
    """
    Experimental script to fetch data from public Reddit and Pushshift endpoints
    without needing a private PRAW API key initially.
    """
    print("--- 🚀 Initializing Data Enrichment ---")
    
    # 1. Get Top Subreddits from a public list
    # Use the public 'all/top' JSON endpoint
    url = "https://www.reddit.com/r/all/top/.json?t=all&limit=100"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
    
    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            print(f"--- ⚠️ Public API Error: {response.status_code}. Please add Reddit Credentials in .env to use fetch_real_data.py instead. ---")
            return

        data = response.json()
        posts = data['data']['children']
        
        subreddit_names = list(set([post['data']['subreddit'] for post in posts]))
        print(f"--- Found {len(subreddit_names)} unique subreddits from Top posts ---")

        enriched_rows = []
        for name in subreddit_names:
            try:
                # Fetch details for each
                s_url = f"https://www.reddit.com/r/{name}/about.json"
                sr = requests.get(s_url, headers=headers).json()['data']
                
                enriched_rows.append({
                    'display_name': sr.get('display_name'),
                    'title': sr.get('title'),
                    'public_description': sr.get('public_description') or sr.get('description', '')[:500],
                    'subscribers': sr.get('subscribers', 0),
                    'over18': sr.get('over18', False)
                })
                print(f"✅ Fetched metadata for r/{name}")
                time.sleep(1) # Be nice to the API
            except Exception as e:
                print(f"❌ Could not fetch metadata for r/{name}: {e}")

        if enriched_rows:
            df_new = pd.DataFrame(enriched_rows)
            # Filter out empty descriptions
            df_new = df_new[df_new['public_description'].str.strip() != ""]
            
            output_path = r"C:\Users\Vaibhav\Desktop\test\data\raw\subreddits_enriched.csv"
            df_new.to_csv(output_path, index=False)
            print(f"--- 💾 Saved {len(df_new)} subreddits to {output_path} ---")
            
            # 2. RUN FULL REFRESH (Train the model)
            print("--- 🧠 Re-Training AI Models with NEW data ---")
            run_full_refresh(output_path)
        else:
            print("--- ⚠️ No data collected. Check your internet connection. ---")

    except Exception as e:
        print(f"--- ⚠️ Error: {e} ---")

if __name__ == "__main__":
    enrich_data()
