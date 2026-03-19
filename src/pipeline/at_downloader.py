import requests
import urllib.request as urllib_request

# Fix 403 Forbidden by injecting a User-Agent globally
def patched_get(url, *args, **kwargs):
    headers = kwargs.get('headers', {})
    headers['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    kwargs['headers'] = headers
    return original_get(url, *args, **kwargs)

original_get = requests.get
requests.get = patched_get

# Some libraries use urllib.request internally
class UserAgentOpener(urllib_request.OpenerDirector):
    def open(self, fullurl, data=None, timeout=None):
        if isinstance(fullurl, str):
            fullurl = urllib_request.Request(fullurl, headers={'User-Agent': 'Mozilla/5.0'})
        return super().open(fullurl, data, timeout)

urllib_request.install_opener(urllib_request.build_opener(urllib_request.HTTPHandler))
# Simple global override for urllib
opener = urllib_request.build_opener()
opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
urllib_request.install_opener(opener)

import academictorrents as at
import os
import sys

def download_reddit_metadata_dump():
    """
    Automated downloader using Academic Torrents.
    This fetches the massive Reddit Metadata dataset (info hash: 3d426c47c767d40f82c7ef0f47c3acacedd2bf44)
    """
    print("--- 📥 Starting P2P Download of Reddit Archives (via Academic Torrents) ---")
    info_hash = "3d426c47c767d40f82c7ef0f47c3acacedd2bf44"
    
    try:
        # This will download the dataset to a default directory (~/.academictorrents) 
        # or return the path if already present.
        path = at.get(info_hash)
        print(f"--- ✅ Download Complete / Verified: {path} ---")
        return path
    except Exception as e:
        print(f"--- ⚠️ Error downloading from Academic Torrents: {e} ---")
        print("Note: This requires an active internet connection and may take significant time.")
        return None

if __name__ == "__main__":
    download_reddit_metadata_dump()
