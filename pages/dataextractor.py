import streamlit as st
import requests
import os
import zipfile

st.set_page_config(page_title="Data Extractor", layout="wide")

st.title("Data Extractor")
st.markdown("Downloads the f1db CSV archive and extracts the files to the local data directory.")

DATA_DIR = "data"
ZIP_PATH = os.path.join(DATA_DIR, "f1db-csv.zip")
URL = "https://github.com/f1db/f1db/releases/download/v2026.11.0/f1db-csv.zip"

if st.button("Download and Extract Data"):
    os.makedirs(DATA_DIR, exist_ok=True)
    
    progress_text = st.empty()
    progress_bar = st.progress(0)
    
    with st.spinner("Downloading archive..."):
        response = requests.get(URL, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(ZIP_PATH, "wb") as f:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    progress = downloaded / total_size
                    progress_bar.progress(progress)
                    progress_text.text(f"Downloading: {progress:.1%}")
        
    progress_text.text("Extracting files...")
    
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)
        
    os.remove(ZIP_PATH)
    
    progress_bar.progress(1.0)
    progress_text.text("Download and extraction complete.")

if os.path.exists(DATA_DIR) and os.listdir(DATA_DIR):
    st.success("Data files ready.")
    files = os.listdir(DATA_DIR)
    st.write(f"Found {len(files)} files in the data directory.")
else:
    st.info("No data found. Click the button above to download.")