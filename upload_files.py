import os
from dotenv import load_dotenv
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

load_dotenv()

TARGET_DIR = os.getenv('TARGET_DIR')

# Changed type hint from str to UploadedFile
def upload_any_files(uploaded_file: UploadedFile) -> str:
    os.makedirs(TARGET_DIR, exist_ok=True)
    destination_path = os.path.join(TARGET_DIR, uploaded_file.name)
    
    with open(destination_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return destination_path
