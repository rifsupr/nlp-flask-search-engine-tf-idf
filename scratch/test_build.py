import sys
import os

# Add current directory to path
sys.path.append('/Users/arif/Sites/python/native/Unpam/NLP/tugas/flask-search-engine')

from main import build_index, INDEX_PATH

try:
    build_index()
    print("Success! Index files created in:", INDEX_PATH)
    print("Files:", os.listdir(INDEX_PATH))
except Exception as e:
    print("Error during build_index:", e)
    import traceback
    traceback.print_exc()
