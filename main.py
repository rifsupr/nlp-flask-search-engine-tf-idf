# =========================================
# FLASK SEARCH ENGINE (TF-IDF + INVERTED INDEX)
# =========================================

from flask import Flask, render_template, request
import pandas as pd
import re
import json
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

DATA_PATH = "datasets/dataset.csv"
INDEX_PATH = "index_data"

# =========================
# PREPROCESSING
# =========================
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# =========================
# BUILD INVERTED INDEX
# =========================
def build_inverted_index(docs):
    inverted_index = {}

    for doc_id, text in enumerate(docs):
        words = set(text.split())
        for word in words:
            if word not in inverted_index:
                inverted_index[word] = []
            inverted_index[word].append(doc_id)

    return inverted_index

# =========================
# BUILD INDEX
# =========================
def build_index():
    print("Building index...")

    df = pd.read_csv(DATA_PATH)

    # gunakan title + content jika ada
    if "title" in df.columns and "content" in df.columns:
        df["text"] = df["title"].fillna('') + " " + df["content"].fillna('')
    elif "title" in df.columns and "description" in df.columns:
        df["text"] = df["title"].fillna('') + " " + df["description"].fillna('')
    else:
        # Jika kolom spesifik tidak ada, gunakan kolom teks pertama yang tersedia (bukan id)
        text_cols = df.select_dtypes(include=['object']).columns
        if len(text_cols) > 0:
            df["text"] = df[text_cols[0]].astype(str)
        else:
            df["text"] = df.iloc[:, 1].astype(str) 

    docs = df["text"].astype(str).tolist()
    docs_clean = [preprocess(d) for d in docs]

    # TF-IDF
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs_clean)

    # Inverted Index
    inverted_index = build_inverted_index(docs_clean)

    # simpan
    os.makedirs(INDEX_PATH, exist_ok=True)

    with open(f"{INDEX_PATH}/inverted_index.json", "w") as f:
        json.dump(inverted_index, f)

    with open(f"{INDEX_PATH}/tfidf_matrix.pkl", "wb") as f:
        pickle.dump(tfidf_matrix, f)

    with open(f"{INDEX_PATH}/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open(f"{INDEX_PATH}/documents.pkl", "wb") as f:
        pickle.dump(docs, f)

    print("Index built!")

# =========================
# LOAD INDEX
# =========================
def load_index():
    with open(f"{INDEX_PATH}/inverted_index.json") as f:
        inverted_index = json.load(f)

    with open(f"{INDEX_PATH}/tfidf_matrix.pkl", "rb") as f:
        tfidf_matrix = pickle.load(f)

    with open(f"{INDEX_PATH}/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open(f"{INDEX_PATH}/documents.pkl", "rb") as f:
        docs = pickle.load(f)

    return inverted_index, tfidf_matrix, vectorizer, docs

# =========================
# SEARCH FUNCTION
# =========================
def search(query, top_k=5):
    inverted_index, tfidf_matrix, vectorizer, docs = load_index()

    query_clean = preprocess(query)

    # vector query
    query_vec = vectorizer.transform([query_clean])

    # cosine similarity
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # ranking
    ranked_indices = scores.argsort()[::-1][:top_k]

    results = [(docs[i], scores[i]) for i in ranked_indices if scores[i] > 0]

    return results

# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET", "POST"])
def index():
    results = []

    if request.method == "POST":
        query = request.form["query"]
        results = search(query)

    return render_template("index.html", results=results)

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    if not os.path.exists(f"{INDEX_PATH}/tfidf_matrix.pkl"):
        build_index()

    app.run(debug=True)