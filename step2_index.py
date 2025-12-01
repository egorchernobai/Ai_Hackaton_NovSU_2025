import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

TXT_DIR = "extracted_texts"
OUT_DIR = "step2_index"
MODEL_DIR = "models/sbert_local"
CHUNK = 120
OVERLAP = 30

os.makedirs(OUT_DIR, exist_ok=True)

def split_text(text, max_words=CHUNK, overlap=OVERLAP):
    words = text.split()
    chunks = []
    n = len(words)
    if n == 0:
        return []
    start = 0
    while start < n:
        end = min(start + max_words, n)
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap if (end - overlap) > start else end
    return chunks

def page_from_text(chunk_text):
    # Обнаруживаем номер страницы, если есть [Страница n], для метаданных
    import re
    m = re.search(r"\[Страница (\d+)", chunk_text)
    if m:
        return int(m.group(1))
    return None

def main():
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_DIR)
    embeddings = []
    metas = []

    txt_files = sorted(f for f in os.listdir(TXT_DIR) if f.endswith(".txt"))
    for fname in txt_files:
        path = os.path.join(TXT_DIR, fname)
        print(f"Processing {fname}...")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        chunks = split_text(text)
        if not chunks:
            print(f"[WARN] File {fname} produced no chunks!")
            continue

        for i, c in enumerate(chunks):
            emb = model.encode([c], convert_to_numpy=True, show_progress_bar=False)[0]
            metas.append({
                "doc": fname,
                "chunk_id": i,
                "page": page_from_text(c),
                "text": c
            })
            embeddings.append(emb)

    if not embeddings:
        raise RuntimeError("ERROR: No embeddings created. Check your input files.")

    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, os.path.join(OUT_DIR, "faiss_index.idx"))

    with open(os.path.join(OUT_DIR, "meta.jsonl"), "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print("✓ Index built successfully")

if __name__ == "__main__":
    main()