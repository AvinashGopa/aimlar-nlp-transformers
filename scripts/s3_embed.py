"""Case studies (s3): precompute the bge-base-en-v1.5 embeddings that the CS2/CS3 notebooks and the web page reuse.

    python scripts/s3_embed.py

Writes (float16, L2-normalised rows, CLS pooling, exactly as in the CS2 notebook):
  data/s3_abstract_emb_bge.npy   960 x 768   title + ". " + abstract of every row of data/agri_abstracts.csv
  data/s3_query_emb_bge.npy        3 x 768   the three CS2 search queries (with bge's query instruction)
and copies both into docs/data/ (common/sitebuild.py syncs only text files, so the browser cells would not find them).
The CS2 notebook recomputes the embeddings in a HEAVY cell and CHECKS that they agree with these files.
"""
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CS2_QUERIES = [
    "ragi for diabetic patients",
    "diseases and insect pests that reduce millet yields",
    "smartphone apps that diagnose crop diseases from leaf photos",
]


def embed(texts, tok, model, max_length=512, batch=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            cls = model(**enc).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(cls, dim=-1).numpy())
    return np.vstack(out)


def main():
    torch.manual_seed(42)
    papers = pd.read_csv(ROOT / "data" / "agri_abstracts.csv")
    texts = (papers["title"].fillna("") + ". " + papers["abstract"].fillna("")).tolist()
    tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
    model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").eval()
    t0 = time.time()
    emb = embed(texts, tok, model)
    qemb = embed([QUERY_INSTRUCTION + q for q in CS2_QUERIES], tok, model, max_length=64)
    print(f"embedded {len(texts)} abstracts in {time.time() - t0:.0f} s")
    for name, arr in (("s3_abstract_emb_bge.npy", emb), ("s3_query_emb_bge.npy", qemb)):
        np.save(ROOT / "data" / name, arr.astype(np.float16))
        (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / "data" / name, ROOT / "docs" / "data" / name)
        print(name, arr.shape, f"{(ROOT / 'data' / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
