"""Session 1: data for the Part C explorers and the theory tables (docs/assets/s1_data.js, results/s1_data.json).

    python scripts/s1_make_data.py        (also run automatically when scripts/s1_page.py is imported by sitebuild)

Everything is computed here from the course data with scikit-learn, or read from results/s1_nb1_keys.json (written
when the notebook is executed: python common/nbbuild.py s1). Nothing is typed in by hand.
"""
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
TINY_DOCS = ["finger millet blast reduces grain yield",
             "blast resistant finger millet variety",
             "drip irrigation improves grain yield",
             "soil moisture guides drip irrigation"]
KANNADA_MSG = "ರಾಗಿಗೆ ಯಾವ ಗೊಬ್ಬರ ಹಾಕಬೇಕು?"


def tiny_tables():
    """Binary, count, tf (count / words) and TF-IDF (scikit-learn defaults) for the four worked-example sentences."""
    cv = CountVectorizer().fit(TINY_DOCS)
    terms = list(cv.get_feature_names_out())
    counts = cv.transform(TINY_DOCS).toarray()
    tv = TfidfVectorizer().fit(TINY_DOCS)
    assert list(tv.get_feature_names_out()) == terms
    tfidf = tv.transform(TINY_DOCS).toarray()
    binary = CountVectorizer(binary=True).fit_transform(TINY_DOCS).toarray()
    tf = counts / counts.sum(axis=1, keepdims=True)
    df = (counts > 0).sum(axis=0)
    raw = counts * tv.idf_
    return {"docs": TINY_DOCS, "terms": terms, "count": counts.tolist(), "binary": binary.tolist(),
            "tf": np.round(tf, 10).tolist(), "tfidf": np.round(tfidf, 12).tolist(), "df": df.tolist(),
            "idf": np.round(tv.idf_, 12).tolist(), "raw": np.round(raw, 6).tolist(),
            "norm": np.round(np.sqrt((raw ** 2).sum(axis=1)), 6).tolist()}


def build():
    keys_file = ROOT / "results" / "s1_nb1_keys.json"
    keys = json.loads(keys_file.read_text()) if keys_file.exists() else {}
    q = pd.read_csv(ROOT / "data" / "farmer_queries.csv")
    out = {
        "k": {a: b for a, b in keys.items() if not a.endswith("_json")},
        "queries": q[["query", "label"]].values.tolist(),
        "stop": sorted(ENGLISH_STOP_WORDS),
        "tiny": tiny_tables(),
        "kannada": {"nfc": KANNADA_MSG, "nfd": unicodedata.normalize("NFD", KANNADA_MSG)},
    }
    for name in ("topterms", "trend", "ladder", "cov", "nmf", "zipf"):
        if f"{name}_json" in keys:
            out[name] = json.loads(keys[f"{name}_json"])
    # example messages for the cleaning-ladder explorer (real rows of the file, plus teaching sentences)
    pick = lambda pat: q.loc[q["query"].str.contains(pat, regex=False), "query"].iloc[0]  # noqa: E731
    out["samples"] = [pick("19:19:19 price"), pick("eshtu haakabeku"), pick("top dressing"), pick("PM-KISAN hana"),
                      "This ragi variety is not resistant to blast.", "No infestation of stem borer was seen.",
                      KANNADA_MSG, "Ragi, RAGI and ragi: three spellings, one crop?"]
    js = "window.S1_DATA = " + json.dumps(out, ensure_ascii=False).replace("</", "<\\/") + ";\n"
    (ROOT / "docs" / "assets").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "assets" / "s1_data.js").write_text(js, encoding="utf-8")
    (ROOT / "results" / "s1_data.json").write_text(json.dumps({"tiny": out["tiny"]}, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    d = build()
    print(f"docs/assets/s1_data.js: {len(d['queries'])} messages, {len(d['stop'])} stop words, "
          f"{len(d['tiny']['terms'])} worked-example terms, explorer series: {[k for k in d if k in ('topterms', 'trend', 'ladder', 'cov', 'nmf', 'zipf')]}")
