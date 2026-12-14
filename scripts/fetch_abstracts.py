"""Fetch openly licensed (Creative Commons) agricultural research abstracts from OpenAlex (free API, no key).

    python scripts/fetch_abstracts.py     -> data/agri_abstracts.csv
Columns: topic, title, year, doi, journal, license, abstract.
Only works whose open-access copy carries a CC licence are kept, so the abstracts may be redistributed with attribution.
OpenAlex stores abstracts as an inverted index; we rebuild the text from it.
"""
import csv, json, pathlib, time, urllib.parse, urllib.request

TOPICS = {
    "crop disease": "crop disease detection",
    "soil health": "soil health",
    "irrigation": "irrigation water management crops",
    "pest management": "integrated pest management",
    "crop yield": "crop yield prediction",
    "millets": "finger millet OR pearl millet OR sorghum",
}
PER_TOPIC = 160
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "agri_abstracts.csv"


def rebuild(inv):
    pos = sorted((i, w) for w, idx in inv.items() for i in idx)
    return " ".join(w for _, w in pos)


rows, seen = [], set()
for topic, q in TOPICS.items():
    got, page = 0, 1
    while got < PER_TOPIC and page <= 10:
        params = {"search": q, "filter": "has_abstract:true,type:article,from_publication_date:2010-01-01,language:en,is_oa:true",
                  "per-page": 100, "page": page, "sort": "relevance_score:desc",
                  "select": "id,title,publication_year,doi,abstract_inverted_index,best_oa_location,primary_location"}
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "aimlar-nlp-course (teaching)"})
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.load(r)
        if not data["results"]:
            break
        for w in data["results"]:
            loc = w.get("best_oa_location") or {}
            lic = (loc.get("license") or "").lower()
            if not lic.startswith("cc-") or w["id"] in seen or not w.get("abstract_inverted_index") or not w.get("title"):
                continue
            ab = rebuild(w["abstract_inverted_index"]).strip()
            if ab.lower().startswith("abstract "):
                ab = ab[9:]
            if not 80 <= len(ab.split()) <= 450:
                continue
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            seen.add(w["id"]); got += 1
            rows.append({"topic": topic, "title": " ".join(w["title"].split()), "year": w["publication_year"],
                         "doi": w.get("doi") or "", "journal": src, "license": lic, "abstract": ab})
            if got >= PER_TOPIC:
                break
        page += 1
        time.sleep(0.4)
    print(f"{topic:16s} {got}")
with open(OUT, "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=["topic", "title", "year", "doi", "journal", "license", "abstract"])
    wr.writeheader(); wr.writerows(rows)
print("total", len(rows), "->", OUT)
