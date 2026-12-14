"""Case studies (s3): write docs/assets/s3_data.js for the Part C explorers and the flowcharts.

    python scripts/s3_export.py          (also run automatically when common/sitebuild.py imports scripts/s3_page.py)

Reads results/s3_nb{1,2,3}_keys.json (written by common/nbbuild.py s3) and exports
  window.S3_DATA = {k1, k2, k3: the scalar keys of each notebook; cs1, cs2, cs3: the explorer data (x_cs* keys)}.
Also copies data/s3_*.npy into docs/data/ (common/sitebuild.py syncs only text files; the browser cells need them).
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_keys():
    out = {}
    for n in ("1", "2", "3"):
        f = ROOT / "results" / f"s3_nb{n}_keys.json"
        out[n] = json.loads(f.read_text()) if f.exists() else {}
    return out


def export():
    keys = load_keys()
    data = {}
    for n, k in keys.items():
        data[f"k{n}"] = {a: b for a, b in k.items() if not a.startswith("x_")}
        if f"x_cs{n}" in k:
            data[f"cs{n}"] = json.loads(k[f"x_cs{n}"])
    js = ("/* Case studies (s3): numbers and explorer data exported from the executed notebooks by scripts/s3_export.py. */\n"
          "window.S3_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + ";\n")
    (ROOT / "docs" / "assets").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "assets" / "s3_data.js").write_text(js, encoding="utf-8")
    (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "data").glob("s3_*.npy"):
        shutil.copy(f, ROOT / "docs" / "data" / f.name)
    return keys, len(js)


if __name__ == "__main__":
    _, n = export()
    print(f"docs/assets/s3_data.js: {n / 1e3:.0f} kB")
