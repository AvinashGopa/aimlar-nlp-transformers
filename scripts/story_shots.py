"""Extra screenshots of docs/story.html (every station, every lens; desktop 1440 and mobile 390) + live-tokenizer check.

    ~/Desktop/Agromet_AI_CBP_2026/.venv/bin/python scripts/story_shots.py [--port 8810] [--live]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "screenshots" / "story"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8810")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen([sys.executable, "-m", "http.server", a.port, "-d", str(ROOT / "docs")],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.2)
    errs = []
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(channel="chrome", headless=True)
            for label, vw, vh in [("desk", 1440, 900), ("mob", 390, 844)]:
                pg = b.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=1)
                pg.on("pageerror", lambda e: errs.append(str(e)))
                pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
                pg.goto(f"http://localhost:{a.port}/story.html", wait_until="networkidle")
                pg.wait_for_timeout(800)
                print(label, "selftest:", pg.evaluate("window.PAGE_SELFTEST()"),
                      "scrollWidth:", pg.evaluate("document.documentElement.scrollWidth"))
                if not a.only or a.only == "chap":
                    for i in range(1, 11):
                        pg.locator(f"#ch{i}").screenshot(path=str(OUT / f"{label}_ch{i:02d}.png"))
                lenses = ["plain", "maths", "see"] if label == "desk" else ["see", "plain"]
                for lens in lenses:
                    if a.only and a.only != lens:
                        continue
                    pg.click(f'[data-all-lens="{lens}"]')
                    pg.wait_for_timeout(200)
                    for st in range(1, 11):
                        loc = pg.locator(f"#st{st}")
                        loc.scroll_into_view_if_needed()
                        pg.wait_for_timeout(120)
                        loc.screenshot(path=str(OUT / f"{label}_st{st:02d}_{lens}.png"))
                if not a.only:
                    pg.click('[data-all-lens="plain"]')
                    pg.locator("#st4").scroll_into_view_if_needed()
                    pg.evaluate("window.scrollBy(0, 300)")
                    pg.wait_for_timeout(300)
                    pg.screenshot(path=str(OUT / f"{label}_stmap_view.png"))
                    pg.locator("#recap").screenshot(path=str(OUT / f"{label}_recap.png"))
                if a.live and label == "desk":
                    pg.click('[data-all-lens="see"]')
                    pg.fill("#live-tok-in", "Neck blast in paddy after cloudy weather")
                    pg.click("#live-tok-go")
                    pg.wait_for_function("window.__liveTok !== undefined", timeout=90000)
                    print("live tokenizer:", pg.evaluate("window.__liveTok"))
                    pg.locator("#st1").screenshot(path=str(OUT / "desk_live_tok.png"))
                pg.close()
            b.close()
    finally:
        srv.terminate()
    errs = [e for e in errs if "favicon" not in e]
    print("JS errors:", errs or "none")


if __name__ == "__main__":
    main()
