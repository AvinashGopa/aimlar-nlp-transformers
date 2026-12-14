"""Rebuild the Avyagraha graphics of the NLP course into docs/assets/ga/ (16:9, 4800 x 2700).
Needs matplotlib and playwright (Chrome). Every number comes from results/*_keys.json (arrays for two heat maps from
docs/assets/*_data.js); each script asserts that its plotted data agree with the quoted keys, and render() warns
("!! OVERFLOW") if content does not fit the canvas. The case-study graphic is built only when its three keys files exist."""
import runpy, pathlib
here = pathlib.Path(__file__).resolve().parent
results = here.parents[1] / "results"
scripts = ["ga_story.py", "ga_session1.py", "ga_session2.py", "roadmap.py"]
if all((results / f"s3_nb{i}_keys.json").exists() for i in (1, 2, 3)):
    scripts.append("ga_cases.py")
else:
    print("skipping ga_cases.py: results/s3_nb1..3_keys.json not all present yet")
for s in scripts:
    runpy.run_path(str(here / s), run_name="__main__")
