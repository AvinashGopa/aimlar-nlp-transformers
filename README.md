# Natural Language Processing, Text Mining and Transformer Models for Agricultural Research

ICAR Winter School **AIMLAR** (Applications of Artificial Intelligence & Machine Learning in Agricultural Research), Dept. of Agricultural Statistics, AM & CS, College of Agriculture, UAS, GKVK, Bengaluru. Tuesday 15 December 2026, 14:00–17:30.

**Dr. Avinash Gopa** · Founder, CEO & Research Scientist · **Avyagraha Research and Analytics LLP** · [www.aviqlabs.com](https://www.aviqlabs.com)

**Course website:** https://avinashgopa.github.io/aimlar-nlp-transformers/

A farmer types *"My ragi leaves show brown spots after rain. What should I spray?"* How can a computer sort that message, find similar ones, find the right research paper, answer it honestly and translate the answer into Kannada? The course follows that question from simple word counting to the Transformer models behind today's AI assistants.

## Pages

| Page | What it is |
|---|---|
| [index.html](https://avinashgopa.github.io/aimlar-nlp-transformers/) | Course home: plan, three ways in (plain words / maths / visual), graphical abstracts, all notebooks in Colab |
| [story.html](https://avinashgopa.github.io/aimlar-nlp-transformers/story.html) | The story of how machines learned to read, then the journey of one farmer's sentence through a real Transformer, with three views at every station |
| [textmining.html](https://avinashgopa.github.io/aimlar-nlp-transformers/textmining.html) | Session 1: cleaning, counting, TF-IDF, search, classification with the leakage lesson, topics and trends. The notebook runs in the browser |
| [transformers.html](https://avinashgopa.github.io/aimlar-nlp-transformers/transformers.html) | Session 2: tokens, embeddings, positions, attention, the Transformer block, model families, decoding, adaptation and limits |
| [cases.html](https://avinashgopa.github.io/aimlar-nlp-transformers/cases.html) | Three case studies in Google Colab: helpline query triage, literature mining, and retrieval-augmented answers with citations |
| [quiz.html](https://avinashgopa.github.io/aimlar-nlp-transformers/quiz.html) | Simple-to-medium multiple-choice quiz with explanations |
| [notes.html](https://avinashgopa.github.io/aimlar-nlp-transformers/notes.html) | Reading guide: a critical companion to the two course books |

## Notebooks (`notebooks/`)
Each notebook comes in two copies:
- `_STUDENT`: the exercises are blank.
- `_INSTRUCTOR`: the solutions and trainer notes are included and every cell has been executed.

All of them open in Google Colab from the website. Cells that need PyTorch and a Transformer model download the model from Hugging Face the first time they run. On the website, those cells show the output saved when the notebook was built.

## Data (`data/`)
- `agri_abstracts.csv`: 960 real abstracts, 160 for each of six searches, from 2010 to 2026. They come from [OpenAlex](https://openalex.org) and are restricted to open-access articles published under a Creative Commons licence. Each row keeps its DOI, journal and licence. The topic column is the search that found the paper, not an expert label. Script: `scripts/fetch_abstracts.py`.
- `farmer_queries.csv`: 704 **synthetic** helpline-style queries in 7 classes. They were written from phrasing templates for teaching and are inspired by Kisan Call Centre query categories; no real farmer's message is included. Script: `scripts/make_farmer_queries.py`.
- `farmer_queries_split.csv`: an honest train/test split in which whole phrasing templates are held out.

## Rebuild
```bash
PY=python   # an environment with torch, transformers, scikit-learn, nbconvert, mistune, pygments, playwright
$PY common/nbbuild.py s1 && $PY common/nbbuild.py s2 && $PY common/nbbuild.py s3     # execute notebooks, fill numbers
$PY scripts/story_precompute.py                                                    # real model outputs for the story page
$PY common/sitebuild.py story s1 s2 s3 hub quiz notes                              # write docs/
$PY scripts/graphics/make_all.py                                                    # 16:9 graphical abstracts
$PY common/test_page.py textmining.html --shots                                     # headless-browser test of a page
```
Every number quoted on the pages and in the graphics is read from the executed notebooks (`results/*keys.json`), not typed by hand.

## Credits and licences
- The course text, code and graphics are by Avyagraha Research and Analytics LLP.
- The abstracts remain under their articles' Creative Commons licences, which are listed per row.
- The models are used under their own licences on the Hugging Face Hub.
- Browser Python runs on [Pyodide](https://pyodide.org); charts use [Plotly](https://plotly.com/javascript/).
