"""Landing page docs/index.html (built by: python common/sitebuild.py hub)."""
import html
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import COLAB, DOCS, PARTNER_LOGOS, ga_figure, page_shell  # noqa: E402

PAGES = [
    ("story", "story.html", "Start here", "The story: from a farmer's question to a Transformer",
     "How machines learned to read, told as a story in five eras, then the journey of one farmer's sentence through a real "
     "Transformer: tokens, embeddings, positions, attention, layers and outputs. Every station has three views: "
     "<b>in plain words</b>, <b>the maths</b> and <b>see it</b>."),
    ("s1", "textmining.html", "Session 1", "Text mining: teaching a computer to read by counting",
     "Cleaning, tokens, n-grams, bag of words, TF-IDF, cosine search, a farmer-query classifier with the data-leakage lesson, "
     "topics and trends in 960 research abstracts. All code runs in your browser."),
    ("s2", "transformers.html", "Session 2", "Transformers: how attention lets a model read in context",
     "Subword tokens, embeddings, positional encoding, queries, keys and values, multi-head attention, the Transformer block, "
     "BERT vs GPT vs encoder–decoder, decoding, fine-tuning, RLHF and RAG, with calculators you can play with."),
    ("s3", "cases.html", "Case studies", "Three case studies in Google Colab",
     "Farmer helpline triage (TF-IDF vs zero-shot vs embeddings vs fine-tuned DistilBERT), literature mining of 960 abstracts "
     "with semantic search and topic maps, and a retrieval-augmented assistant that answers only from the literature, with citations."),
]

PLAN = [
    ("14:00–14:15", "The story", "From a farmer's question to a Transformer: five eras of NLP", "story.html#story"),
    ("14:15–14:40", "Session 1 · Theory", "Cleaning, counting, TF-IDF, similarity, classification, topics", "textmining.html#theory"),
    ("14:40–15:15", "Session 1 · Practical", "Notebook: farmer queries and 960 abstracts, in the browser", "textmining.html#nbs1-1"),
    ("15:15–15:30", "Tea", "", ""),
    ("15:30–15:45", "The journey of a sentence", "One sentence through a real Transformer, station by station", "story.html#journey"),
    ("15:45–16:15", "Session 2 · Theory", "Attention maths, the block, model families, decoding, adaptation", "transformers.html#theory"),
    ("16:15–16:45", "Session 2 · Practical", "Notebook: attention from scratch, then real models", "transformers.html#nbs2-1"),
    ("16:45–17:20", "Case studies", "Helpline triage, literature mining, ask-the-literature (RAG)", "cases.html"),
    ("17:20–17:30", "Quiz", "Simple-to-medium questions with explanations", "quiz.html"),
]

GAS = [
    ("NLP_Transformers_Roadmap.png", "Course roadmap: from counting words to Transformers and retrieval, which method fits which agricultural task, and how to check it before trusting it."),
    ("GA_Story_Journey_of_a_Sentence.png", "The journey of one farmer's sentence through a Transformer."),
    ("GA_Session1_Text_Mining.png", "Session 1 · Text mining: cleaning, TF-IDF, search, classification and the leakage lesson."),
    ("GA_Session2_Transformers.png", "Session 2 · Transformers: attention, the block and the three model families."),
    ("GA_Case_Studies.png", "Case studies: helpline triage, literature mining and retrieval-augmented answers."),
]


def build():
    cards, rows = [], []
    for key, page, kicker, title, desc in PAGES:
        try:
            nbs = importlib.import_module(f"{key}_content").NOTEBOOKS
        except Exception:
            nbs = {}
        cards.append(f'''<div class="card"><div class="kicker" style="color:#C0632B">{kicker}</div><h3>{html.escape(title)}</h3>
<p>{desc}</p><p style="flex:0"><a class="btn" href="{page}">Open →</a></p>
<p style="flex:0;font-size:13px">{f"{len(nbs)} notebook{'s' if len(nbs) != 1 else ''} · Open in Colab" if nbs else "interactive page · no code needed"}</p></div>''')
        for k, s in nbs.items():
            rows.append(f'<tr><td>{kicker}</td><td>{html.escape(s["title"])}</td>'
                        f'<td><a href="{COLAB}{s["file"]}_STUDENT.ipynb" target="_blank" rel="noopener">participant</a> · '
                        f'<a href="{COLAB}{s["file"]}_INSTRUCTOR.ipynb" target="_blank" rel="noopener">with solutions</a></td></tr>')
    nq = 0
    for key in ("story", "s1", "s2", "s3"):
        f = ROOT / "results" / f"{key}_quiz.json"
        nq += len(json.loads(f.read_text())) if f.exists() else 0
    cards.append(f'''<div class="card"><div class="kicker" style="color:#C0632B">Close</div><h3>Quiz</h3>
<p>{nq} simple-to-medium multiple-choice questions on the story, both sessions and the case studies.
Each answer is marked at once and explained.</p><p style="flex:0"><a class="btn" href="quiz.html">Take the quiz →</a></p>
<p style="flex:0;font-size:13px">nothing is sent anywhere</p></div>''')
    cards.append('''<div class="card"><div class="kicker" style="color:#C0632B">Further reading</div><h3>Reading the books critically</h3>
<p>What the two course books explain well, what they get wrong or what has changed since they were written, and where this site
covers what they leave out.</p><p style="flex:0"><a class="btn" href="notes.html">Open the reading guide →</a></p>
<p style="flex:0;font-size:13px">for participants who read the books</p></div>''')
    plan = "".join(
        f'<tr><td style="white-space:nowrap"><b>{t}</b></td><td>{p}</td><td>{f"<a href={chr(34)}{link}{chr(34)}>{html.escape(d)}</a>" if link else d}</td></tr>'
        for t, p, d, link in PLAN)
    gas = [g for g in GAS if (DOCS / "assets" / "ga" / g[0]).exists()]
    ga_html = ""
    if gas:
        first, rest = gas[0], gas[1:]
        ga_html = (f'<section class="part" id="ga"><div class="part-head"><span class="tag">Graphics</span><h1>Graphical abstracts</h1></div>'
                   '<p>The whole course on one page, then one graphical abstract per part. Every number in them comes from the notebooks. '
                   'Click an image for the full-size PNG (4800 × 2700, 16:9, ready for slides or print).</p>'
                   + ga_figure(*first) + '<div class="ga-grid">' + "".join(ga_figure(*g, "ga-s") for g in rest) + "</div></section>")
    side = (f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha">'
            f'<b>NLP &amp; Transformers<br><span>AIMLAR · 15 Dec 2026</span></b></a>'
            '<a class="nbh" href="#top">Overview</a><a href="#paths">Three ways in</a><a href="#plan">The afternoon plan</a>'
            '<a href="#pages">Pages and quiz</a>' + ('<a href="#ga">Graphical abstracts</a>' if gas else "")
            + '<a href="#colab">All notebooks in Colab</a><a href="#how">How the pages work</a><a href="#data">About the data</a>'
            '<a href="#about">About Avyagraha</a><div class="grp">Pages</div>'
            + "".join(f'<a href="{p}">{k} · {html.escape(t.split(":")[0])}</a>' for _, p, k, t, _ in PAGES)
            + '<a href="quiz.html">📝 Quiz</a><a href="notes.html">Reading guide</a>'
            f'<div class="grp">More</div><a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></nav>')
    body = f'''<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div>
 <h1>{html.escape(S.TOPIC)}</h1></div>{PARTNER_LOGOS}</div>
 <p class="lead">A farmer types <i>"My ragi leaves show brown spots after rain. What should I spray?"</i> How can a computer sort that message,
 find similar ones, find the right research paper, answer it honestly and translate the answer into Kannada? This afternoon follows that
 question from simple word counting to the Transformer models behind today's AI assistants, with real agricultural text, interactive
 visuals, notebooks that run in your browser or in Google Colab, three case studies and a quiz.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
 <div class="cta"><a class="btn" href="story.html">Start with the story</a><a class="btn" href="textmining.html">Session 1 · Text mining</a>
 <a class="btn" href="transformers.html">Session 2 · Transformers</a><a class="btn ghost" href="cases.html">Case studies</a>
 <a class="btn ghost" href="quiz.html">📝 Quiz</a></div>
</div></header>
<div class="wrap">
<section class="part" id="paths"><div class="part-head"><span class="tag">Start</span><h1>Three ways in</h1></div>
<p>The same ideas are offered three ways. Pick the one that suits you; you can switch at any time.</p>
<table class="plain wide"><thead><tr><th>If you are…</th><th>Start with</th><th>Then</th></tr></thead><tbody>
<tr><td><b>New to the subject</b>: you want the idea, not the formulas</td><td><a href="story.html">The story</a>, reading the <i>In plain words</i> view at each station</td><td>The plain-language sections and interpretation boxes of Session 1 and 2; the case-study stories and their decisions</td></tr>
<tr><td><b>Technical</b>: statistics, programming or modelling background</td><td><a href="transformers.html#theory">Session 2 theory</a> and <i>The maths</i> view of each story station</td><td>The notebooks (attention from scratch in NumPy, then real models) and the three Colab case studies</td></tr>
<tr><td><b>Visual</b>: you understand best by seeing and playing</td><td><a href="story.html#journey">The journey of a sentence</a>, using the <i>See it</i> view</td><td>The interactive flowcharts and the explorers at the end of each session page; the graphical abstracts below</td></tr>
</tbody></table></section>
<section class="part" id="plan"><div class="part-head"><span class="tag">Plan</span><h1>The afternoon plan · Tuesday 15 December 2026</h1></div>
<table class="plain wide"><thead><tr><th>Time</th><th>Part</th><th>Contents</th></tr></thead><tbody>{plan}</tbody></table>
<div class="box key"><div class="box-title">The thread that runs through the afternoon</div>
Every part asks the same question of the same kind of text: <b>what is this message or paper about, what is similar to it, and what
should we tell the farmer?</b> Session 1 answers it by counting words, which is fast, transparent and a strong baseline. Session 2 answers
it with Transformers, which read words in context. The case studies put both to work and check them honestly before they are trusted.</div></section>
<section class="part" id="pages"><div class="part-head"><span class="tag">Pages</span><h1>Pages and quiz</h1></div>
<div class="cards">{"".join(cards)}</div></section>
{ga_html}
<section class="part" id="colab"><div class="part-head"><span class="tag">Colab</span><h1>All notebooks in Google Colab</h1></div>
<table class="plain wide"><thead><tr><th>Part</th><th>Notebook</th><th>Open in Colab</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>The participant copy has the exercises blank; the copy with solutions has them filled in and all outputs saved. The notebooks read
their data from this course's GitHub repository, so nothing needs uploading. Cells that use Transformer models download them from
Hugging Face the first time they run (a few hundred MB each); a free Colab T4 GPU runtime makes them faster but is not required.</p></section>
<section class="part" id="how"><div class="part-head"><span class="tag">Guide</span><h1>How the pages work</h1></div>
<div class="grid3">
<div class="box key"><div class="box-title">Theory with flowcharts</div>Each method is explained in plain words, then with its formula, then with an interactive flowchart: click a box to read about it, or press Next ▶ / Play to walk through it step by step.</div>
<div class="box stat"><div class="box-title">Run code in the browser</div>Press ▶ on a code cell and Python (pandas, NumPy, scikit-learn) runs inside your browser through Pyodide. Edit the code and run it again. Cells that need PyTorch and a downloaded model are marked <i>Runs in Colab</i>; their saved output is shown.</div>
<div class="box try"><div class="box-title">Or use Google Colab</div>Every notebook opens in Colab with one click: the participant copy with exercises, or the copy with solutions.</div>
</div></section>
<section class="part" id="data"><div class="part-head"><span class="tag">Data</span><h1>About the data</h1></div>
<table class="plain wide"><thead><tr><th>Data</th><th>What it is</th><th>Used in</th></tr></thead><tbody>
<tr><td><b>Agricultural research abstracts</b></td><td>960 real abstracts (160 for each of six searches: crop disease, soil health, irrigation, pest management, crop yield, millets; 2010–2026) from the OpenAlex catalogue of scholarly works. Only open-access articles published under a Creative Commons licence were taken, so the text may be shared; each row keeps its DOI, journal and licence. The topic is the search that found the paper, not an expert label.</td><td>Session 1, Session 2, case studies 2 and 3</td></tr>
<tr><td><b>Farmer queries</b></td><td>704 short helpline-style messages in seven classes (fertilizer, pest, disease, irrigation, weather, market, government scheme), about 15% Kannada–English code-mixed. <b>Synthetic</b>: written from phrasing templates for teaching, inspired by Kisan Call Centre query categories; no real farmer's message is included. The template number allows an honest test on unseen phrasings.</td><td>Session 1, case study 1</td></tr>
<tr><td><b>Pretrained models</b></td><td>DistilBERT (Sanh et al. 2019), distilgpt2, BAAI bge-base-en-v1.5, an NLI-tuned DistilBERT, Qwen2.5-0.5B-Instruct and NLLB-200 (600M), all downloaded from the Hugging Face Hub under their own licences.</td><td>Story, Session 2, case studies</td></tr>
</tbody></table></section>
<section class="part" id="about"><div class="part-head"><span class="tag">Avyagraha</span><h1>About Avyagraha</h1></div>
<div class="grid2"><div>
<p><strong>{S.FIRM}</strong> builds data-driven solutions for agriculture and research: AI/ML models, statistical analysis,
dashboards, decision-support systems and AI assistants, and runs hands-on training programmes for universities and research institutes.</p>
<p><a class="btn" href="{S.SITE}" target="_blank" rel="noopener">Visit www.aviqlabs.com</a></p></div>
<div class="box key"><div class="box-title">Contact</div><strong>{S.AUTHOR}</strong><br>{S.ROLE}<br>{S.FIRM}<br>
🌐 <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a><br>✉ avinashstat@aviqlabs.com</div></div>
</section>
</div>'''
    out = page_shell("NLP, Text Mining and Transformers for Agricultural Research · AIMLAR · Avyagraha",
                     "Natural language processing, text mining and Transformer models for agricultural research: a story-led course with interactive visuals, in-browser notebooks, Colab case studies and a quiz.",
                     side, body)
    (DOCS / "index.html").write_text(out, encoding="utf-8")
    print(f"docs/index.html written ({len(gas)} graphical abstracts)")
