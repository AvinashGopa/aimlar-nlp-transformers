"""The story page docs/story.html: "From a farmer's question to a Transformer".

    python common/sitebuild.py story        (calls build())

Every number in the text is read from results/story_keys.json (written by scripts/story_precompute.py).
Widgets: docs/assets/story_widgets.js (data: story_data.js); flowcharts: docs/assets/story_flows.js.
"""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import DOCS, flow_block, ga_figure, page_shell  # noqa: E402

META = {"key": "story", "page": "story.html", "title": "From a farmer's question to a Transformer",
        "short": "The story of how machines learned to read"}
GA = ("GA_Story_Journey_of_a_Sentence.png", "Graphical abstract: the journey of one farmer's sentence through a Transformer, with the real numbers and the honest failures. Click for the full-size PNG.")

K = {}
e = html.escape


def n(x):
    """Thousands separators for integers."""
    return f"{int(x):,}"


def f(x, d=3):
    return f"{float(x):.{d}f}"


def pct(x, d=1):
    return f"{float(x):.{d}f} %"


def tk(t, i=None, cls=""):
    extra = f"<small>{i}</small>" if i is not None else ""
    c = "tk" + (" unk" if t == "[UNK]" else "") + (" sp" if t in ("[CLS]", "[SEP]") else "") + (" " + cls if cls else "")
    return f'<span class="{c}">{e(t)}{extra}</span>'


# ------------------------------------------------------------------------------------------ illustrations (static SVG)
def svg_wrap(w, h, inner, cap):
    return (f'<figure class="ill"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{e(cap)}">{inner}</svg>'
            f'<figcaption>{cap}</figcaption></figure>')


def box(x, y, w, h, txt, fill="#fff", stroke="#0F1D26", sub=None, fs=14, bold=True, tc="#0F1D26", rx=6):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    ty = y + h / 2 + (fs * 0.35 if not sub else -2)
    s += f'<text x="{x + w / 2}" y="{ty}" text-anchor="middle" font-size="{fs}" font-weight="{600 if bold else 400}" fill="{tc}">{txt}</text>'
    if sub:
        s += f'<text x="{x + w / 2}" y="{ty + 16}" text-anchor="middle" font-size="12" fill="#5D6D75">{sub}</text>'
    return s


def arrow(x1, y1, x2, y2, col="#5D6D75", w=1.6, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}" marker-end="url(#ah)"{d}/>'


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#5D6D75"/></marker></defs>')


def fig_tasks():
    s = DEFS
    s += '<rect x="20" y="62" width="250" height="96" rx="12" fill="#F3F5EF" stroke="#0F1D26" stroke-width="1.5"/>'
    s += '<text x="36" y="86" font-size="12" fill="#5D6D75">Helpline message, Mandya district</text>'
    for i, line in enumerate(["My ragi leaves show brown", "spots after rain. What", "should I spray?"]):
        s += f'<text x="36" y="{110 + i * 18}" font-size="15" fill="#0F1D26">{line}</text>'
    tasks = [("Sort it", "disease? pest? market?"), ("Find similar messages", "has this been asked before?"),
             ("Find the right paper", f"among {n(K['n_abstracts'])} abstracts"), ("Answer it", "what to spray, how much"),
             ("Translate it", "into Kannada for the reply")]
    for i, (a, b) in enumerate(tasks):
        y = 8 + i * 42
        s += arrow(272, 110, 452, y + 18)
        s += box(456, y, 290, 36, a, "#fff", "#1F7A6E", None, 14)
        s += f'<text x="760" y="{y + 23}" font-size="12.5" fill="#5D6D75">{b}</text>'
    return svg_wrap(960, 218, s, "Figure 1. One message, five jobs a computer could help with. Each job uses a different kind of language model (Station 8).")


def fig_bytes():
    en = list("ragi".encode("utf-8"))
    kn_word = "ರಾಗಿ"
    kn = list(kn_word.encode("utf-8"))
    K["bytes_en"], K["bytes_kn"], K["n_chars_kn"] = en, kn, len(kn_word)
    s = '<text x="10" y="30" font-size="15" font-weight="600" fill="#0F1D26">ragi</text>'
    for i, b in enumerate(en):
        s += box(90 + i * 48, 10, 44, 30, str(b), "#E8F1F8", "#1F5C8B", None, 13, False)
    s += f'<text x="{90 + len(en) * 48 + 10}" y="30" font-size="12.5" fill="#5D6D75">{len(en)} numbers (1 per letter)</text>'
    s += f'<text x="10" y="80" font-size="17" font-weight="600" fill="#0F1D26">{kn_word}</text>'
    for i, b in enumerate(kn):
        s += box(90 + i * 48, 60, 44, 30, str(b), "#FBE9E4", "#C0632B", None, 13, False)
    s += f'<text x="90" y="118" font-size="12.5" fill="#5D6D75">{len(kn)} numbers for {len(kn_word)} Unicode characters (Kannada letters and vowel signs take 3 bytes each in UTF-8)</text>'
    return svg_wrap(760, 128, s, "Figure 2. What the computer actually receives: numbers (UTF-8 bytes). Nothing in these numbers says that ragi is a millet.")


def fig_rule():
    s = DEFS + box(260, 8, 240, 52, "IF message contains 'spot'", "#FFF4D6", "#D4A017", "THEN label = disease", 14)
    s += box(10, 110, 300, 40, "brown spots on ragi leaves after rain", "#fff", "#5D6D75", None, 13, False)
    s += box(450, 110, 300, 40, "today's spot price of ragi in Mandya?", "#fff", "#5D6D75", None, 13, False)
    s += arrow(160, 108, 300, 62) + arrow(600, 108, 460, 62)
    s += '<text x="160" y="176" text-anchor="middle" font-size="13.5" font-weight="600" fill="#1F7A6E">disease: right</text>'
    s += '<text x="600" y="176" text-anchor="middle" font-size="13.5" font-weight="600" fill="#B03A2E">disease: wrong (it is a market question)</text>'
    return svg_wrap(760, 186, s, "Figure 3. A hand-written rule works on the message it was written for and fails on the next one. The same word can mean two things.")


def fig_leaf():
    rows = K["leaf_next"]
    mx = rows[0][1]
    s = f'<text x="10" y="18" font-size="13" fill="#5D6D75">Words that follow “leaf” in the {n(K["n_abstracts"])} abstracts (counts; “leaf” occurs {n(K["leaf_count"])} times, followed by {n(K["leaf_next_types"])} different words)</text>'
    for i, (w, c) in enumerate(rows):
        y = 32 + i * 26
        s += f'<text x="110" y="{y + 15}" text-anchor="end" font-size="13.5" fill="#0F1D26">leaf {e(w)}</text>'
        s += f'<rect x="118" y="{y + 3}" width="{max(2, 520 * c / mx):.1f}" height="17" fill="#1F5C8B"/>'
        s += f'<text x="{124 + 520 * c / mx:.1f}" y="{y + 16}" font-size="12.5" fill="#0F1D26">{c}</text>'
    return svg_wrap(760, 32 + len(rows) * 26 + 6, s, "Figure 4. Counting, the 1990s way: the next word after “leaf” in our real abstracts. "
                    f"The bigram “ragi leaves” occurs {K['bigram_ragi_leaves']} times and “brown spots” {K['bigram_brown_spots']} times, so a pure count model would give our farmer's phrase zero probability.")


def fig_window():
    words = K["sentence_lower"].replace(".", " .").replace("?", " ?").split()
    c = words.index("spots")
    s = ""
    x = 10
    for i, w in enumerate(words):
        wd = 12 + 9.2 * len(w)
        fill = "#C0632B" if i == c else ("#E8F1F8" if abs(i - c) <= 2 else "#fff")
        tc = "#fff" if i == c else "#0F1D26"
        s += box(x, 20, wd, 32, e(w), fill, "#1F5C8B" if abs(i - c) <= 2 else "#DDE3D6", None, 14, i == c, tc)
        if i == c:
            cx = x + wd / 2
        x += wd + 6
    s += f'<text x="{cx}" y="78" text-anchor="middle" font-size="13" fill="#5D6D75">the centre word “spots” is predicted from its neighbours (window ±2), or the other way round</text>'
    nb = ", ".join(f"{w} ({v:.2f})" for w, v in K["static_neighbours"]["blast"][:6])
    s += '<text x="10" y="112" font-size="13" fill="#0F1D26">Nearest neighbours of “blast” in DistilBERT\'s input table (cosine):</text>'
    s += f'<text x="10" y="132" font-size="13" fill="#0F1D26">{e(nb)}</text>'
    s += '<text x="10" y="154" font-size="13" fill="#B03A2E">All about explosions: a single vector per word cannot also hold the rice-disease sense.</text>'
    return svg_wrap(max(760, int(x) + 10), 164, s, "Figure 5. Meaning from neighbours: a word's vector is learned from the words around it. One vector per word is the weakness.")


def fig_bottleneck():
    s = DEFS
    words = ["my", "ragi", "leaves", "show", "brown", "spots", "…"]
    for i, w in enumerate(words):
        x = 10 + i * 78
        s += box(x, 120, 70, 28, w, "#fff", "#DDE3D6", None, 13, False)
        s += box(x + 5, 60, 60, 36, "h" + (str(i + 1) if w != "…" else "n"), "#EEF5E4", "#5B8C1A", None, 13)
        s += arrow(x + 35, 118, x + 35, 98)
        if i:
            s += arrow(x - 13, 78, x + 3, 78)
    s += '<circle cx="610" cy="78" r="26" fill="#C0632B"/><text x="610" y="83" text-anchor="middle" font-size="13" fill="#fff" font-weight="600">one</text>'
    s += arrow(562, 78, 582, 78)
    s += '<text x="610" y="128" text-anchor="middle" font-size="12.5" fill="#B03A2E">the whole sentence</text><text x="610" y="144" text-anchor="middle" font-size="12.5" fill="#B03A2E">squeezed into one vector</text>'
    for i in range(3):
        x = 710 + i * 75
        s += box(x, 60, 62, 36, "out " + str(i + 1), "#F1ECF8", "#6A4C93", None, 12.5)
        s += arrow(638 if i == 0 else x - 13, 78, x - 2, 78)
    s += '<text x="816" y="128" text-anchor="middle" font-size="12.5" fill="#5D6D75">the reply is written</text><text x="816" y="144" text-anchor="middle" font-size="12.5" fill="#5D6D75">from that one vector only</text>'
    s += '<text x="10" y="24" font-size="13" fill="#5D6D75">Reading in order (RNN / LSTM): one word at a time, each step updates a memory vector h</text>'
    return svg_wrap(940, 156, s, "Figure 6. The bottleneck of 2014-style encoder–decoders: however long the sentence, everything must pass through one fixed-size vector. Long sentences suffer most.")


def fig_spotlight():
    s = DEFS
    words = ["my", "ragi", "leaves", "show", "brown", "spots", "after", "rain"]
    wts = [0.03, 0.30, 0.14, 0.03, 0.08, 0.32, 0.04, 0.06]   # illustrative only (stated in the caption)
    for i, w in enumerate(words):
        x = 20 + i * 90
        s += box(x, 130, 80, 30, w, "#fff", "#5D6D75", None, 13.5, False)
        s += (f'<path d="M430,40 C430,90 {x + 40},80 {x + 40},128" fill="none" stroke="#C0632B" '
              f'stroke-width="{0.8 + 14 * wts[i]:.1f}" opacity="{0.3 + 0.7 * wts[i] / 0.32:.2f}"/>')
    s += box(330, 6, 200, 34, "writing: “ರಾಗಿ” (ragi)", "#F1ECF8", "#6A4C93", None, 13.5)
    s += '<text x="760" y="60" text-anchor="end" font-size="12.5" fill="#5D6D75">thicker line = more attention</text>'
    return svg_wrap(760, 170, s, "Figure 7. Attention as a spotlight: while writing each output word, the model looks back at every input word with a different weight. "
                    "(Illustration with made-up weights; the real DistilBERT weights are in Station 4.)")


def fig_families():
    s = DEFS

    def arcs(words, target, y0, col):
        out = ""
        tx = 10 + target * 92 + 46
        for i, w in enumerate(words):
            if i == target:
                continue
            x = 10 + i * 92 + 46
            h = 8 + abs(x - tx) * 0.05
            out += (f'<path d="M{x},{y0} C{x},{y0 - h} {tx + (6 if x > tx else -6)},{y0 - h} {tx + (6 if x > tx else -6)},{y0 - 1}" '
                    f'fill="none" stroke="{col}" stroke-width="1.3" marker-end="url(#ah)"/>')
        return out
    s += '<text x="10" y="18" font-size="13.5" font-weight="600" fill="#1F7A6E">BERT (encoder): fill the blank, looking both ways</text>'
    words = ["my", "ragi", "leaves", "show", "brown", "[MASK]", "after", "rain"]
    s += arcs(words, 5, 62, "#1F7A6E")
    for i, w in enumerate(words):
        s += box(10 + i * 92, 64, 84, 30, w, "#E7F4F1" if w == "[MASK]" else "#fff", "#1F7A6E" if w == "[MASK]" else "#DDE3D6", None, 13, w == "[MASK]")
    s += '<text x="10" y="130" font-size="13.5" font-weight="600" fill="#6A4C93">GPT (decoder): guess the next token, looking only to the left</text>'
    words2 = ["to", "control", "leaf", "spot", "…", "farmers", "should", "?"]
    s += arcs(words2, 7, 174, "#6A4C93")
    for i, w in enumerate(words2):
        s += box(10 + i * 92, 176, 84, 30, w, "#F1ECF8" if w == "?" else "#fff", "#6A4C93" if w == "?" else "#DDE3D6", None, 13, w == "?")
    return svg_wrap(760, 214, s, "Figure 8. The two families of 2018. Same Transformer blocks, different training game: masked word (BERT) or next token (GPT).")


def fig_blast():
    c = K["ctx"]["blast"]
    s = ""
    for i, (lab, sent, col) in enumerate([("A", c["base"], "#1F7A6E"), ("B", c["same"], "#1F7A6E"), ("C", c["other"], "#C0632B")]):
        y = 26 + i * 32
        parts = sent.split("blast")
        s += f'<text x="10" y="{y}" font-size="14" fill="#0F1D26"><tspan font-weight="700">{lab}</tspan>   {e(parts[0])}<tspan font-weight="700" fill="{col}">blast</tspan>{e(parts[1])}</text>'
    s += (f'<text x="10" y="128" font-size="13" fill="#5D6D75">Same lookup vector for every “blast” at the input; after 6 layers of DistilBERT: '
          f'cos(A, B) = {c["same_cos"][-1]:.3f}, cos(A, C) = {c["other_cos"][-1]:.3f}</text>')
    return svg_wrap(760, 140, s, "Figure 9. Context changes the vector. The full layer-by-layer result is in Station 7.")


# ------------------------------------------------------------------------------------------ Part 1: the story
def eras():
  return [
    ("1950s–80s", "Rules and dictionaries",
     "People wrote the knowledge by hand: dictionaries and IF–THEN rules. The 1954 Georgetown–IBM demonstration translated a few dozen hand-picked "
     "Russian sentences into English with a small dictionary and a handful of rules; ELIZA (Weizenbaum, 1966) chatted by matching patterns.",
     "Exact keyword look-ups; narrow, well-controlled tasks.",
     "Anything the rule-writer did not foresee: spelling variants, new crops, code-mixed Kannada–English, a word with two meanings.",
     "A rule “spot → disease” labels our message correctly, and also labels “spot price of ragi” as a disease (Figure 3)."),
    ("1990s–2000s", "Counting words",
     "Learn from data instead of rules: count words (bag of words), weight them (TF-IDF; inverse document frequency, Spärck Jones 1972), "
     "count short word sequences (n-grams), and train statistical classifiers and statistical translation models.",
     "Spam filters, search engines, document classification. Still a strong, cheap baseline today (Session 1).",
     "Word order is ignored; “ragi” and “finger millet” are unrelated columns; most word pairs are never seen (sparsity).",
     f"In our {n(K['n_abstracts'])} abstracts the document–word table is {pct(K['dtm_zero_pct'], 2)} zeros, and {pct(K['bigram_once_pct'])} of distinct word pairs occur only once."),
    ("2003–2014", "Meaning from neighbours",
     "“You shall know a word by the company it keeps” (Firth, 1957). Neural language models (Bengio et al., 2003) and word2vec (Mikolov et al., 2013) "
     "learn a dense vector for each word from the words around it.",
     "Similar words get similar vectors, so a model trained on “rice” transfers a little to “paddy”.",
     "One vector per word, whatever the context: “blast” the rice disease and “blast” the explosion share one vector. Unseen words get no vector.",
     "“spots” and “lesions” would be close, but the vector for “blast” is the same in every message."),
    ("1997 · 2014", "Reading in order",
     "Recurrent networks read one word at a time and carry a memory vector; the LSTM (Hochreiter & Schmidhuber, 1997) keeps it longer. "
     "Encoder–decoders (Sutskever, Vinyals & Le, 2014) translate a sentence by squeezing it into one vector and unrolling it in the other language.",
     "Word order matters; the first neural machine translation systems.",
     "The bottleneck: the whole sentence in one fixed vector (Figure 6). Training is slow (word by word), and long sentences fade, because gradients shrink over long sequences.",
     "By the time the network reads “spray?”, its memory of “ragi” has been overwritten several times."),
    ("2015", "Attention",
     "Bahdanau, Cho & Bengio (2015): while writing each output word, the decoder looks back at <i>all</i> input words and takes a weighted mix of them. "
     "The weights are learned and sum to 1.",
     "Long sentences translate much better; the weights show which input words were used.",
     "Still built on a recurrent network, so training still goes one word at a time.",
     "While writing ರಾಗಿ the model can look straight back at “rag” and “##i” (Figure 7)."),
    ("2017", "The Transformer",
     "Vaswani et al. (2017), “Attention Is All You Need”: drop recurrence and use attention everywhere. Every word looks at every other word in one step, "
     "with several heads in parallel, plus position vectors for word order.",
     "Parallel training on GPUs, so far larger models and data; any two words are one step apart.",
     "Cost grows with the square of the length, so the input length is limited (512 tokens for BERT and DistilBERT).",
     f"All {K['db_n_tokens']} tokens of our message are processed at once, in every layer (Part 2)."),
    ("2018–2020", "BERT and GPT",
     "Pretrain once on a lot of text, then reuse. GPT (Radford et al., 2018) learns to predict the next token; BERT (Devlin et al., 2019) learns to fill in masked words "
     "from both sides. GPT-3 (Brown et al., 2020) showed that a large next-token model can do new tasks from a few examples in the prompt.",
     "Fine-tune a pretrained encoder with a few thousand labelled examples (classification, search); generate fluent text.",
     "A base model continues text; it does not follow instructions. Knowledge is frozen at training time.",
     f"DistilBERT (Sanh et al., 2019) guesses the masked word in “my ragi leaves show brown [MASK] after rain.”: its first guess is “{e(K['fillmask'][0]['top'][0][0])}”."),
    ("2022", "Instruction-tuned chat models",
     "InstructGPT (Ouyang et al., 2022): supervised fine-tuning on demonstrations, a reward model trained on human rankings, then reinforcement learning (PPO). "
     "ChatGPT followed in November 2022.",
     "Follows instructions in plain language; one model, many tasks.",
     "Fluent but can be wrong (hallucination); confident tone hides uncertainty.",
     "A chat model answers the farmer in full sentences: whether the advice is right is a separate question (recap)."),
    ("2023–2026", "Open weights, retrieval, reasoning, Indian languages",
     "Open-weight families (Llama, Qwen, Gemma, DeepSeek) that anyone can run and fine-tune; retrieval-augmented generation (Lewis et al., 2020) to answer from a trusted library; "
     "preference tuning without a reward model (DPO, Rafailov et al., 2023); reasoning models that write intermediate steps before answering; context windows of hundreds of thousands of tokens. "
     "For Indian languages: IndicBERT and IndicTrans2 (AI4Bharat), MuRIL (Google), NLLB-200 (Meta) and the Government of India's Bhashini platform.",
     "Small models on a laptop; answers that cite sources; translation between English and Kannada.",
     "Hallucination is reduced, not removed; Indian languages still have far less training text; farmers' data must be protected.",
     "Our message can be translated, matched with similar past questions and answered from bulletins, with an expert checking the reply."),
  ]


def timeline_html():
    btns = "".join(f'<button class="tl-era" type="button" role="tab"><span class="tl-yr">{y}</span><span class="tl-dot"></span>'
                   f'<span class="tl-nm">{e(nm)}</span></button>' for y, nm, *_ in eras())
    panels = "".join(
        f'<div class="tl-panel" hidden><h4>{e(nm)} <span>· {y}</span></h4><p><b>What changed.</b> {what}</p>'
        f'<table class="plain tl-t"><tr><th>Could do</th><td>{could}</td></tr><tr><th>Could not do</th><td>{couldnt}</td></tr>'
        f'<tr><th>Our farmer\'s message</th><td>{farmer}</td></tr></table></div>'
        for y, nm, what, could, couldnt, farmer in eras())
    return (f'<div id="timeline" class="tl"><div class="tl-line" role="tablist">{btns}</div>{panels}'
            f'<div class="tl-nav"><button class="btn ghost tl-prev" type="button">◀ Earlier</button>'
            f'<span class="tl-count"></span><button class="btn ghost tl-next" type="button">Later ▶</button></div></div>')


def chapter(no, cid, title, body):
    return f'<article class="chap" id="{cid}"><div class="chap-no">Chapter {no}</div><h2>{title}</h2>{body}</article>'


def part1():
    k = K
    ch = []
    ch.append(chapter(1, "ch1", "A message from Mandya", f'''
<p class="scene">It has rained for three days near Mandya. A ragi farmer walks his field in the morning and finds brown spots on the leaves.
He sends a message to the farm helpline: <b>“{e(k['sentence'])}”</b></p>
<p>At the other end, an extension scientist already has thousands of such messages this season, in English, in Kannada and in a mix of both.
Down the corridor, a researcher has {n(k['n_abstracts'])} journal abstracts on crop disease, pests, soil, irrigation, yield and millets, and no time to read them all.
What would it take for a computer to help them? At least five different jobs:</p>
{fig_tasks()}
<p>This page tells how machines learned to do these jobs in the chapters below, and then (Part 2) follows the farmer's sentence step by step through a
real Transformer model, DistilBERT, with the real numbers. At the end (Part 3) we see how real models did on his message: some jobs well, some badly.</p>'''))
    ch.append(chapter(2, "ch2", "Why reading is hard for a machine", f'''
<p>To a computer, the message is a row of numbers, one or more per character (Figure 2). Nothing in those numbers says that ragi is a crop, that brown spots
after rain suggest a disease, or that “spray” is a request for advice.</p>
{fig_bytes()}
<p>Language makes it harder in three ways that every extension worker knows:</p>
<ul><li><b>Many words, one meaning.</b> Ragi, finger millet and nachni are the same crop.</li>
<li><b>One word, many meanings.</b> “Spot” is a disease symptom on a leaf and a market price on the phone; “blast” is a rice disease and an explosion.</li>
<li><b>Mixed languages and spellings.</b> Messages look like “ragi roga control hege, wilt ide”: Kannada words written in Latin script, mixed with English
(this example is from our synthetic teaching set of {n(k['n_queries'])} farmer queries).</li></ul>
<p>The history of natural language processing (NLP) is the story of how machines got better at these three problems.</p>'''))
    ch.append(chapter(3, "ch3", "Seventy years in one line", f'''
<p>Click an era (or use the buttons) to see what changed, what it could and could not do, and what it would have done with our farmer's message.</p>
{timeline_html()}'''))
    ch.append(chapter(4, "ch4", "Rules: if it says “spot”, it is a disease", '''
<p>The first approach was to write the knowledge down. A programmer sits with a plant pathologist and writes rules: <i>if the message contains “spot”, “blight”
or “wilt”, it is a disease question</i>. It works on the message it was written for. Then a trader asks about the <b>spot price</b> of ragi (Figure 3).</p>
{}
<p>Rules are still useful for narrow, fixed jobs (pulling a phone number or a district name out of a message), but no one can write rules for every crop,
phrasing, spelling and language.</p>'''.format(fig_rule())))
    ch.append(chapter(5, "ch5", "Counting words", f'''
<p>From the 1990s, computers learned from examples instead. The simplest idea is to count. Turn every message into a row of word counts
(“bag of words”), give rare, informative words more weight (TF-IDF), and let a statistical classifier learn which counts go with which label.
To predict the next word, count what usually comes next: after “working from”, people mostly write “home”. In our abstracts, after “leaf” comes:</p>
{fig_leaf()}
<p>Counting has two blind spots. It ignores word order (“no infestation, but spots” and “spots, but no infestation” get the same counts), and most word
combinations are never seen: of the {n(k['n_bigram_types'])} different word pairs in our {n(k['n_tokens_abstracts'])} words of abstracts, {pct(k['bigram_once_pct'])} occur only once.
In the document–word table, each abstract uses about {f(k['dtm_avg_distinct'], 0)} of the {n(k['n_types_abstracts'])} distinct words: {pct(k['dtm_zero_pct'], 2)} of the cells are zero.
Session 1 shows that this simple approach is still a strong baseline.</p>'''))
    ch.append(chapter(6, "ch6", "Meaning from neighbours", f'''
<p>The linguist J.R. Firth wrote in 1957: <i>“You shall know a word by the company it keeps.”</i> Words that appear in similar company have similar meanings.
In 2013 word2vec (Mikolov et al.) turned this into a fast recipe: give each word a list of a few hundred numbers (a <b>vector</b>), and adjust the numbers so that
a word's vector predicts its neighbours. Words used alike end up with similar vectors.</p>
{fig_window()}
<p>This was a big step: a model that has seen “rice” also knows a little about “paddy”. But each word gets <b>one</b> vector, whatever the sentence. Our farmer's
“blast” would be indistinguishable from a quarry blast.</p>'''))
    ch.append(chapter(7, "ch7", "Reading in order, and the bottleneck", f'''
<p>Bags of words and word vectors ignore order. Recurrent neural networks (RNNs) read a sentence one word at a time and keep a running memory; the LSTM
(Hochreiter &amp; Schmidhuber, 1997) learned to keep that memory for longer. In 2014, encoder–decoder networks (Sutskever, Vinyals &amp; Le) used one RNN to
read a sentence and a second one to write its translation.</p>
{fig_bottleneck()}
<p>The catch: the first RNN must squeeze the entire sentence into <b>one</b> vector of fixed size, and the second must write the whole reply from it.
Short sentences survive; long ones lose detail. Training is also slow, because word 10 cannot be processed until word 9 is done, and the learning signal
weakens as it travels back over long sequences.</p>'''))
    ch.append(chapter(8, "ch8", "Attention: a spotlight that can reach any word", f'''
<p>In 2015 Bahdanau, Cho and Bengio removed the bottleneck. While writing each output word, the decoder may look back at <b>every</b> input word and decide how
much of each to use: a spotlight with adjustable brightness. The brightness values are learned, and they always add up to 1.</p>
{fig_spotlight()}
<p>Two years later, Vaswani and colleagues at Google asked: if attention is this useful, do we need the recurrent network at all? Their answer, the
<b>Transformer</b> (“Attention Is All You Need”, 2017), lets every word attend to every other word in a single step, in several “heads” at once, and adds a
position signal so that order is not lost. Because no word waits for the previous one, training runs in parallel on GPUs, and models could grow from millions
to billions of weights. Part 2 opens one up.</p>'''))
    ch.append(chapter(9, "ch9", "Two families, and then a conversation", f'''
<p>In 2018 two ideas built on the Transformer changed the field. Both <b>pretrain</b> a model once on a large amount of unlabelled text and then reuse it.
<b>GPT</b> (OpenAI) learns by guessing the next token from the left context only. <b>BERT</b> (Google) learns by filling in hidden words, using the context on both sides.</p>
{fig_families()}
<p>BERT-style encoders became the standard for classifying and searching text: fine-tune one on a few thousand labelled farmer messages and it sorts them.
GPT-style decoders kept growing; GPT-3 (2020) could do new tasks from a few examples in the prompt. In 2022, <b>instruction tuning</b> with human feedback
(InstructGPT, then ChatGPT) turned next-token predictors into assistants that follow plain-language requests.</p>
<p>Since 2023: open-weight models that anyone can download and run (Llama, Qwen, Gemma, DeepSeek); retrieval-augmented generation (RAG), which first finds
relevant documents and then answers from them; reasoning models that write out intermediate steps; and models and services for Indian languages
(IndicBERT, IndicTrans2, MuRIL, NLLB-200, Bhashini). The small models used on this page, all run on a laptop CPU, belong to this last era.</p>'''))
    c = K["ctx"]["blast"]
    ch.append(chapter(10, "ch10", "The word “blast”: why context matters", f'''
<p>Every rice farmer in Mandya knows blast: a fungal disease of the leaves, nodes and neck of the panicle. Every quarry worker knows a different blast.
A word vector from the 2013 era cannot tell them apart. A Transformer can start to, because each word's vector is rebuilt in every layer from the words around it:
the vector for “blast” after “rice” and before “disease” drifts away from the one after “the” and before “from the explosion”.</p>
{fig_blast()}
<p>The effect is real but modest in a small model: after six layers the two crop-disease uses are more similar to each other ({f(c['same_cos'][-1])})
than the disease use is to the explosion ({f(c['other_cos'][-1])}). These are <b>contextual embeddings</b>, and they are what the rest of this page is about.
Now let us follow the farmer's sentence through the machine.</p>'''))
    return f'''<section class="part" id="story"><div class="part-head"><span class="tag">Part 1</span><h1>The story: how machines learned to read</h1></div>
<p class="part-sub">About 15 minutes. Ten short chapters, from a helpline message to today's language models.</p>{"".join(ch)}</section>'''


# ------------------------------------------------------------------------------------------ Part 2: stations
STATIONS = [
    (1, "Characters → tokens", "Cut the text into pieces from a fixed vocabulary."),
    (2, "Tokens → vectors", "Each token ID picks a row of 768 numbers."),
    (3, "Adding word order", "A position signal is added to every vector."),
    (4, "Attention in a real model", "Every token gathers information from every other token."),
    (5, "Q, K, V by hand", "The attention arithmetic on 4 words × 3 numbers."),
    (6, "Heads, blocks and parameters", "Multi-head attention + feed-forward + residual + LayerNorm."),
    (7, "Six layers → contextual vectors", "The same word gets a different vector in a different sentence."),
    (8, "Outputs: three families", "Fill the blank, search by meaning, predict the next word."),
    (9, "How it learned", "Pretraining, loss, fine-tuning, alignment, retrieval."),
    (10, "Limits and responsible use", "What can go wrong before advice reaches a farmer."),
]


def station(no, plain, maths, see):
    _, title, summ = STATIONS[no - 1]
    return f'''<div class="station" id="st{no}" data-st="{no}" data-name="{e(title)}">
<div class="st-head"><span class="st-no">Station {no}</span><h2>{e(title)}</h2><p class="st-sum">{e(summ)}</p></div>
<div class="lens-tabs" role="tablist"><button type="button" class="on" data-lens="plain" aria-selected="true">In plain words</button>
<button type="button" data-lens="maths" aria-selected="false">The maths</button><button type="button" data-lens="see" aria-selected="false">See it</button></div>
<div class="lens" data-lens="plain">{plain}</div><div class="lens" data-lens="maths" hidden>{maths}</div><div class="lens" data-lens="see" hidden>{see}</div></div>'''


def misc(text):
    return f'<div class="box warn"><div class="box-title">Common misconception</div>{text}</div>'


def st1():
    k = K
    pieces = ", ".join(f"<b>{w}</b> → {' + '.join(e(p) for p in ps)}" for w, ps in k["word_pieces"].items() if len(ps) > 1)
    plain = f'''
<p>A model cannot store every word that could ever be written, so it keeps a fixed list of pieces: <b>{n(k['db_vocab'])}</b> for DistilBERT. Common words are
single pieces; rarer words are built from smaller pieces (sub-words). Our sentence is first lower-cased (DistilBERT is “uncased”), then cut into
<b>{k['db_n_tokens']}</b> tokens, including two special ones: <b>[CLS]</b> at the start and <b>[SEP]</b> at the end.</p>
<div class="tkrow big">{"".join(tk(t) for t in k['db_tokens'])}</div>
<p>“Ragi” is not in the list, so it becomes <b>rag</b> + <b>##i</b> (## means “glued to the previous piece”). The same happens to many farm words: {pieces}.
Nothing is lost: any English word can be spelled from pieces. But the model has to learn from context that “rag” + “##i” is a millet and not a cloth.</p>
<p>Kannada is a different story. DistilBERT's vocabulary was built from English text and holds only {len(k['db_kn_vocab'])} Kannada pieces
({", ".join(e(x) for x in k['db_kn_vocab'])}); its lower-casing step even strips some vowel signs (the sentence becomes “{e(k['kan_db_normalized'])}”).
No Kannada word can be spelled from those pieces, so our Kannada sentence “{e(k['kan_sentence'])}” ({e(k['kan_gloss'])}) becomes <b>{k['kan_db_n_unk']} × [UNK]</b> (unknown): every word is lost.
A multilingual tokenizer such as NLLB's (SentencePiece, {n(k['nllb_vocab'])} pieces, 200 languages) cuts the same sentence into {k['kan_nllb_n']} meaningful pieces.</p>
{misc("“A token is a word.” Not quite: a token is a piece from the model's vocabulary. Our " + str(k['n_words']) + "-word sentence is " + str(k['db_n_tokens']) + " DistilBERT tokens. Costs, speed and length limits of language models are counted in tokens, and Indian-language text usually needs more tokens per word than English.")}'''
    maths = f'''
<p>WordPiece (Schuster &amp; Nakajima, 2012) tokenisation for a word: take the longest piece from the vocabulary that matches the start of the word, then the longest
“##” piece that matches the rest, and so on; if nothing matches, emit [UNK].</p>
<div class="formula">text → (t<sub>1</sub>, …, t<sub>n</sub>) → (id<sub>1</sub>, …, id<sub>n</sub>), &nbsp; id<sub>i</sub> ∈ {{0, …, {n(k['db_vocab'] - 1)}}}, &nbsp; n = {k['db_n_tokens']}</div>
<table class="plain mono-t"><tr><th>token</th>{"".join(f"<td>{e(t)}</td>" for t in k['db_tokens'])}</tr>
<tr><th>ID</th>{"".join(f"<td>{i}</td>" for i in k['db_ids'])}</tr></table>
<p>[CLS] = {k['db_ids'][0]}, [SEP] = {k['db_ids'][-1]}, [UNK] = {k['kan_db_ids'][0]}. The model's input is this vector of {k['db_n_tokens']} integers.
The NLLB tokenizer (SentencePiece; Kudo &amp; Richardson, 2018) marks the start of a word with ▁ instead of marking continuations with ##; it needs
{k['en_nllb_n']} pieces for the English sentence.</p>'''
    views = [("db-en", "DistilBERT · English", k["db_tokens"], k["db_ids"]),
             ("nllb-en", "NLLB · English", k["en_nllb_tokens"], None),
             ("db-kn", "DistilBERT · Kannada", k["kan_db_tokens"], k["kan_db_ids"]),
             ("nllb-kn", "NLLB · Kannada", k["kan_nllb_tokens"], k["kan_nllb_ids"])]
    radios = "".join(f'<label><input type="radio" name="tokview" value="{v}"{" checked" if i == 0 else ""}> {lab}</label>' for i, (v, lab, *_ ) in enumerate(views))
    vhtml = "".join(f'<div class="tokview" data-view="{v}"><div class="tkrow big">{"".join(tk(t, ids[j] if ids else None) for j, t in enumerate(ts))}</div>'
                    f'<p class="small">{len(ts)} tokens' + (" (unknown pieces in red)" if "[UNK]" in ts else "") + '</p></div>' for v, lab, ts, ids in views)
    see = f'''
<p>Choose a tokenizer and a language. Numbers under the pieces are the token IDs (NLLB English IDs omitted).</p>
<div id="tok-views"><div class="controls">{radios}</div>{vhtml}</div>
<p class="small">English: “{e(k['sentence'])}” · Kannada: “{e(k['kan_sentence'])}” ({e(k['kan_gloss'])}). All outputs are real, from the tokenizers' own code.</p>
<div class="box try"><div class="box-title">Try your own sentence (live, needs internet)</div>
<div class="controls"><label class="grow"><input id="live-tok-in" type="text" placeholder="Neck blast in paddy after cloudy weather"></label>
<button class="btn" id="live-tok-go" type="button">Tokenize with DistilBERT</button></div><div id="live-tok-out" class="small"></div>
<p class="small">Uses transformers.js in your browser to load the same DistilBERT tokenizer. If you are offline, nothing breaks: the examples above are precomputed.</p></div>'''
    return station(1, plain, maths, see)


def st2():
    k = K
    cp = k["cos_pairs"]
    plain = f'''
<p>Each token ID is just a row number. DistilBERT keeps a table with <b>{n(k['E_shape'][0])}</b> rows (one per vocabulary piece) and <b>{k['E_shape'][1]}</b> columns.
Looking up the ID returns that row: a list of {k['d_model']} numbers, the token's starting vector. The table alone holds {n(k['params_word_emb'])} numbers,
{pct(k['params_word_emb_pct'])} of all {n(k['params_total'])} parameters of DistilBERT. Nobody wrote these numbers: they were learned in pretraining.</p>
<p>Words used in similar ways end up with similar rows. Measured by cosine similarity (1 = same direction): rice–paddy {f(cp['rice-paddy'])}, rice–maize {f(cp['rice-maize'])},
rice–wheat {f(cp['rice-wheat'])}, but rice–car only {f(cp['rice-car'])}. Some pairs surprise: rice–tractor {f(cp['rice-tractor'])} and leaf–cow {f(cp['leaf-cow'])}.
These are <b>static</b> input vectors: one per token, before any context.</p>
<p>The nearest vocabulary neighbours of “rice” are {", ".join(e(w) for w, _ in k['static_neighbours']['rice'][:5])}, but also odd ones such as
“{e(k['static_neighbours']['rice'][6][0])}”. For “blast” they are {", ".join(e(w) for w, _ in k['static_neighbours']['blast'][:5])}: the explosion sense only.</p>
{misc("“Each of the 768 numbers means something, like ‘is a crop’.” Individual dimensions are not labelled and usually have no single meaning; only directions and distances between vectors carry meaning.")}'''
    maths = f'''
<div class="formula">x<sub>i</sub> = E[id<sub>i</sub>], &nbsp; E ∈ ℝ<sup>{n(k['E_shape'][0])} × {k['E_shape'][1]}</sup> &nbsp;⇒&nbsp; X = [x<sub>1</sub>; …; x<sub>{k['db_n_tokens']}</sub>] ∈ ℝ<sup>{k['db_n_tokens']} × {k['d_model']}</sup></div>
<p>A lookup is the same as multiplying a one-hot row vector (a 1 in column id, zeros elsewhere) by E, but it is computed as an index, not a multiplication.</p>
<div class="formula">cos(a, b) = a·b / (‖a‖ ‖b‖) &nbsp; ∈ [−1, 1]</div>
<p>In the strip on the “See it” tab the first 32 of the 768 values range from {f(k['strip_min'])} to {f(k['strip_max'])}. The input to the first layer is
x<sub>i</sub> + p<sub>i</sub> (position vector, Station 3), followed by LayerNorm and dropout.</p>'''
    see = '''
<h4>The first 32 of 768 numbers for each token of the sentence</h4>
<div id="emb-strip" class="sw"></div>
<p class="small">Same token, same row, in every sentence. Hover a cell for its value.</p>
<h4>Cosine similarity between static input vectors (single-token words)</h4>
<div id="emb-cos" class="sw sw-sq"></div>
<p class="small">Darker = more similar. Words in the same “field” tend to be closer, but these vectors are noisy, and a word's meaning in a sentence is built later, in the layers.</p>'''
    return station(2, plain, maths, see)


def st3():
    k = K
    plain = f'''
<p>Attention, the heart of the Transformer, treats its input as a set: “spray what should I” and “what should I spray” would look the same. So a
position signal is added to every token's vector before the first layer.</p>
<p>The 2017 paper used <b>clock hands</b>: for each position, a set of hands turning at different speeds. The fast hand tells neighbouring positions apart;
the slow hands tell the beginning of a long text from the end. Together, the angles of the hands identify each position, like the hour, minute and second hands of a clock.</p>
<p>DistilBERT and BERT do not use clocks: they <b>learn</b> one position vector per slot, {n(k['P_shape'][0])} of them, which is why they cannot read more than {k['max_pos']} tokens at once.
Most modern LLMs (Llama, Qwen) use <b>rotary positions</b> (RoPE; Su et al., 2021), which rotate the query and key vectors by an angle that depends on the position,
so that attention depends on how far apart two words are.</p>
{misc("“Sine is used for even positions and cosine for odd positions.” No: sine and cosine alternate over the <b>dimensions</b> of the vector (dimension pairs 2i and 2i+1), and every position gets both.")}'''
    maths = f'''
<div class="formula">PE(pos, 2i) = sin(pos / 10000<sup>2i/d</sup>), &nbsp; PE(pos, 2i+1) = cos(pos / 10000<sup>2i/d</sup>), &nbsp; i = 0, …, d/2 − 1</div>
<p>Each dimension pair (2i, 2i+1) is one hand of the clock, turning by 1/10000<sup>2i/d</sup> radians per position. Because a shift by k positions is a fixed rotation
of every hand, PE(pos + k) is a linear function of PE(pos): the model can learn relative positions.</p>
<div class="formula">input to layer 1: h<sub>i</sub><sup>(0)</sup> = LayerNorm(x<sub>i</sub> + p<sub>i</sub>), &nbsp; p<sub>i</sub> = P[i], &nbsp; P ∈ ℝ<sup>{k['P_shape'][0]} × {k['P_shape'][1]}</sup> (learned in DistilBERT)</div>
<p>The “See it” tab uses a toy d = 8 (four hands) so that every value can be read.</p>'''
    see = '''
<div class="controls"><label class="grow">position <input id="pe-pos" type="range" min="0" max="49" value="3"> <b id="pe-val"></b></label></div>
<div id="pe-clocks" class="sw"></div>
<div class="table-wrap"><table id="pe-table" class="plain mono-t"></table></div>
<h4>All 8 values for positions 0–49 (the box marks the chosen position)</h4>
<div id="pe-heat" class="sw"></div>
<p class="small">Hand 1 turns 1 radian per position (fast); hand 4 turns 0.001 radian per position (slow). Rust = positive, blue = negative.</p>'''
    return station(3, plain, maths, see)


def st4():
    k = K
    hk = k["head_kinds"]
    bp, bs, bn = k["head_best_prev"], k["head_best_sep"], k["head_best_next"]
    wl = k["wordlink_spray"]
    plain = f'''
<p>Picture the helpdesk at a Krishi Vigyan Kendra with a card file. A visitor arrives with a <b>question</b> (the query). Each card has a <b>title</b> (the key) and
<b>contents</b> (the value). The helper compares the question with every title, and instead of pulling out just one card, reads a little from every card:
more from the cards whose titles match well, less from the rest. The answer is a weighted mix of all the contents, with weights that add up to 1.</p>
<p>In self-attention, <b>every token is a visitor and every token is a card</b>. “spray” asks its question, compares it with the titles of all {k['db_n_tokens']} tokens
(including itself), and comes away with a new vector that mixes in information from the others. All tokens do this at the same time, in 12 heads (12 separate
card files with different titles), in each of 6 layers: {k['n_heads_total']} attention patterns for our one sentence.</p>
<p><b>What the {k['n_heads_total']} real heads do</b> (DistilBERT, our sentence; a head is labelled when more than half of its weight, averaged over the rows, goes to one target):
{hk.get('[SEP]', 0)} heads look mostly at <b>[SEP]</b>; {hk.get('punctuation', 0)} mostly at the punctuation (. and ?); {hk.get('previous word', 0)} at the <b>previous</b> token;
{hk.get('next word', 0)} at the <b>next</b> token; {hk.get('itself', 0)} at the token itself; and {hk.get('spread out', 0)} are spread out with no single target above one half.
The clearest next-token head is layer {bn['layer']} head {bn['head']} ({f(bn['next'], 2)} of its weight on the next token); the strongest [SEP] head is layer {bs['layer']} head {bs['head']} ({f(bs['sep'], 2)}).</p>
<p>Looking at [SEP] often seems to be a “no-op”: a place to park attention when a head has nothing useful to do (Clark et al., 2019 found the same in BERT).
The strongest link from “spray” to another word is to “{e(wl['to'])}” (layer {wl['layer']}, head {wl['head']}, weight {f(wl['weight'], 2)}). Do not read too much into single heads:
attention weights show where information flows, not why the model decides anything (Jain &amp; Wallace, 2019).</p>'''
    maths = f'''
<div class="formula">Attention(Q, K, V) = softmax( Q Kᵀ / √d<sub>k</sub> ) V</div>
<p>Shapes in DistilBERT for our sentence (n = {k['db_n_tokens']} tokens, d = {k['d_model']}, h = {k['n_heads']} heads, d<sub>k</sub> = d/h = {k['d_head']}):</p>
<table class="plain"><tr><th>H (input to the layer)</th><td>{k['db_n_tokens']} × {k['d_model']}</td></tr>
<tr><th>W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub> per head</th><td>{k['d_model']} × {k['d_head']}</td></tr>
<tr><th>Q, K, V per head</th><td>{k['db_n_tokens']} × {k['d_head']}</td></tr>
<tr><th>scores Q Kᵀ and weights A</th><td>{k['db_n_tokens']} × {k['db_n_tokens']} (every token against every token)</td></tr>
<tr><th>output A V per head</th><td>{k['db_n_tokens']} × {k['d_head']}; 12 heads concatenated → {k['db_n_tokens']} × {k['d_model']}</td></tr></table>
<p>Each row of A is a softmax, so it is positive and sums to 1. In the saved weights (6 × 12 × {k['db_n_tokens']} × {k['db_n_tokens']}) the largest deviation of a row sum from 1 is
{k['att_rowsum_maxdev']:.1e}, rounding error only.</p>
<p>Why divide by √d<sub>k</sub>? If the entries of q and k are independent with mean 0 and variance 1, the dot product q·k has variance d<sub>k</sub>. Without scaling,
scores of size ±{k['d_head'] ** 0.5:.0f} or more push the softmax to put almost all weight on one token, and learning stalls.</p>'''
    presets = (f'<button class="btn ghost sm" type="button" data-att-preset="{bn["layer"]},{bn["head"]}">next-token head (L{bn["layer"]} H{bn["head"]})</button>'
               f'<button class="btn ghost sm" type="button" data-att-preset="{bp["layer"]},{bp["head"]}">previous-token head (L{bp["layer"]} H{bp["head"]})</button>'
               f'<button class="btn ghost sm" type="button" data-att-preset="{bs["layer"]},{bs["head"]}">[SEP] head (L{bs["layer"]} H{bs["head"]})</button>'
               + ("" if (wl["layer"], wl["head"]) in {(bn["layer"], bn["head"]), (bp["layer"], bp["head"]), (bs["layer"], bs["head"])} else
                  f'<button class="btn ghost sm" type="button" data-att-preset="{wl["layer"]},{wl["head"]}">spray → {e(wl["to"])} (L{wl["layer"]} H{wl["head"]})</button>'))
    see = f'''
<div class="controls"><label>Layer <select id="att-layer"></select></label><label>Head <select id="att-head"></select></label></div>
<div class="controls presets">Jump to: {presets}</div>
<h4>Where does each token look? (rows = the token asking; columns = the tokens it looks at; darker = more weight)</h4>
<div id="att-heat" class="sw sw-sq" data-default="{bn['layer']},{bn['head']}"></div>
<h4>Click a word to see where it looks</h4>
<div id="att-arcs" class="sw"></div>
<p id="att-info" class="note"></p>
<p class="small">Real weights from distilbert-base-uncased for our sentence, all 6 layers × 12 heads. Click a heatmap row or a word below the arcs to change the word.</p>'''
    return station(4, plain, maths, see)


def st5():
    k = K
    t = k["toy"]
    plain = f'''
<p>The real model works with 768 numbers per token, too many to follow by eye. Here is exactly the same arithmetic with 4 words (<i>rain, delayed, paddy, sowing</i>)
and 3 numbers per word, so that you can check every step with a pencil. Move the slider on the “See it” tab.</p>
<ol><li>Each word becomes a query, a key and a value (three small matrix multiplications).</li>
<li>Every query is compared with every key (a dot product): a 4 × 4 table of scores.</li>
<li>The scores are divided by √3 = {f(t['sqrt3'])}.</li>
<li>Softmax turns each row into weights that sum to 1. For “rain”: {", ".join(f(v) for v in t['A_row0'])}.</li>
<li>Each word's new vector is the weighted mix of the value rows: for “rain” ({", ".join(f(v) for v in t['Z_row0'])}).</li></ol>
{misc("“Softmax turns one score into a probability.” Softmax works on a whole row: it compares the scores of one query against <b>all</b> keys, so changing one score changes every weight in that row.")}'''
    maths = f'''
<div class="formula">Q = X W<sub>Q</sub>, &nbsp; K = X W<sub>K</sub>, &nbsp; V = X W<sub>V</sub> &nbsp; (X: 4 × 3, W: 3 × 3)</div>
<div class="formula">S = Q Kᵀ (4 × 4), &nbsp; A<sub>ij</sub> = exp(S<sub>ij</sub>/√3) / Σ<sub>m</sub> exp(S<sub>im</sub>/√3), &nbsp; Z = A V (4 × 3)</div>
<p>Check one number: the score of “rain” against “paddy” is q<sub>rain</sub> · k<sub>paddy</sub> = {t['S_rain_paddy']:.0f}; divided by √3 it is {f(t['Ss_rain_paddy'])}.
The row sums of A are {", ".join(f(v) for v in t['rowsums'])}. In DistilBERT the same steps run with X of size {k['db_n_tokens']} × 768 and W of size 768 × 64, 12 times per layer.</p>'''
    dots = "".join(f'<button type="button" class="toy-dot">{lab}</button>' for lab in ["X, W", "Q K V", "Q Kᵀ", "÷ √3", "softmax", "× V"])
    see = f'''
<div id="toy-steps"><div class="controls"><label class="grow">step <input id="toy-step" type="range" min="0" max="5" value="0"></label></div>
<div class="toy-dots">{dots}</div><p id="toy-cap" class="note"></p><div id="toy-body" class="toy-body"></div></div>
<p class="small">All numbers computed by scripts/story_precompute.py (NumPy); the highlighted cells are the ones described in the caption.</p>'''
    return station(5, plain, maths, see)


def st6():
    k = K
    d = k["d_model"]
    plain = f'''
<p>One attention pattern can only capture one kind of relation. So each layer runs <b>{k['n_heads']} heads</b> side by side, each with its own query, key and value
matrices working in a smaller space of {k['d_head']} numbers; one head may track the next word, another the verb, another nothing useful. Their outputs are
joined back to {d} numbers and mixed by one more matrix.</p>
<p>Attention lets tokens exchange information; then each token is processed on its own by a small two-layer <b>feed-forward network</b>
({d} → {k['d_ff']} → {d}), where much of the model's stored knowledge seems to live. Around both parts are two helpers:
a <b>residual connection</b> (add the input back to the output, from ResNet: He et al., 2016), so that a layer only has to learn a correction, and
<b>LayerNorm</b> (Ba et al., 2016), which rescales each token's vector to keep the numbers in a stable range.</p>
<p>Counting the weights of one DistilBERT layer: attention {n(k['params_layer_attn'])}, feed-forward {n(k['params_layer_ffn'])}, LayerNorms {n(k['params_layer_ln'])};
total <b>{n(k['params_layer'])}</b>. The rule of thumb 12d² gives {n(k['params_12d2'])}, only {f(k['params_layer_vs_12d2_pct'], 2)} % less (the difference is the biases and LayerNorm).
Six layers hold {n(k['params_all_layers'])} weights, the embedding tables {n(k['params_embeddings'])}; the whole model {n(k['params_total'])} (about {k['params_total'] / 1e6:.1f} million).</p>
{misc("“Each head sees only part of the sentence.” Every head sees all the tokens; it works on a smaller <b>projection</b> of each token's vector (" + str(k['d_head']) + " of " + str(d) + " numbers).")}'''
    maths = f'''
<div class="formula">head<sub>j</sub> = Attention(H W<sub>Q</sub><sup>j</sup>, H W<sub>K</sub><sup>j</sup>, H W<sub>V</sub><sup>j</sup>), &nbsp; MHA(H) = [head<sub>1</sub>; …; head<sub>{k['n_heads']}</sub>] W<sub>O</sub></div>
<div class="formula">H′ = LayerNorm(H + MHA(H)), &nbsp; H″ = LayerNorm(H′ + FFN(H′)), &nbsp; FFN(x) = GELU(x W<sub>1</sub> + b<sub>1</sub>) W<sub>2</sub> + b<sub>2</sub></div>
<table class="plain"><thead><tr><th>part</th><th>formula</th><th>count (d = {d})</th><th>DistilBERT (real)</th></tr></thead>
<tr><td>attention: W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>, W<sub>O</sub> + biases</td><td>4d² + 4d</td><td>{n(k['params_4d2'])} + {n(4 * d)}</td><td>{n(k['params_layer_attn'])}</td></tr>
<tr><td>feed-forward: W<sub>1</sub> (d × 4d), W<sub>2</sub> (4d × d) + biases</td><td>8d² + 5d</td><td>{n(k['params_8d2'])} + {n(5 * d)}</td><td>{n(k['params_layer_ffn'])}</td></tr>
<tr><td>two LayerNorms (scale + shift)</td><td>4d</td><td>{n(4 * d)}</td><td>{n(k['params_layer_ln'])}</td></tr>
<tr><th>one layer</th><th>≈ 12d²</th><th>{n(k['params_12d2'])}</th><th>{n(k['params_layer'])}</th></tr></table>
<p>DistilBERT, like the 2017 paper, is <b>post-norm</b> (LayerNorm after adding the residual). Most modern LLMs are <b>pre-norm</b>, x + Sublayer(LN(x)), often with RMSNorm and SwiGLU,
because it trains more stably in deep stacks.</p>'''
    parts = {
        "mha": ("Multi-head attention", f"{k['n_heads']} heads × ({d} → {k['d_head']}) for Q, K and V, concatenated and mixed by W<sub>O</sub>. Real parameter count in one layer: <b>{n(k['params_layer_attn'])}</b>."),
        "add1": ("Add &amp; LayerNorm", f"Residual: the layer's input is added to the attention output; LayerNorm then rescales each token's {d} numbers. Parameters: {n(2 * d)}."),
        "ffn": ("Feed-forward network", f"{d} → {k['d_ff']} (GELU) → {d}, applied to each token separately. Real parameter count: <b>{n(k['params_layer_ffn'])}</b>, two thirds of the layer."),
        "add2": ("Add &amp; LayerNorm", f"Second residual + LayerNorm. Parameters: {n(2 * d)}."),
        "stack": ("× 6 layers", f"The block repeats {k['n_layers']} times with different weights: {n(k['params_all_layers'])} parameters in all six."),
        "emb": ("Embeddings", f"Word table {n(k['params_word_emb'])} + position table {n(k['params_pos_emb'])} + LayerNorm = {n(k['params_embeddings'])} parameters."),
    }
    hidden = "".join(f'<div id="part-{p}" hidden><b>{t}</b>: {txt}</div>' for p, (t, txt) in parts.items())

    def g(p, x, y, w, h, label, fill):
        return (f'<g class="blk" data-part="{p}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="#0F1D26" stroke-width="1.5"/>'
                f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" text-anchor="middle" font-size="14" font-weight="600" fill="#0F1D26">{label}</text></g>')
    svgb = (f'<svg viewBox="0 0 520 430" class="sw-svg">{DEFS}'
            '<rect x="90" y="40" width="340" height="300" rx="10" fill="#F7F8F4" stroke="#5D6D75" stroke-dasharray="6 4"/>'
            + g("stack", 440, 170, 70, 40, "× 6", "#fff")
            + g("add2", 130, 60, 260, 40, "Add &amp; LayerNorm", "#FFF4D6")
            + g("ffn", 130, 120, 260, 46, f"Feed-forward {d}→{k['d_ff']}→{d}", "#EEF5E4")
            + g("add1", 130, 196, 260, 40, "Add &amp; LayerNorm", "#FFF4D6")
            + g("mha", 130, 256, 260, 50, f"Multi-head attention ({k['n_heads']} heads)", "#E8F1F8")
            + g("emb", 130, 370, 260, 44, "Embeddings + positions", "#F1ECF8")
            + arrow(260, 368, 260, 310) + arrow(260, 254, 260, 238) + arrow(260, 194, 260, 168) + arrow(260, 118, 260, 102) + arrow(260, 58, 260, 14)
            + '<path d="M118,345 L104,345 L104,216 L126,216" fill="none" stroke="#C0632B" stroke-width="1.6" marker-end="url(#ah)"/>'
            + '<path d="M118,186 L104,186 L104,80 L126,80" fill="none" stroke="#C0632B" stroke-width="1.6" marker-end="url(#ah)"/>'
            + '<text x="98" y="290" text-anchor="end" font-size="11.5" fill="#C0632B">residual</text>'
            + '<text x="270" y="12" font-size="12" fill="#5D6D75">to the next layer</text></svg>')
    tot = k["params_total"]
    seg = [("word embeddings", k["params_word_emb"], "#6A4C93"), ("positions + LN", k["params_embeddings"] - k["params_word_emb"], "#C0632B")]
    for i in range(k["n_layers"]):
        seg += [(f"layer {i + 1} attention", k["params_layer_attn"], "#1F5C8B"), (f"layer {i + 1} feed-forward", k["params_layer_ffn"] + k["params_layer_ln"], "#1F7A6E")]
    x, bars = 0, ""
    for lab, v, col in seg:
        w = 900 * v / tot
        bars += f'<rect x="{x:.2f}" y="0" width="{max(w - 0.6, 0.6):.2f}" height="34" fill="{col}"><title>{lab}: {n(v)}</title></rect>'
        x += w
    bar = (f'<svg viewBox="0 0 900 60" class="sw-svg">{bars}<text x="0" y="52" font-size="12.5" fill="#5D6D75">purple: word table ({pct(k["params_word_emb_pct"])}) · '
           f'blue: attention · teal: feed-forward + LayerNorm, for each of the 6 layers · total {n(tot)}</text></svg>')
    see = f'''
<div class="grid-blk"><div id="block-svg" class="sw">{svgb}</div><div><p class="small">Click a part of the block.</p><div id="block-panel" class="note"></div>{hidden}</div></div>
<h4>Where DistilBERT's {tot / 1e6:.1f} million parameters are</h4><div class="sw">{bar}</div>'''
    return station(6, plain, maths, see)


def st7():
    k = K
    c, p = k["ctx"]["blast"], k["ctx"]["plant"]
    gaps = [round(a - b, 3) for a, b in zip(c["same_cos"][1:], c["other_cos"][1:])]
    always = all(g > 0 for g in gaps)
    gmax = max(gaps)
    lmax = gaps.index(gmax) + 1
    pg = [round(a - b, 3) for a, b in zip(p["same_cos"][1:], p["other_cos"][1:])]
    plain = f'''
<p>After each layer, every token's vector has absorbed a little of its neighbours. After six layers, “spray” in our sentence is no longer the dictionary “spray”:
it is “spray, asked about, after brown spots on ragi leaves”. These are <b>contextual vectors</b>, one per token, and they are what the outputs in Station 8 use.</p>
<p>We can measure this. We took the word “blast” in three sentences: <b>A</b> “{e(c['base'])}”, <b>B</b> “{e(c['same'])}” (same sense) and <b>C</b> “{e(c['other'])}” (explosion),
and compared the vector of “blast” in A with the one in B and in C, layer by layer.</p>
<ul><li>At the input (layer 0) all three are identical ({f(c['same_cos'][0])}): the same table row, at the same position in the three sentences.</li>
<li>In {"every" if always else "not every"} layer from 1 to 6 the disease uses stay closer to each other than to the explosion; the gap is largest at layer {lmax} ({f(gmax)}).</li>
<li>After layer 6: same sense {f(c['same_cos'][-1])}, other sense {f(c['other_cos'][-1])}.</li></ul>
<p>For “plant” (a ragi plant, a tomato plant, a sugar processing plant) the gap after layer 6 is {f(pg[-1])}. Honest reading: context clearly moves the vectors, and in the right
direction, but a small 6-layer model does not separate the senses cleanly; similarity also falls for <i>all</i> pairs in the last layer. Three sentences are an illustration, not a test.</p>'''
    maths = f'''
<div class="formula">H<sup>(0)</sup> = LayerNorm(X + P), &nbsp; H<sup>(l)</sup> = Block<sub>l</sub>(H<sup>(l−1)</sup>), &nbsp; l = 1, …, {k['n_layers']}, &nbsp; H<sup>(l)</sup> ∈ ℝ<sup>n × {k['d_model']}</sup></div>
<p>The shape never changes (n × {k['d_model']} in, n × {k['d_model']} out), which is why blocks can be stacked. The contextual vector of token i is the row h<sub>i</sub><sup>({k['n_layers']})</sup>; the plot uses
cos(h<sub>blast, A</sub><sup>(l)</sup>, h<sub>blast, B</sub><sup>(l)</sup>) for each layer l (hidden states from <code>output_hidden_states=True</code>).</p>
<table class="plain mono-t"><tr><th>layer</th>{"".join(f"<td>{i}</td>" for i in range(7))}</tr>
<tr><th>blast A–B</th>{"".join(f"<td>{v:.3f}</td>" for v in c['same_cos'])}</tr><tr><th>blast A–C</th>{"".join(f"<td>{v:.3f}</td>" for v in c['other_cos'])}</tr>
<tr><th>plant A–B</th>{"".join(f"<td>{v:.3f}</td>" for v in p['same_cos'])}</tr><tr><th>plant A–C</th>{"".join(f"<td>{v:.3f}</td>" for v in p['other_cos'])}</tr></table>
<p class="small">For “plant” layer 0 is not exactly 1 for A–B because the word sits at a different position in the two sentences (different position vector).</p>'''
    see = '''
<div class="controls"><label>Word <select id="ctx-word"><option value="blast">blast</option><option value="plant">plant</option></select></label></div>
<div id="ctx-chart" class="sw"></div><p id="ctx-sent" class="note"></p>'''
    return station(7, plain, maths, see)


def st8():
    k = K
    fm = k["fillmask"][0]
    top1 = k["bge_top"][0]
    rel = any(re.search(r"blast|leaf spot|disease", (r["title"] or "").lower()) for r in k["bge_top"][:3])
    sim = k["similar_queries"]
    g15 = k["gpt_top15"]
    greedy = k["gpt_greedy"].strip().split("\n")[0]
    n_nl = k["gpt_greedy"].count("\n")
    plain = f'''
<p>The same stack of contextual vectors can be used in three ways. Which one you need depends on the job.</p>
<p><b>(a) Encoder: fill the blank, or classify.</b> BERT-style models were trained to guess hidden words. Given “{e(fm['text'])}”, DistilBERT's top five are
{", ".join(f"<b>{e(w)}</b> ({f(p, 3)})" for w, p in fm['top'])}. The word the farmer used, “spots”, is ranked {k['mlm_rank_spots']} with {f(k['mlm_p_spots'], 4)}.
Sensible guesses, but about colour, not disease. To <i>classify</i> messages, a small layer is trained on top of the [CLS] vector (Session 2).</p>
<p><b>(b) Embeddings: search by meaning.</b> An embedding model (bge-base-en-v1.5) turns a whole text into one vector of {k['bge_dim']} numbers. Compared with the
{n(k['n_queries'])} synthetic farmer queries, the closest is “{e(sim[0]['query'])}” (cosine {f(sim[0]['cos'])}): this teaching set contains near-copies of our message.
Compared with the {n(k['n_abstracts'])} real abstracts, the best match is “{e(top1['title'])}” ({top1['year']}, cosine {f(top1['cos'])}). {"" if rel else "None of the top three is about leaf disease of ragi: "}
the collection has only {k['n_abs_blast']} abstracts that mention blast and {k['n_abs_leaf_spot']} that mention leaf spot. Search can only find what the library holds.</p>
<p><b>(c) Decoder: predict the next token.</b> A GPT-style model gives a probability to every one of its {n(k['gpt_vocab'])} tokens. After “{e(k['gpt_prompt'])}”, distilgpt2's
top choices are {", ".join(f"“{e(w.strip())}”" for w, _, _ in g15[:5])}; the most likely gets only {pct(100 * k['gpt_top1_p'])}, and {n(k['gpt_nucleus90'])} tokens are needed to cover 90 % of the
probability. Always taking the top token (greedy) gives: “{e(k['gpt_prompt'])}<b>{e(greedy)}</b>” followed by {n_nl} blank lines. Fluent, empty, and no advice at all:
this is a small base model that was never taught to answer questions.</p>'''
    maths = f'''
<p><b>Encoder output.</b> For the masked position i, logits z = W h<sub>i</sub><sup>(6)</sup> + b over the {n(k['db_vocab'])} vocabulary pieces, then p = softmax(z).</p>
<p><b>Embedding.</b> e = h<sub>[CLS]</sub> / ‖h<sub>[CLS]</sub>‖ (bge uses the [CLS] vector, L2-normalised), so cosine similarity is a dot product: score(q, d) = e<sub>q</sub> · e<sub>d</sub>.
For retrieval the query is prefixed with bge's instruction “Represent this sentence for searching relevant passages:”. The median cosine of our message against all abstracts is {f(k['bge_median_cos'])}: cosines from bge are high for everything, so only the ranking matters.</p>
<p><b>Decoder.</b> Logits z ∈ ℝ<sup>{n(k['gpt_vocab'])}</sup> for the next token; with temperature T,</p>
<div class="formula">p<sub>i</sub>(T) = exp(z<sub>i</sub>/T) / Σ<sub>j</sub> exp(z<sub>j</sub>/T)</div>
<p>T &lt; 1 sharpens the distribution (more predictable), T &gt; 1 flattens it (more varied). <b>Top-p</b> (nucleus) sampling keeps the smallest set of most likely tokens whose
probabilities add up to p and samples only from them; <b>top-k</b> keeps the k most likely. Greedy decoding = always the most likely token (T → 0).
The widget recomputes this softmax in your browser over all {n(k['gpt_vocab'])} stored logits; at T = 1 it reproduces the Python value {f(k['gpt_top1_p'], 4)} for “{e(g15[0][0].strip())}”.</p>
<table class="plain mono-t"><thead><tr><th>rank</th><th>token</th><th>logit</th><th>p (T = 1)</th></tr></thead>
{"".join(f"<tr><td>{i + 1}</td><td>{e(repr(w))}</td><td>{lg:.2f}</td><td>{p:.4f}</td></tr>" for i, (w, lg, p) in enumerate(g15[:8]))}</table>'''

    def bge_tbl(rows, q):
        return (f'<div class="bge-res" data-q="{q}"{"" if q == "farmer" else " hidden"}><table class="plain wide"><thead><tr><th>#</th><th>abstract (title)</th><th>year</th><th>topic</th><th>cosine</th></tr></thead>'
                + "".join(f'<tr><td>{i + 1}</td><td>{e(r["title"])}<br><span class="small">{e(r["journal"] or "")}'
                          + (f' · <a href="{e(r["doi"])}" target="_blank" rel="noopener">{e(r["doi"].replace("https://doi.org/", "doi:"))}</a>' if r["doi"] else " · no DOI in the record")
                          + f'</span></td><td>{r["year"]}</td><td>{e(r["topic"])}</td><td>{r["cos"]:.3f}</td></tr>' for i, r in enumerate(rows[:3]))
                + "</table></div>")
    see = f'''
<h4>(a) Fill in the blank (DistilBERT)</h4>
<div class="controls"><label class="grow">Sentence <select id="fm-sent"></select></label></div><div id="fm-bars" class="sw"></div>
<p class="small">Real top-5 probabilities. The second sentence shows another honest failure: for “rice [MASK] is a fungal disease” the model's guesses include “fever” and “plague”; “blast” is not in its top five.</p>
<h4>(b) Search by meaning (bge-base-en-v1.5 over {n(k['n_abstracts'])} real abstracts)</h4>
<div class="controls"><label><input type="radio" name="bgeq" value="farmer" checked> the farmer's message</label>
<label><input type="radio" name="bgeq" value="research"> a researcher's query: “{e(k['bge_query2'])}”</label></div>
{bge_tbl(k['bge_top'], "farmer")}{bge_tbl(k['bge_top2'], "research")}
<p class="small">The researcher's wording finds millet papers, but still not one on leaf spot or blast of finger millet: the collection ({n(k['n_abs_finger_millet'])} abstracts mention finger millet) does not have it. A retrieval system should say so rather than pass weak matches to a generator.</p>
<h4>(c) Next token (distilgpt2): temperature and top-p</h4>
<p class="small">Prompt: “{e(k['gpt_prompt'])}” · the model's real logits for all {n(k['gpt_vocab'])} tokens are stored in the page.</p>
<div class="controls"><label class="grow">temperature T <input id="gpt-T" type="range" min="0.1" max="2" step="0.05" value="1"> <b id="gpt-Tv"></b></label>
<label class="grow">top-p <input id="gpt-p" type="range" min="0.05" max="1" step="0.05" value="1"> <b id="gpt-pv"></b></label></div>
<div class="controls"><button class="btn" id="gpt-sample" type="button">Sample 5 next tokens</button><button class="btn ghost" id="gpt-reset" type="button">Reset</button></div>
<div id="gpt-bars" class="sw"></div><p id="gpt-info" class="note"></p><p id="gpt-samples" class="note"></p>
<p class="small">␣ marks a space at the start of a token. Greedy continuation (real, saved): “{e(k['gpt_prompt'])}<b>{e(greedy)}</b>”.</p>'''
    return station(8, plain, maths, see)


def st9():
    k = K
    plain = f'''
<p>Every number in DistilBERT was learned, by a simple game played billions of times. <b>Pretraining</b>: hide a word (BERT) or cut the text at some point (GPT), ask the model
for a probability for every possible token, and nudge all the weights so that the <b>correct</b> token gets a little more probability next time. No labels are needed:
the text itself is the answer key. The penalty for one guess is the <b>loss</b> −log p(correct):</p>
<ul><li>DistilBERT gave “spots” probability {f(k['mlm_p_spots'], 4)} in “my ragi leaves show brown [MASK] after rain.”, so its loss there is −ln {f(k['mlm_p_spots'], 4)} = <b>{f(k['mlm_loss_spots'])}</b>.</li>
<li>distilgpt2 gave “ spray” probability {f(k['gpt_p_spray'], 4)} after our prompt (rank {k['gpt_rank_spray']}): loss <b>{f(k['gpt_loss_spray'])}</b>.</li>
<li>Averaged over a whole sentence, the loss becomes <b>perplexity</b>, roughly “how many tokens the model was choosing between”. distilgpt2 on the farmer's sentence: {f(k['ppl_sentence'], 1)};
on the same words shuffled (“{e(k['shuffled_sentence'])}”): {n(round(k['ppl_shuffled']))}. The model has learned what normal English looks like.</li></ul>
<p>After pretraining come the steps that make a model useful:</p>
<ul><li><b>Fine-tuning</b>: continue training on a small labelled set for one job (farmer messages → disease / pest / market). This is how most BERT applications are built (Session 2).</li>
<li><b>Instruction tuning (SFT)</b>: train on examples of instructions with good answers.</li>
<li><b>Alignment with human feedback (RLHF)</b>: people rank answers; a reward model learns their preferences; the model is optimised against it (PPO in InstructGPT).
<b>DPO</b> (2023) learns from the ranked pairs directly, without a separate reward model.</li>
<li><b>Retrieval (RAG)</b> is not training: at question time, relevant documents are found and placed in the prompt (flowchart in Part 3).</li></ul>
{misc("“The model looks up answers in a database of the internet.” A plain language model stores no documents; it has weights that make some token sequences likely. Only RAG adds an actual look-up.")}'''
    maths = f'''
<div class="formula">masked LM: L = −(1/|M|) Σ<sub>i∈M</sub> log p<sub>θ</sub>(x<sub>i</sub> | x<sub>\\M</sub>) &nbsp;&nbsp; next token: L = −(1/n) Σ<sub>t</sub> log p<sub>θ</sub>(x<sub>t</sub> | x<sub>&lt;t</sub>)</div>
<div class="formula">perplexity = exp(L) &nbsp;&nbsp; gradient step: θ ← θ − η ∇<sub>θ</sub>L</div>
<p>BERT hides 15 % of the tokens (of these, 80 % become [MASK], 10 % a random token, 10 % stay unchanged). During training, a decoder is fed the <b>true</b> previous tokens
(teacher forcing), and a causal mask (−∞ above the diagonal of the score matrix, so softmax gives those positions weight 0) stops it from looking ahead.</p>
<p>Checks with our numbers: −ln {f(k['mlm_p_spots'], 4)} = {f(k['mlm_loss_spots'])}; −ln {f(k['gpt_p_spray'], 4)} = {f(k['gpt_loss_spray'])}; perplexity {f(k['ppl_sentence'], 1)} ↔ mean loss ln {f(k['ppl_sentence'], 1)} = {__import__('math').log(k['ppl_sentence']):.3f} nats per token.</p>
<p>DPO's loss for a preferred answer y<sub>w</sub> and a rejected y<sub>l</sub>: −log σ(β[log π(y<sub>w</sub>)/π<sub>ref</sub>(y<sub>w</sub>) − log π(y<sub>l</sub>)/π<sub>ref</sub>(y<sub>l</sub>)]).</p>'''
    see = '''
<h4>Loss = −ln p: drag the probability the model gave to the correct token</h4>
<div class="controls"><label class="grow">p <input id="loss-p" type="range" min="-3" max="0" step="0.01" value="-1"></label></div>
<div id="loss-chart" class="sw"></div><p id="loss-out" class="note"></p>
<p class="small">Certain and right (p = 1) costs nothing; the penalty grows without limit as p → 0. The two dots are real values from Stations 8 and 9.
The full pretrain → fine-tune → align flowchart is in Part 3.</p>'''
    return station(9, plain, maths, see)


def st10():
    k = K
    ans = re.sub(r"\n+\s*\d+\.\s*$", "", k["qwen_answer"]).strip()
    ans_html = "<br>".join(e(x) for x in ans.split("\n") if x.strip())
    ans_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", ans_html)
    low = k["qwen_answer"].lower()
    names = {"overwatering": "overwatering", "nutrient": "nutrient deficiency", "aphid": "aphids"}
    causes = [v for c, v in names.items() if c in low]
    if "fung" in low:
        verdict = "It mentions a fungal cause, but it is still unchecked text from a very small model and must not be sent to a farmer as is."
    else:
        verdict = ("It blames " + (", ".join(causes[:-1]) + " or " + causes[-1] if len(causes) > 1 else "".join(causes) or "other causes") +
                   " and never mentions a fungal leaf disease, which is what an extension pathologist would check first after brown spots and rain, "
                   "nor does it ask for a photo or the crop stage. It sounds helpful; it is not advice.")
    kan = k["nllb_kannada"]
    tr_err = []
    if "ರಾಗಿ" not in kan:
        m = re.search(r"\S*ಗಿ", kan)
        tr_err.append(f"wrote “{e(m.group(0)) if m else '?'}” for ರಾಗಿ (ragi)")
    if "ಮಳೆಗಾಲ" in kan:
        tr_err.append("“after the rainy season” for “after rain”")
    tr_txt = ("NLLB translated our message into Kannada but " + " and ".join(tr_err)) if tr_err else "NLLB's Kannada translation of our message should still be checked by a Kannada speaker"
    plain = f'''
<ul><li><b>Hallucination: fluent is not correct.</b> We asked a small instruction-tuned model (Qwen2.5-0.5B-Instruct, {k['qwen_params'] / 1e6:.0f} million parameters, greedy decoding)
the farmer's exact question. Its answer is below. {verdict}</li>
<li><b>Length and cost.</b> Attention compares every token with every other: {k['db_n_tokens']} tokens means {n(k['db_n_tokens'] ** 2)} weights per head; {k['max_pos']} tokens means {n(k['max_pos'] ** 2)}.
DistilBERT cannot read more than {k['max_pos']} tokens at once; long-context LLMs pay for their length in memory and money.</li>
<li><b>Bias and language gaps.</b> Models learn from their training text, which is mostly English and urban. DistilBERT turned the Kannada sentence into {k['kan_db_n_unk']} unknown tokens;
{tr_txt} (scorecard in Part 3). Indian-language resources such as
IndicBERT, MuRIL, IndicTrans2 and Bhashini exist because of this gap; test them on your own data before relying on them.</li>
<li><b>Farmers' data.</b> Helpline messages contain names, phone numbers, villages and land details. Remove personal details before analysis, keep data on systems you control,
and do not paste farmers' messages into external chat services without consent.</li>
<li><b>Verify before advice reaches a farmer.</b> Any machine-drafted reply about pesticides, doses or schemes must be checked by a qualified person, against approved package-of-practice
recommendations, and should cite its source.</li></ul>
<div class="box bio"><div class="box-title">Exhibit · real output of Qwen2.5-0.5B-Instruct (greedy, cut at 110 tokens) · not advice</div><p class="mono-ans">{ans_html}</p></div>'''
    maths = f'''
<p>Cost of self-attention per layer: O(n² · d) operations and O(n²) memory per head for the score matrix, against O(n · d²) for the projections and the feed-forward network.
For short inputs (n &lt; d = {k['d_model']}) the projections dominate; for long inputs the n² term does. That is why context windows are bounded and why long-context models use special tricks.</p>
<div class="formula">weights per head = n², &nbsp; weights in DistilBERT = n² × {k['n_heads']} heads × {k['n_layers']} layers</div>
<p>For our sentence: {n(k['db_n_tokens'] ** 2)} × {k['n_heads'] * k['n_layers']} = {n(k['db_n_tokens'] ** 2 * k['n_heads'] * k['n_layers'])}. Evaluation also needs care: test on data the model has never seen
(the course's farmer-query split holds out whole phrasing templates for this reason), and report macro-F1 and a confusion matrix, not only accuracy.</p>'''
    see = '''
<h4>How the attention table grows with the length of the text</h4>
<div class="controls"><label class="grow">length of the text in tokens <input id="cost-n" type="range" min="0" max="8" step="1" value="0"></label></div>
<p id="cost-out" class="note"></p><div id="cost-grid" class="sw sw-small"></div>
<p class="small">Each small square is one attention weight (one token looking at another), drawn up to 64 × 64.</p>'''
    return station(10, plain, maths, see)


def station_map():
    items = [(1, "Tokens", 70), (2, "Embeddings", 120), (3, "+ Positions", 170), (4, "Self-attention", 252), (5, "Q · K · V", 300),
             (6, "FFN + Add & Norm", 348), (7, "Contextual vectors", 440), (8, "Outputs", 490)]
    s = ('<svg viewBox="0 0 190 640" class="stmap-svg">'
         '<text x="95" y="24" text-anchor="middle" font-size="12.5" fill="#5D6D75">“my ragi leaves …”</text>'
         '<rect x="12" y="212" width="166" height="166" rx="9" fill="none" stroke="#5D6D75" stroke-dasharray="5 4"/>'
         '<text x="170" y="398" text-anchor="end" font-size="12" fill="#5D6D75">block × 6</text>')
    for i, (no, lab, y) in enumerate(items):
        s += (f'<g class="sm-item" data-go="{no}"><rect x="22" y="{y - 17}" width="146" height="34" rx="6"/>'
              f'<text x="34" y="{y + 5}" font-size="12.5"><tspan font-weight="700">{no}</tspan>  {e(lab)}</text></g>')
    for a, b in [(30, 53), (87, 103), (137, 153), (187, 235), (269, 283), (317, 331), (365, 423), (457, 473)]:
        s += f'<line x1="95" y1="{a + 4}" x2="95" y2="{b - 2}" stroke="#5D6D75" stroke-width="1.4"/>'
    s += ('<path d="M168,348 C186,348 186,252 168,252" fill="none" stroke="#5D6D75" stroke-dasharray="3 3"/>'
          '<g class="sm-item side" data-go="9"><rect x="22" y="540" width="146" height="34" rx="6"/><text x="34" y="562" font-size="12.5"><tspan font-weight="700">9</tspan>  How it learned</text></g>'
          '<g class="sm-item warn" data-go="10"><rect x="22" y="590" width="146" height="34" rx="6"/><text x="34" y="612" font-size="12.5"><tspan font-weight="700">10</tspan>  Limits, verify</text></g>'
          '</svg>')
    mini = "".join(f'<button type="button" class="sm-item" data-go="{i}">{i}</button>' for i in range(1, 11))
    return (f'<aside id="stmap" aria-label="Station map"><div class="stmap-title">Station map</div>{s}'
            f'<div class="stmap-mini">{mini}</div><div id="stmap-cur" class="stmap-cur"></div></aside>')


def part2():
    k = K
    intro = f'''<p class="part-sub">The farmer's sentence, lower-cased as DistilBERT reads it: <b>“{e(k['sentence_lower'])}”</b>. It passes ten stations.
Each station has three lenses: <b>In plain words</b> (for everyone), <b>The maths</b> (formulas and tensor shapes) and <b>See it</b> (an interactive picture with the model's real numbers).
The station map on the right shows where the sentence is.</p>
<div class="lens-all">Show every station as: <button type="button" class="on" data-all-lens="plain">In plain words</button><button type="button" data-all-lens="maths">The maths</button>
<button type="button" data-all-lens="see">See it</button><button type="button" data-all-lens="all">All three</button></div>'''
    sts = st1() + st2() + st3() + st4() + st5() + st6() + st7() + st8() + st9() + st10()
    return (f'<section class="part" id="journey"><div class="part-head"><span class="tag">Part 2</span><h1>The journey of one sentence through a Transformer</h1></div>'
            f'{intro}<div class="journey-grid">{station_map()}<div class="stations">{sts}</div></div></section>')


# ------------------------------------------------------------------------------------------ Part 3: recap
def scorecard():
    k = K
    zs = k["zeroshot"]
    zs_ok = zs[0][0] == "disease"
    dis_p = dict(zs)["disease"]
    sq = k["similar_queries"][0]
    bt = k["bge_top"][0]
    rel = any(re.search(r"blast|leaf spot", (r["title"] or "").lower()) for r in k["bge_top"][:3])
    kan = k["nllb_kannada"]
    ragi_ok = "ರಾಗಿ" in kan
    rows = [
        ("Sort it", "DistilBERT-MNLI, zero-shot (“This message is about …”)",
         f"top label <b>{e(zs[0][0])}</b> ({f(zs[0][1])}); disease {f(dis_p)}", "right" if zs_ok else "wrong: “rain” pulled it towards weather"),
        ("Find similar messages", f"bge-base-en-v1.5, cosine over {n(k['n_queries'])} synthetic queries",
         f"“{e(sq['query'])}” ({f(sq['cos'])}, label {e(sq['label'])})", "right (but the teaching set contains near-copies of this phrasing)"),
        ("Find the right paper", f"bge-base-en-v1.5 over {n(k['n_abstracts'])} real abstracts",
         f"“{e(bt['title'])}” ({f(bt['cos'])})", "right" if rel else "no relevant paper in the collection; the system should say so"),
        ("Answer it", "Qwen2.5-0.5B-Instruct, greedy", e(re.split(r"(?<=[.!?])\s", k["qwen_answer"].strip())[0]) + " … (full text in Station 10)", "fluent, not grounded; needs an expert"),
        ("Translate it", "NLLB-200 distilled 600M, English → Kannada, greedy", f'<span lang="kn">{e(kan)}</span>',
         "mostly readable" + ("" if ragi_ok else "; ragi written as “ರಿಗಿ”") + ("; “ಮಳೆಗಾಲದ ನಂತರ” = after the rainy season" if "ಮಳೆಗಾಲ" in kan else "") + "; to be checked by a Kannada speaker"),
    ]
    trs = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in rows)
    return (f'<table class="plain wide score"><thead><tr><th>Job</th><th>Model used (all run on a laptop CPU)</th><th>Real output</th><th>Verdict</th></tr></thead>{trs}</table>')


def part3():
    steps = [("1", "Tokens", f"text → {K['db_n_tokens']} WordPiece tokens → IDs"), ("2", "Embeddings", f"ID → row of E ({n(K['E_shape'][0])} × {K['d_model']})"),
             ("3", "Positions", "+ position vector (learned in DistilBERT)"), ("4–5", "Attention", "every token mixes in every other; weights sum to 1"),
             ("6", "Block", "12 heads + FFN + residual + LayerNorm ≈ 12d²"), ("7", "Stack", f"{K['n_layers']} layers → one contextual vector per token"),
             ("8", "Outputs", "fill-mask · search vectors · next-token probabilities"), ("9", "Learning", "−log p(correct), then fine-tune / align"),
             ("10", "Verify", "fluent ≠ correct; expert check")]
    s = DEFS
    for i, (no, a, b) in enumerate(steps):
        x = 8 + i * 106
        col = "#FBE9E4" if no == "10" else ("#F1ECF8" if no == "9" else "#E8F1F8" if i < 3 else "#EEF5E4" if i < 6 else "#E7F4F1")
        s += f'<rect x="{x}" y="10" width="98" height="150" rx="7" fill="{col}" stroke="#0F1D26" stroke-width="1.2"/>'
        s += f'<text x="{x + 49}" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#0F1D26">{no}</text>'
        s += f'<text x="{x + 49}" y="54" text-anchor="middle" font-size="13" font-weight="600" fill="#1F7A6E">{a}</text>'
        words, line, lines = b.split(), "", []
        for w in words:
            if len(line + " " + w) > 15:
                lines.append(line)
                line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        for j, l in enumerate(lines[:6]):
            s += f'<text x="{x + 49}" y="{76 + j * 15}" text-anchor="middle" font-size="11.5" fill="#0F1D26">{e(l)}</text>'
        if i < len(steps) - 1:
            s += arrow(x + 98, 85, x + 106, 85)
    summary = (f'<figure class="ill wide-ill"><svg viewBox="0 0 964 170" role="img" aria-label="the whole pipeline">{s}</svg>'
               '<figcaption>The whole journey on one screen. Stations 1–7 are the same for BERT and GPT; they differ in their training game and their output (8–9).</figcaption></figure>')
    return f'''<section class="part" id="recap"><div class="part-head"><span class="tag">Part 3</span><h1>Recap: the whole journey</h1></div>
{summary}
<h2>How did real models do on the farmer's message?</h2>
<p>Back to the five jobs of Chapter 1. Every output below is real, produced on a laptop with small open models; nothing has been tuned to look better.</p>
{scorecard()}
<div class="box key"><div class="box-title">Take-home</div><ul>
<li>A Transformer turns text into tokens, tokens into vectors, and then lets every token gather information from every other token, layer after layer.</li>
<li>The same machinery serves three families: encoders (classify, fill in), embedding models (search) and decoders (generate).</li>
<li>Pick the right family for the job; small specialised models (search, classification) are often more reliable than a small chat model.</li>
<li>Every generated answer that could reach a farmer must be verified, ideally with retrieval from trusted sources and an expert in the loop.</li></ul></div>
<h2>Three flowcharts to revise with</h2>
{flow_block("story_journey", "The journey of one sentence (stations 1–10)")}
{flow_block("story_rag", "Retrieval-augmented generation: answer from your own library")}
{flow_block("story_train", "Pretrain → fine-tune → align")}
<h2>Where to go next</h2>
<table class="plain wide"><tbody>
<tr><td><a href="textmining.html"><b>Session 1 · Text mining</b></a></td><td>Classical NLP on real abstracts and farmer queries: cleaning, bag of words, TF-IDF, n-grams, topic models and a baseline classifier. Runs in your browser.</td></tr>
<tr><td><a href="transformers.html"><b>Session 2 · Transformers</b></a></td><td>The attention arithmetic in NumPy, then Hugging Face models: embeddings, zero-shot and fine-tuned classifiers, generation.</td></tr>
<tr><td><a href="cases.html"><b>Case studies</b></a></td><td>Three agricultural NLP case studies, each a Colab notebook.</td></tr>
<tr><td><a href="notes.html"><b>Reading guide</b></a></td><td>Notes and further reading for the whole course.</td></tr>
<tr><td><a href="quiz.html"><b>Quiz</b></a></td><td>Check yourself; ten of the questions come from this page.</td></tr>
<tr><td><a href="index.html"><b>Course home</b></a></td><td>The plan for the afternoon.</td></tr></tbody></table>
<h2>Sources</h2><ul class="refs">{REFS}</ul>
<p class="small">How this page was made: every number was computed by <code>scripts/story_precompute.py</code> on a CPU (Hugging Face Transformers {K['versions']['transformers']},
PyTorch {K['versions']['torch']}; models distilbert-base-uncased, distilgpt2, BAAI/bge-base-en-v1.5, typeform/distilbert-base-uncased-mnli, facebook/nllb-200-distilled-600M,
Qwen/Qwen2.5-0.5B-Instruct; seeds fixed, greedy decoding) and written into the text by <code>scripts/story_page.py</code>. Abstracts: real open-access OpenAlex records (CC licences).
Farmer queries: synthetic teaching data. Kannada sentence and its gloss written for this page.</p></section>'''


REFS = "".join(f"<li>{r}</li>" for r in [
    "Firth, J.R. (1957). A synopsis of linguistic theory, 1930–1955. In <i>Studies in Linguistic Analysis</i>. Blackwell.",
    "Weizenbaum, J. (1966). ELIZA: a computer program for the study of natural language communication between man and machine. <i>Communications of the ACM</i> 9(1).",
    "Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. <i>Journal of Documentation</i> 28(1).",
    "Hochreiter, S. &amp; Schmidhuber, J. (1997). Long short-term memory. <i>Neural Computation</i> 9(8).",
    "Bengio, Y., Ducharme, R., Vincent, P. &amp; Jauvin, C. (2003). A neural probabilistic language model. <i>Journal of Machine Learning Research</i> 3.",
    "Schuster, M. &amp; Nakajima, K. (2012). Japanese and Korean voice search. <i>ICASSP</i>.",
    "Mikolov, T., Chen, K., Corrado, G. &amp; Dean, J. (2013). Efficient estimation of word representations in vector space. arXiv:1301.3781.",
    "Sutskever, I., Vinyals, O. &amp; Le, Q.V. (2014). Sequence to sequence learning with neural networks. <i>NeurIPS</i>.",
    "Bahdanau, D., Cho, K. &amp; Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. <i>ICLR</i>.",
    "He, K., Zhang, X., Ren, S. &amp; Sun, J. (2016). Deep residual learning for image recognition. <i>CVPR</i>.",
    "Ba, J.L., Kiros, J.R. &amp; Hinton, G.E. (2016). Layer normalization. arXiv:1607.06450.",
    "Vaswani, A. et al. (2017). Attention is all you need. <i>NeurIPS</i>.",
    "Radford, A., Narasimhan, K., Salimans, T. &amp; Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI technical report.",
    "Kudo, T. &amp; Richardson, J. (2018). SentencePiece: a simple and language independent subword tokenizer and detokenizer for neural text processing. <i>EMNLP (demo)</i>.",
    "Devlin, J., Chang, M.-W., Lee, K. &amp; Toutanova, K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. <i>NAACL</i>.",
    "Sanh, V., Debut, L., Chaumond, J. &amp; Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.",
    "Clark, K., Khandelwal, U., Levy, O. &amp; Manning, C.D. (2019). What does BERT look at? An analysis of BERT's attention. <i>BlackboxNLP</i>.",
    "Jain, S. &amp; Wallace, B.C. (2019). Attention is not explanation. <i>NAACL</i>.",
    "Brown, T. et al. (2020). Language models are few-shot learners. <i>NeurIPS</i>.",
    "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. <i>NeurIPS</i>.",
    "Kakwani, D. et al. (2020). IndicNLPSuite: monolingual corpora, evaluation benchmarks and pre-trained multilingual language models for Indian languages. <i>Findings of EMNLP</i>.",
    "Su, J. et al. (2021). RoFormer: enhanced transformer with rotary position embedding. arXiv:2104.09864.",
    "Khanuja, S. et al. (2021). MuRIL: multilingual representations for Indian languages. arXiv:2103.10730.",
    "Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. <i>NeurIPS</i>.",
    "NLLB Team (2022). No language left behind: scaling human-centered machine translation. arXiv:2207.04672.",
    "Gala, J. et al. (2023). IndicTrans2: towards high-quality and accessible machine translation models for all 22 scheduled Indian languages. <i>Transactions on Machine Learning Research</i>.",
    "Rafailov, R. et al. (2023). Direct preference optimization: your language model is secretly a reward model. <i>NeurIPS</i>.",
])


# ------------------------------------------------------------------------------------------ page CSS (own block)
CSS = r"""
<style>
.scene{font-size:17px;border-left:4px solid var(--rust);padding:4px 0 4px 14px;background:#FBF7F2}
article.chap{margin-top:34px}article.chap h2{margin-top:.2em;border-top:0}
.chap-no{color:var(--rust);font-weight:700;font-size:12px;letter-spacing:.08em;text-transform:uppercase;border-top:1px solid var(--line);padding-top:16px}
figure.ill{margin:14px 0 16px;text-align:left}figure.ill svg{width:100%;height:auto;display:block;font-family:"Segoe UI",system-ui,-apple-system,Roboto,"Noto Sans Kannada","Tunga",sans-serif}
figure.ill figcaption{font-size:13.5px;color:var(--grey);margin-top:4px}
.tl{border:1px solid var(--line);border-radius:8px;padding:10px 14px 12px;margin:12px 0}
.tl-line{display:flex;overflow-x:auto;position:relative;padding:4px 0 6px;border-bottom:1px solid var(--line)}
.tl-era{flex:1 0 98px;background:none;border:0;cursor:pointer;display:flex;flex-direction:column;align-items:center;gap:3px;padding:4px 3px;font:inherit;color:var(--ink);position:relative}
.tl-era::before{content:"";position:absolute;top:33px;left:0;right:0;height:2px;background:var(--line)}
.tl-yr{font-size:11.5px;color:var(--grey);font-weight:600;white-space:nowrap}
.tl-dot{width:14px;height:14px;border-radius:50%;background:#fff;border:2px solid var(--navy);position:relative;z-index:1}
.tl-nm{font-size:12.5px;line-height:1.25;text-align:center}
.tl-era.on .tl-dot{background:var(--rust);border-color:var(--rust)}.tl-era.on .tl-nm{font-weight:700;color:var(--navy)}
.tl-era:hover .tl-dot{background:var(--cream)}
.tl-panel h4{margin:12px 0 4px;color:var(--navy);font-size:18px}.tl-panel h4 span{color:var(--grey);font-weight:400;font-size:15px}
.tl-t th{width:170px;white-space:nowrap;color:var(--teal)}.tl-t{width:100%}
.tl-nav{display:flex;gap:10px;align-items:center;justify-content:space-between;margin-top:6px}.tl-count{font-size:13px;color:var(--grey)}
.tl-nav .btn{padding:6px 12px;font-size:13px}
.lens-all{font-size:14px;margin:6px 0 4px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.lens-all button{border:1px solid var(--navy);background:#fff;color:var(--navy);border-radius:4px;padding:4px 10px;cursor:pointer;font:600 13px "Segoe UI",system-ui,sans-serif}
.lens-all button.on{background:var(--navy);color:var(--lime)}
.journey-grid{display:grid;grid-template-columns:minmax(0,1fr) 190px;gap:26px;align-items:start;margin-top:10px}
.journey-grid>.stations{grid-column:1;grid-row:1;min-width:0}
aside#stmap{grid-column:2;grid-row:1;position:sticky;top:10px;align-self:start}
.stmap-title{font-weight:700;color:var(--navy);font-size:13px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
.stmap-svg{width:100%;height:auto;max-height:calc(100vh - 80px);display:block}
.stmap-svg .sm-item{cursor:pointer}.stmap-svg .sm-item rect{fill:#fff;stroke:#1F5C8B;stroke-width:1.4}
.stmap-svg .sm-item text{fill:var(--navy)}.stmap-svg .sm-item.side rect{stroke:#6A4C93;stroke-dasharray:4 3}.stmap-svg .sm-item.warn rect{stroke:var(--red)}
.stmap-svg .sm-item:hover rect{fill:var(--cream)}
.stmap-svg .sm-item.on rect{fill:var(--navy);stroke:var(--navy)}.stmap-svg .sm-item.on text{fill:var(--lime)}
.stmap-mini{display:none}.stmap-cur{font-size:12.5px;color:var(--grey);margin-top:4px}
.station{border-top:3px solid var(--navy);margin:34px 0 10px;padding-top:6px;scroll-margin-top:10px}
.station:first-child{margin-top:12px}
.st-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px}.st-head h2{margin:0;border:0;padding:0;font-size:22px}
.st-no{background:var(--navy);color:var(--lime);font-weight:700;font-size:12px;letter-spacing:.06em;padding:3px 9px;border-radius:3px;text-transform:uppercase}
.st-sum{flex-basis:100%;margin:2px 0 6px;color:var(--grey)}
.lens-tabs{display:flex;gap:2px;border-bottom:2px solid var(--line);margin:4px 0 10px}
.lens-tabs button{background:none;border:0;border-bottom:3px solid transparent;margin-bottom:-2px;padding:7px 14px;cursor:pointer;font:600 14px "Segoe UI",system-ui,sans-serif;color:var(--grey)}
.lens-tabs button.on{color:var(--navy);border-bottom-color:var(--rust)}.lens-tabs button:hover{color:var(--navy)}
.lens h4{color:var(--teal);font-size:15.5px;margin:16px 0 6px}
.lens[data-lens="maths"]::before,.lens[data-lens="see"]::before,.lens[data-lens="plain"]::before{display:none;font-size:11.5px;font-weight:700;color:var(--rust);letter-spacing:.06em;text-transform:uppercase}
.tkrow{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0}
.tk{display:inline-flex;flex-direction:column;align-items:center;border:1px solid #9DB3D6;background:#fff;border-radius:3px;padding:2px 7px;font:13.5px "SF Mono",Menlo,Consolas,"Noto Sans Kannada",monospace;color:var(--navy)}
.tkrow.big .tk{font-size:15px}.tk small{font-size:10.5px;color:var(--grey)}.tk.sp{border-color:var(--grey);background:var(--cream)}
.tk.unk{border-color:var(--red);background:#FBE9E4;color:var(--red)}
.sw{margin:6px 0;overflow-x:auto}.sw svg,.sw-svg{width:100%;height:auto;display:block}.sw-sq svg{max-width:620px}.sw-small svg{max-width:300px}
.sw-tok{font:12.5px "Segoe UI",system-ui,sans-serif;fill:var(--navy)}.sw-tok.foc{font-weight:700;fill:var(--rust)}.sw-tok.mono{font-family:"SF Mono",Menlo,monospace}
.arc-tok{cursor:pointer}.sw-ax{font:11px "Segoe UI",system-ui,sans-serif;fill:var(--grey)}.sw-num{font:10.5px "Segoe UI",system-ui,sans-serif}
#att-heat rect.cell{cursor:pointer}
p.note,div.note{font-size:14px;background:var(--cream);padding:8px 12px;border-radius:5px}p.note:empty{display:none}
.muted{color:var(--grey)}.small{font-size:13px;color:var(--grey)}
.btn.sm{padding:5px 9px;font-size:12.5px}.presets{gap:6px;font-size:13.5px}
table.mono-t td{font:12.5px "SF Mono",Menlo,monospace;text-align:center;padding:3px 6px}table.mono-t{display:block;overflow-x:auto;max-width:100%}
.toy-dots{display:flex;gap:4px;flex-wrap:wrap;margin:2px 0 8px}.toy-dot{border:1px solid var(--navy);background:#fff;color:var(--navy);border-radius:3px;padding:3px 9px;cursor:pointer;font:600 12.5px "Segoe UI",sans-serif}
.toy-dot.on{background:var(--navy);color:var(--lime)}
.toy-body{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}
table.mtx{border-collapse:collapse;font:13px "SF Mono",Menlo,monospace;margin:0}table.mtx caption{font:600 13px "Segoe UI",sans-serif;color:var(--teal);text-align:left;padding-bottom:3px;caption-side:top}
table.mtx td,table.mtx th{border:1px solid var(--line);padding:3px 8px;text-align:right}table.mtx th{background:var(--cream);font-weight:600}
table.mtx td.hi{outline:2.5px solid var(--rust);outline-offset:-2px;font-weight:700}
.grid-blk{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:18px;align-items:start}
.blk{cursor:pointer}.blk.on rect{stroke:var(--rust);stroke-width:3.5}
.mono-ans{font-size:14px;line-height:1.55}
table.score td{font-size:13.5px}table.score td:last-child{color:var(--navy)}
.wide-ill svg{min-width:0}
@media (max-width:700px){figure.ill{overflow-x:auto}figure.ill svg{min-width:580px}figure.wide-ill svg{min-width:900px}#att-arcs svg{min-width:660px}#att-heat svg{min-width:470px}#emb-strip svg{min-width:560px}#emb-cos svg{min-width:520px}#pe-heat svg{min-width:560px}}
@media (max-width:980px){
 .journey-grid{display:block}
 aside#stmap{position:sticky;top:0;z-index:3;background:#fff;border-bottom:1px solid var(--line);padding:6px 0 6px 48px;margin:0 -16px;padding-right:16px}
 .stmap-svg,.stmap-title{display:none}.stmap-mini{display:flex;gap:3px;flex-wrap:nowrap;overflow-x:auto}
 .stmap-mini button{flex:1 0 26px;border:1px solid var(--navy);background:#fff;color:var(--navy);border-radius:3px;padding:3px 0;font:600 12.5px "Segoe UI",sans-serif;cursor:pointer}
 .stmap-mini button.on{background:var(--navy);color:var(--lime)}
 .stmap-cur{margin-top:3px;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .grid-blk{grid-template-columns:1fr}.tl-era{flex-basis:86px}.tl-t th{width:auto;white-space:normal}
 .lens-tabs button{padding:7px 9px;font-size:13.5px}.station{scroll-margin-top:70px}
 table.score{display:block;overflow-x:auto}
}
</style>"""


def side_nav():
    a = [f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha">'
         f'<b>The story<br><span>{e(META["short"])}</span></b></a>', '<a class="nbh" href="#top">Overview</a>',
         '<div class="grp">Part 1 · The story</div>', '<a class="nbh" href="#story">How machines learned to read</a>']
    titles = ["A message from Mandya", "Why reading is hard", "Seventy years in one line", "Rules", "Counting words", "Meaning from neighbours",
              "Reading in order", "Attention", "Two families, then chat", "Why context matters"]
    a += [f'<a href="#ch{i + 1}">{i + 1} · {e(t)}</a>' for i, t in enumerate(titles)]
    a += ['<div class="grp">Part 2 · The journey</div>', '<a class="nbh" href="#journey">One sentence through a Transformer</a>']
    a += [f'<a href="#st{no}">Station {no} · {e(t)}</a>' for no, t, _ in STATIONS]
    a += ['<div class="grp">Part 3</div>', '<a href="#recap">Recap, scorecard, flowcharts</a>',
          '<div class="grp">More</div>', '<a href="textmining.html">Session 1 · Text mining</a>', '<a href="transformers.html">Session 2 · Transformers</a>',
          '<a href="cases.html">Case studies</a>', '<a href="notes.html">Reading guide</a>', '<a href="quiz.html">📝 Quiz</a>', '<a href="index.html">Course home</a>',
          f'<a href="{S.SITE}" target="_blank" rel="noopener">Avyagraha · aviqlabs.com</a></nav>']
    return "".join(a)


def glance():
    k = K
    tiles = [(n(k["db_vocab"]), "pieces in DistilBERT's vocabulary; our sentence becomes " + str(k["db_n_tokens"]) + " tokens"),
             (f"{k['n_layers']} × {k['n_heads']}", f"layers × heads: {k['n_heads_total']} real attention patterns for one sentence"),
             (f"{k['params_total'] / 1e6:.1f} M", f"parameters in DistilBERT; one layer = {n(k['params_layer'])} ≈ 12d²")]
    return '<div class="glance">' + "".join(f'<div class="stat-tile"><div class="num">{a}</div><div class="lbl">{b}</div></div>' for a, b in tiles) + "</div>"


def build():
    K.clear()
    K.update(json.loads((ROOT / "results" / "story_keys.json").read_text(encoding="utf-8")))
    hero = f'''<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div>
 <h1>{e(META["title"])}: the story of how machines learned to read</h1></div></div>
 <p class="lead">A ragi farmer near Mandya asks the helpline what to spray. This page tells, as a story, how computers learned to work with such messages, from
 hand-written rules to today's language models, and then follows his sentence through a real Transformer, station by station, with the model's real numbers.
 Each station can be read in plain words, as maths, or as an interactive picture.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
 <div class="cta"><a class="btn" href="#story">Part 1 · The story</a><a class="btn" href="#journey">Part 2 · The journey</a>
 <a class="btn ghost" href="#recap">Part 3 · Recap</a><a class="btn ghost" href="quiz.html">📝 Quiz</a></div>
</div></header>'''
    body = f'''{hero}<div class="wrap">
<div class="howto"><strong>How to use this page.</strong> <b>Part 1</b> is a story to read or listen to (about 15 minutes). <b>Part 2</b> follows one sentence through
DistilBERT: at every station choose <b>In plain words</b>, <b>The maths</b> or <b>See it</b>; the station map keeps track of where the sentence is.
<b>Part 3</b> sums up, with flowcharts you can step through. Everything works offline once the page has loaded.</div>
{ga_figure(*GA) if GA else ""}
{glance()}
{part1()}
{part2()}
{part3()}
</div>'''
    scripts = ('<script src="assets/flowchart.js"></script>\n<script src="assets/story_data.js"></script>\n'
               '<script src="assets/story_flows.js"></script>\n<script src="assets/story_widgets.js"></script>\n')
    out = page_shell(f"{META['title']} · AIMLAR · Avyagraha",
                     "The story of NLP from rules to Transformers, and the journey of a farmer's sentence through DistilBERT, with real numbers.",
                     side_nav(), CSS + body, "", scripts)
    (DOCS / META["page"]).write_text(out, encoding="utf-8")
    print(f"docs/{META['page']}: {len(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    build()
