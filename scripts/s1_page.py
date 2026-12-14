"""Session 1 page configuration: theory (Part A), session plan, Part C explorers, references.

Numbers quoted on the page come from results/s1_nb1_keys.json (written when the notebook is executed:
python common/nbbuild.py s1) and from scripts/s1_make_data.py (run here on import; it writes docs/assets/s1_data.js
for the explorers and computes the worked TF-IDF example with scikit-learn). Then: python common/sitebuild.py s1.
"""
import html
import json
from pathlib import Path

import s1_make_data

ROOT = Path(__file__).resolve().parents[1]
DATA = s1_make_data.build()           # also writes docs/assets/s1_data.js
TINY = DATA["tiny"]
_ti = {t: i for i, t in enumerate(TINY["terms"])}
assert TINY["tfidf"][0][_ti["reduces"]] > TINY["tfidf"][0][_ti["blast"]]          # quoted in A4

META = {"ho": "s1", "label": "Session 1", "id": "s1", "title": "Text mining: teaching a computer to read by counting",
        "short": "Text mining", "page": "textmining.html",
        "lead": "An extension scientist with 704 farmer messages and a researcher with 960 abstracts: how far can a computer get by "
                "counting words? Cleaning (and what it destroys), bag of words and n-grams, TF-IDF worked by hand, cosine search, "
                "text classification with an honest test (the leakage lesson), a confidence threshold for decisions, NMF topics, "
                "keyword trends, and word vectors from co-occurrence as the bridge to Transformers."}


def _keys():
    f = ROOT / "results" / "s1_nb1_keys.json"
    return json.loads(f.read_text()) if f.exists() else {}


K1 = _keys()


def k(name):
    return html.escape(str(K1.get(name, "…")))


def F(name, caption):
    return f'<div class="flow-widget" data-flow="{name}" data-caption="{caption}"></div>'


def method_box(plain, formula, params, when, mistake):
    return (f'<div class="grid2"><div><div class="box key"><div class="box-title">In plain words</div>{plain}</div>'
            f'<div class="box warn"><div class="box-title">Common mistake</div>{mistake}</div></div>'
            f'<div><div class="formula">{formula}</div>'
            f'<div class="box stat"><div class="box-title">Main settings</div>{params}</div>'
            f'<div class="box try"><div class="box-title">Use it when</div>{when}</div></div></div>')


def myth(wrong, right):
    return f'<div class="box warn"><div class="box-title">Common misconception</div><b>&ldquo;{wrong}&rdquo;</b> {right}</div>'


def tiny_table(kind):
    """The worked example, computed with scikit-learn by scripts/s1_make_data.py."""
    terms, rows = TINY["terms"], TINY[kind]
    fmt = (lambda v: str(int(v))) if kind == "count" else (lambda v: f"{v:.3f}" if v else "·")
    head = "".join(f"<th>{t}</th>" for t in terms)
    body = "".join(f"<tr><th>d{i + 1}</th>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for i, r in enumerate(rows))
    extra = ""
    if kind == "count":
        extra = ("<tr class='aux'><th>df</th>" + "".join(f"<td>{d}</td>" for d in TINY["df"]) + "</tr>"
                 "<tr class='aux'><th>idf</th>" + "".join(f"<td>{v:.3f}</td>" for v in TINY["idf"]) + "</tr>")
    return f'<div class="table-wrap"><table class="s1-mat"><thead><tr><th></th>{head}</tr></thead><tbody>{body}{extra}</tbody></table></div>'


THEORY_TOC = [
    ("t-nlp", "A1 · NLP and text mining"), ("t-clean", "A2 · Cleaning is task-specific"), ("t-count", "A3 · Counting words"),
    ("t-tfidf", "A4 · TF-IDF, properly"), ("t-search", "A5 · Similarity and search"), ("t-classify", "A6 · Classification and leakage"),
    ("t-topics", "A7 · Topics, trends, hashing"), ("t-vectors", "A8 · Meaning from neighbours"),
]

STYLE = '''<style>
.s1 .formula small{display:block;color:#5D6D75;font-size:12.5px;margin-top:3px}
.s1 table.plain td,.s1 table.plain th{vertical-align:top}
.s1 .tasks td:first-child{font-weight:600;white-space:nowrap}
.s1 table.s1-mat{font-family:"SF Mono",Menlo,Consolas,monospace;font-size:12.5px}
.s1 table.s1-mat td,.s1 table.s1-mat th{text-align:right;padding:3px 7px;white-space:nowrap}
.s1 table.s1-mat tr.aux td,.s1 table.s1-mat tr.aux th{color:#5D6D75;background:#fafbf7}
.s1 .leak{border:2px solid var(--rust);border-left-width:8px;background:#FFF6EE;border-radius:7px;padding:12px 18px;margin:16px 0}
.s1 .leak h3{margin:.1em 0 .4em;color:var(--rust)}
.s1 .leak .big{font-size:30px;font-weight:700;color:var(--navy);line-height:1.15}
.s1 .kn{font-family:system-ui,"Noto Sans Kannada","Kannada Sangam MN","Tunga",sans-serif;font-size:1.08em}
.s1 .s1-ladder td.toks{font-family:"SF Mono",Menlo,Consolas,system-ui,monospace;font-size:13px}
.s1 .s1-ladder td:first-child{white-space:nowrap;color:#1F5C8B}
.s1 .sep{color:#b7c0c4}.s1 b.neg,.s1 .ng.neg{color:#B03A2E}
.s1 .ng{display:inline-block;font-family:"SF Mono",Menlo,Consolas,monospace;font-size:13px;border-bottom:2px solid #1F7A6E;margin:3px 12px 3px 0}
.s1 .ng.neg{border-bottom-color:#B03A2E;font-weight:700}
.s1 #cl-text{width:100%;font:15px system-ui,"Noto Sans Kannada",sans-serif;padding:7px 9px;border:1px solid #c8cfbb;border-radius:5px}
.s1 .checks{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin:8px 0}
.s1 .checks label{display:flex;gap:5px;align-items:center}
.s1 .checks label.bad{color:#B03A2E}
.s1 .tfin{display:grid;grid-template-columns:1fr;gap:5px;margin:6px 0}
.s1 .tfin input{font:14px "SF Mono",Menlo,monospace;padding:5px 8px;border:1px solid #c8cfbb;border-radius:4px}
.s1 #tt-kw{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:14px;margin:6px 0}
.s1 #ng-text{flex:1;font:14px system-ui,sans-serif;padding:5px 8px;border:1px solid #c8cfbb;border-radius:4px;min-width:280px}
.s1 select#cl-pick{max-width:100%}
.s1 .small{font-size:13.5px}
</style>'''

THEORY = STYLE + f'''
<div class="s1">
<section id="t-nlp">
<h2>A1 · What NLP and text mining are</h2>
<p>Picture two desks. At a farmers' helpline an <b>extension scientist</b> opens the morning's messages: &ldquo;ragi leaves showing blast after rain,
what should I spray?&rdquo;, &ldquo;PM-KISAN hana yake bandilla&rdquo;, &ldquo;how much 19:19:19 for one acre of brinjal&rdquo;. There are {k("n_q")} of
them, and each must reach the right expert. In a university a <b>researcher</b> has {k("n_abs")} abstracts on crop disease, soil health,
irrigation, pest management, crop yield and millets, about {k("abs_words")} words each, and wants to know what they say. Neither can read
everything. This session asks: <b>how far can a computer get by counting words?</b></p>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div><b>Natural language processing</b> (NLP) is the part of computing that works
with human language: reading it, sorting it, finding things in it, translating it and writing it. <b>Text mining</b> is NLP used to turn a large
collection of documents into numbers and patterns a person can act on: which desk, which papers, which topics, which trends. Today's tools are
counting tools; Session 2 adds Transformers, which model meaning in context.</div>
<div class="box bio"><div class="box-title">The data in this session</div>{k("n_q")} farmer messages in 7 classes: <b>synthetic</b> teaching data
written from phrasing templates inspired by Kisan Call Centre query categories (no real farmer's message is used); {k("pct_codemix")} % mix
Kannada words in Latin script into English. {k("n_abs")} <b>real</b> abstracts from OpenAlex, open access under Creative Commons licences,
160 per search query, 2010-2026. The &ldquo;topic&rdquo; of an abstract is the query that found it, not an expert label.</div>
</div>
<div>
<table class="plain tasks"><thead><tr><th>Task</th><th>Agricultural example</th><th>Counting method (today)</th></tr></thead><tbody>
<tr><td>Classify</td><td>send a farmer's message to the pest, scheme or weather desk</td><td>TF-IDF + logistic regression (A6)</td></tr>
<tr><td>Search</td><td>find abstracts on finger-millet blast resistance</td><td>TF-IDF + cosine (A5)</td></tr>
<tr><td>Extract</td><td>pull crop, pest, dose and village out of a message</td><td>word lists, patterns (regular expressions)</td></tr>
<tr><td>Summarise</td><td>a one-paragraph digest of 40 field reports</td><td>pick the highest-scoring sentences</td></tr>
<tr><td>Translate</td><td>an English advisory into Kannada</td><td>(needs neural translation models; Session 2)</td></tr>
<tr><td>Generate</td><td>draft a reply for the expert to check</td><td>(needs language models; Session 2)</td></tr>
<tr><td>Topics, trends</td><td>what 960 papers are about; what is rising</td><td>NMF, mention counts per year (A7)</td></tr>
</tbody></table>
<p class="small">A short history: hand-written rules (1960s-80s) → statistical counting (1990s-2000s, this session) → neural word vectors (2013) →
Transformers (2017) → large language models (2020s). Counting methods are old, fast and transparent, and still the first baseline to beat.</p>
</div></div>
{F("pipeline", "The text-mining pipeline: click a box or press Play")}
</section>

<section id="t-clean">
<h2>A2 · Text cleaning is task-specific</h2>
<p>Before counting, the computer must decide <b>what a word is</b>. Each cleaning step makes the vocabulary smaller and the counts denser, and
each can destroy something a particular task needs. There is no universal recipe; there is a ladder of choices, and you climb only as high as
your task allows.</p>
<table class="plain wide"><thead><tr><th>Step</th><th>What it does</th><th>What it can destroy (our data)</th></tr></thead><tbody>
<tr><td><b>Tokenisation</b></td><td>splits text into tokens (words, numbers, punctuation)</td><td>a pattern of a-z letters splits Kannada at every vowel sign</td></tr>
<tr><td><b>Lower-casing</b></td><td>Ragi, RAGI, ragi → ragi</td><td>rarely harmful; acronyms such as DAP and IPM become ordinary words</td></tr>
<tr><td><b>Punctuation</b></td><td>removes or spaces out . , ? : -</td><td>&ldquo;19:19:19&rdquo; (a fertilizer grade) becomes &ldquo;19 19 19&rdquo;; PM-KISAN becomes &ldquo;pm kisan&rdquo;</td></tr>
<tr><td><b>Numbers</b></td><td>drops pure digits</td><td>doses, grades, areas (&ldquo;2 acre&rdquo;), years</td></tr>
<tr><td><b>Stop words</b></td><td>drops very common words (the, of, is)</td><td>scikit-learn's {len(DATA['stop'])}-word list also removes <i>not, no, never, without, top, less, more, system</i></td></tr>
<tr><td><b>Stemming</b></td><td>cuts endings by rules: irrigated, irrigating → irrig</td><td>makes non-words, merges organic and organization (both &ldquo;organ&rdquo;)</td></tr>
<tr><td><b>Lemmatisation</b></td><td>dictionary form: varieties → variety, irrigated → irrigate</td><td>needs a dictionary per language; slower</td></tr>
</tbody></table>
<div class="grid2">
<div>
<div class="box stat"><div class="box-title">Real numbers, the cleaning ladder (Notebook, section 2)</div>On the {k("n_q")} farmer messages the vocabulary
falls from <b>{k("voc0")}</b> distinct &ldquo;words&rdquo; (split on spaces) to {k("voc1")} (lower-case), {k("voc2")} (punctuation), {k("voc3")}
(numbers), {k("voc4")} (stop words) and <b>{k("voc5")}</b> after Porter stemming: {k("voc_drop")} % fewer columns. The fertilizer grade 19:19:19 and
the &ldquo;top&rdquo; of &ldquo;top dressing&rdquo; are lost on the way.</div>
<div class="box warn"><div class="box-title">The negation trap</div>After stop-word removal, &ldquo;this ragi variety is <b>not</b> resistant to blast&rdquo;
and &ldquo;this ragi variety is resistant to blast&rdquo; give the same tokens; so do &ldquo;<b>no</b> infestation of stem borer was seen&rdquo; and
&ldquo;infestation of stem borer was seen&rdquo;. In our abstracts {k("abs_neg_pct")} % contain <i>not, no, without</i> or <i>never</i>. Remove stop
words for search if you like; for meaning, keep the negations.</div>
</div>
<div>
<div class="box bio"><div class="box-title">Kannada, Unicode and code-mixing</div>
<p>Kannada letters are followed by vowel signs and the virama; Unicode calls these <i>marks</i>, not letters. For the message
<span class="kn">ರಾಗಿಗೆ ಯಾವ ಗೊಬ್ಬರ ಹಾಕಬೇಕು?</span> (which fertiliser should I apply to ragi?):</p>
<ul><li>&ldquo;keep a-z only&rdquo; cleaning leaves <b>{k("kn_ascii_n")}</b> tokens;</li>
<li>scikit-learn's default token pattern keeps {k("kn_sklearn_n")} fragments (<span class="kn">{k("kn_sklearn_tokens")}</span>);</li>
<li>splitting on spaces and removing punctuation keeps all <b>{k("kn_unicode_n")}</b> words.</li></ul>
<p>The same syllable can also be stored pre-composed or as base + sign ({k("kn_len")} vs {k("kn_len_nfd")} code points for this message):
apply <b>Unicode NFC normalisation</b> first. Messages typed in Latin letters (&ldquo;ragi ge yava gobbara kodbeku&rdquo;) pass English stop lists
untouched and are spelt many ways; character n-grams or subword tokenisers (Session 2) cope better.</p></div>
</div></div>
<div class="grid2">
{myth("Stemming finds the root of a word.", "A stemmer applies suffix rules. Porter turns irrigation into <i>irrig</i>, varieties into <i>varieti</i>, leaves <i>fisher</i> as <i>fisher</i> (it does not become <i>fish</i>) and merges <i>organic</i> with <i>organization</i>. A lemmatiser returns dictionary words instead.")}
{myth("Clean text means letters a-z only.", "That deletes every Kannada, Hindi or Tamil word. Normalise to NFC, keep all scripts, and remove only what your task does not need.")}
</div>
<p>Try it: the <a href="#c-clean">C1 cleaning-ladder explorer</a> lets you switch each step on and off for any message and watch the vocabulary of all
704 messages change.</p>
{F("cleaning", "Choosing cleaning steps by task")}
</section>

<section id="t-count">
<h2>A3 · Counting: vocabulary, Zipf's law, bag of words, n-grams</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>The <b>vocabulary</b> is the list of distinct tokens. A <b>bag of words</b> describes a
document by how often each vocabulary word occurs in it, forgetting the order. Stack one row per document and you have the <b>document-term
matrix</b> (DTM). <b>n-grams</b> are runs of <i>n consecutive</i> tokens: &ldquo;drip irrigation&rdquo; is a bigram, &ldquo;soil organic carbon&rdquo;
a trigram. They bring back a little word order at the cost of many more columns.</div>
<div class="formula">DTM X ∈ ℕ<sup>n × V</sup>, &nbsp; x<sub>ij</sub> = count of word j in document i
<small>n documents, V vocabulary words. Almost all x<sub>ij</sub> are 0, so X is stored as a sparse matrix.</small></div>
<div class="formula">Zipf's law: frequency of the word of rank r ≈ C / r<sup>s</sup>, s ≈ 1
<small>On log-log axes a straight line of slope about −1.</small></div>
<div class="box stat"><div class="box-title">Real numbers, 960 abstracts</div>{k("n_tokens_abs")} tokens but only {k("vocab_abs")} distinct words. The
100 most frequent words make up <b>{k("top100_share")} %</b> of the text; <b>{k("hapax_pct")} %</b> of the words occur only once; fitted Zipf slope
{k("zipf_slope")}. The unigram DTM has {k("dtm_cols1")} columns, of which only {k("dtm_dense1")} % of cells are non-zero; bigrams give
{k("dtm_cols2")} columns, trigrams {k("dtm_cols3")} ({k("tri_once")} % of trigrams occur once). Most frequent bigrams: &ldquo;{k("bi1")}&rdquo;,
&ldquo;{k("bi2")}&rdquo;, &ldquo;{k("bi3")}&rdquo;.</div>
</div>
<div>
<div id="th-zipf" class="plot short"></div>
<table class="plain wide"><thead><tr><th>Setting (CountVectorizer)</th><th>What it controls</th></tr></thead><tbody>
<tr><td><code>ngram_range=(1, 2)</code></td><td>words and bigrams</td></tr>
<tr><td><code>min_df=3</code>, <code>max_df=0.5</code></td><td>drop terms in fewer than 3 documents (too rare to learn from) or in more than half (too common)</td></tr>
<tr><td><code>binary=True</code></td><td>1/0 presence instead of counts</td></tr>
<tr><td><code>stop_words</code>, <code>lowercase</code>, <code>token_pattern</code> / <code>tokenizer</code></td><td>the cleaning of A2</td></tr>
</tbody></table>
</div></div>
<div class="grid2">
{myth("n-grams are any combinations of words.", "They are <i>consecutive</i> runs. &ldquo;not resistant&rdquo; is a bigram of &ldquo;variety is not resistant&rdquo;; &ldquo;variety resistant&rdquo; is not. (But if stop words are removed first, as scikit-learn does, new never-adjacent pairs appear.)")}
{myth("A bag of words understands the sentence.", "It ignores order: &ldquo;rain after sowing&rdquo; and &ldquo;sowing after rain&rdquo; have the same bag. Counting is a strong baseline for sorting documents, not a model of language.")}
</div>
<p>Try it: <a href="#c-ngram">C3 n-gram slider</a> and <a href="#c-tfidf">C2 matrix builder</a>.</p>
{F("dtm", "From documents to a document-term matrix")}
</section>

<section id="t-tfidf">
<h2>A4 · TF-IDF, properly</h2>
{method_box("A word tells you a lot about a document if it is <b>frequent in that document</b> and <b>rare in the others</b>. TF-IDF multiplies the two ideas and then scales every document to the same length, so a long abstract does not win just by being long.",
            "tf(t, d) = count of term t in document d<br>idf(t) = ln((1 + n) / (1 + df(t))) + 1<br>w(t, d) = tf × idf, &nbsp; then w<sub>d</sub> ← w<sub>d</sub> / ‖w<sub>d</sub>‖<sub>2</sub>"
            "<small>n = number of documents, df(t) = documents containing t. This is scikit-learn's default (smooth_idf=True, norm='l2'). The textbook idf ln(n/df) gives 0 to a term found in every document and fails for df = 0.</small>",
            "<b>sublinear_tf</b> (1 + ln tf), <b>min_df / max_df</b>, <b>ngram_range</b>, <b>stop_words</b>, <b>norm</b>. Fit on the training documents only; <code>transform</code> new ones.",
            "Search, clustering, topic models, and as features for a linear classifier: the strong, cheap baseline for any text task.",
            "Fitting the vectorizer on all documents, test set included: the test words' idf leaks into training. Put the vectorizer in a Pipeline.")}
<h3>A worked example with four sentences</h3>
<p>Four short agricultural sentences, n = 4: d1 &ldquo;{TINY["docs"][0]}&rdquo;, d2 &ldquo;{TINY["docs"][1]}&rdquo;, d3 &ldquo;{TINY["docs"][2]}&rdquo;,
d4 &ldquo;{TINY["docs"][3]}&rdquo;. Counts, document frequencies and idf:</p>
{tiny_table("count")}
<p>&ldquo;blast&rdquo; is in 2 sentences: idf = ln(5/3) + 1 = <b>{k("idf_blast")}</b>. &ldquo;variety&rdquo; is in 1: idf = ln(5/2) + 1 = <b>{k("idf_variety")}</b>.
Multiply each count by its idf; the length of d1's vector is then {k("d1_norm")}; divide by it. The final TF-IDF matrix (each row has length 1):</p>
{tiny_table("tfidf")}
<div class="grid2">
<div class="box stat"><div class="box-title">Hand computation = scikit-learn</div>The notebook computes this table by hand with NumPy and compares it with
<code>TfidfVectorizer()</code>: the largest difference is {k("tiny_max_diff")} (rounding noise). In d1 &ldquo;blast&rdquo; weighs {k("w_d1_blast")}; the rarer
&ldquo;reduces&rdquo; weighs more. The <a href="#c-tfidf">C2 explorer</a> recomputes it live as you edit the sentences; the page test checks that its
numbers equal scikit-learn's.</div>
{myth("TF-IDF is the word frequency.", "It is a <b>weighting</b> of counts: count × idf, scaled to unit length. The same word gets different weights in different collections, because idf depends on all the documents.")}
</div>
{F("tfidf", "TF-IDF step by step")}
</section>

<section id="t-search">
<h2>A5 · Similarity and search</h2>
{method_box("Turn the query into a TF-IDF vector with the same vectorizer and rank the documents by the angle between vectors. A small angle = the same words in similar proportions. Because the rows have length 1, the cosine is just the dot product, and searching 960 abstracts is one matrix product.",
            "cos(q, d) = q · d / (‖q‖ ‖d‖) = Σ<sub>t</sub> q<sub>t</sub> d<sub>t</sub> &nbsp; (unit vectors)"
            "<small>Between 0 and 1 for TF-IDF vectors (no negative weights). Euclidean distance would punish long documents; cosine ignores length.</small>",
            "The vectorizer (words, bigrams, stop words), the number of hits k. Search engines use the related <b>BM25</b> score, which also saturates repeated words and corrects for document length.",
            "Finding documents that share the query's words: literature screening, finding similar farmer messages, de-duplicating reports.",
            "Trusting the ranked list as complete. Scores are relative; a list is returned even when nothing relevant exists, and synonyms are invisible.")}
<div class="box stat"><div class="box-title">Real numbers, Notebook section 7</div>&ldquo;drip irrigation water saving&rdquo; finds &ldquo;{k("drip_top")}&rdquo;
(cosine {k("drip_top_cos")}) and more irrigation papers. &ldquo;finger millet blast resistance&rdquo; finds the one millet abstract that mentions
blast-resistant finger millet (cosine {k("blast_top_cos")}), then general millet papers at {k("blast_second_cos")}: only {k("n_blast_abs")} of 960
abstracts mention blast. {k("n_finger")} abstracts say &ldquo;finger millet&rdquo;, {k("n_ragi")} say &ldquo;ragi&rdquo;, and {k("n_ragi_only")} say
&ldquo;ragi&rdquo; but never &ldquo;finger millet&rdquo;: keyword search cannot know they are one crop.</div>
{F("search", "Keyword search with TF-IDF and cosine similarity")}
</section>

<section id="t-classify">
<h2>A6 · Text classification, macro-F1 and the leakage lesson</h2>
{method_box("Give the model messages whose desk is known. It learns one weight per n-gram and desk: &ldquo;spray&rdquo; and &ldquo;fungicide&rdquo; push towards disease, &ldquo;mandi&rdquo; and &ldquo;price&rdquo; towards market. A new message's TF-IDF vector is scored against every desk and the scores are turned into probabilities.",
            "P(desk k | x) = exp(w<sub>k</sub>·x + b<sub>k</sub>) / Σ<sub>j</sub> exp(w<sub>j</sub>·x + b<sub>j</sub>)"
            "<small>Multinomial logistic regression (softmax) on the TF-IDF vector x; weights fitted by penalised maximum likelihood.</small>",
            "<b>C</b> (inverse penalty: larger = less regularisation), <b>class_weight</b> for unbalanced desks, the vectorizer's n-grams. Alternatives: naive Bayes, linear SVM.",
            "Always, as the first baseline. It trains in seconds, its weights can be read, and on many tasks it is hard to beat by much.",
            "Reporting accuracy on a random split of near-duplicate texts, building the vocabulary on all data, or choosing settings on the test set.")}
<div class="grid2">
<div>
<div class="formula">precision = TP / (TP + FP), &nbsp; recall = TP / (TP + FN)<br>F1 = 2 · precision · recall / (precision + recall)<br>
macro-F1 = average of the per-class F1 values
<small>Every desk counts equally, so a desk the model ignores (here: scheme) pulls the score down even if it is small.</small></div>
<p>The <b>confusion matrix</b> shows, for each true desk (row), where its messages went (columns): the errors have a pattern, and the pattern tells you
what to fix. Read the misclassified messages themselves, not only the score.</p>
</div>
<div id="th-cov" class="plot short"></div>
</div>
<div class="leak">
<h3>The leakage lesson: the same model, two tests</h3>
<div class="grid2">
<div><div class="big">{k("f1_random")} → {k("f1_tpl")}</div>macro-F1 on a random split → on phrasings the model has never seen</div>
<div><p>The {k("n_q")} messages were written from 88 phrasing templates. A <b>random split</b> puts messages of the same template into training
and test: {k("tpl_seen_pct")} % of the test messages share a template with training, and the median test message has a near-copy in training
(similarity {k("nn_random_med")}). The honest split in <code>farmer_queries_split.csv</code> holds out <b>whole templates</b> ({k("n_tpl_test")} of 88):
median similarity {k("nn_tpl_med")}, macro-F1 <b>{k("f1_tpl")}</b>, accuracy {k("acc_tpl")} %. A helpline gets new phrasings every day: report the second
number.</p></div></div>
<p>The chart above shows the consequence for decisions. On the random split, answering only when the model's top probability is at least
τ = {k("tau")} covers {k("cov_rnd")} % of messages at {k("acc_rnd")} % accuracy: we would switch the experts off. On new phrasings the same rule covers
{k("cov_tpl")} % at {k("acc_tpl_tau")} %. The worst desk, <b>{k("worst_class")}</b>, reaches only {k("worst_recall")} % recall. Hold out whatever will be
new when the model is used: phrasings, farmers, villages, seasons, years.</p>
</div>
<div class="grid2">
{myth("The test score is high, so the model works.", "Only if nothing about the test set leaked into training: no near-duplicates, no vocabulary or idf fitted on test data, no settings chosen by looking at the test score, no accuracy measured on the training data.")}
<div class="box teach"><div class="box-title">For the trainer</div>Ask the room to guess the unseen-phrasing score before revealing it. Then ask where the same leak
hides in their own data: the same plant photographed twice, the same farm in two years, the same village's survey in train and test.</div>
</div>
{F("classify", "Text classification with an honest test")}
</section>

<section id="t-topics">
<h2>A7 · Topics and trends (and the hashing trick)</h2>
{method_box("A topic model finds groups of words that tend to occur in the same documents, without any labels. <b>NMF</b> (non-negative matrix factorisation) writes the TF-IDF matrix as documents × topics times topics × words. <b>LDA</b> (latent Dirichlet allocation) does the same job with a probability model on raw counts: each document is a mixture of topics, each topic a distribution over words.",
            "X (n × V) ≈ W (n × k) · H (k × V), &nbsp; W, H ≥ 0<br>minimise ‖X − WH‖<sub>F</sub><sup>2</sup>"
            "<small>Row k of H = topic k's word weights; row i of W = how much of each topic document i contains.</small>",
            "<b>k</b> (number of topics: a choice, compare several), the stop words (remove words common to all science, such as &lsquo;study&rsquo;, &lsquo;results&rsquo;), min_df / max_df, random_state.",
            "A first map of a literature, of extension reports or of open survey answers; then read documents from each topic.",
            "Treating the topics as discovered truth. The number of topics and their names are ours; different k give different, equally valid maps.")}
<div class="grid2">
<div class="box stat"><div class="box-title">Real numbers, NMF with k = 6</div>Without seeing the labels, NMF finds six word groups that line up with the six
search queries: {k("nmf_purity")} % of abstracts fall in the matching topic. The C4 explorer lists the topics' top words.</div>
<div class="box warn"><div class="box-title">Keyword trends need denominators and a defined sample</div>&ldquo;deep learning&rdquo; is in {k("dl_early")} % of
the 2010-17 abstracts and {k("dl_late")} % of the 2024-26 ones. But this is a query-based sample: crop-disease abstracts are {k("cd_early")} % of 2010-17
and {k("cd_late")} % of 2024-26, and they mention deep learning far more often ({k("dl_cd_late")} % vs {k("dl_other_late")} % for the others). Part of the
&ldquo;trend&rdquo; is who was sampled.</div>
</div>
<div class="grid2">
<div><div class="formula">hashing trick: column(w) = h(w) mod N
<small>No vocabulary to store; new words still get a column. With N smaller than the vocabulary, different words share a column.</small></div></div>
{myth("Hashing gives every word its own column.", f"A hash is not a unique code. Among the {k('farmer_vocab_n')} distinct words of the farmer messages, {k('coll_small')} share one of 256 columns with another word; with 2<sup>20</sup> columns (scikit-learn's default) {k('coll_big')} do. Collisions are rare only when N is much larger than the vocabulary.")}
</div>
{F("topics", "Topics with NMF, and keyword trends")}
</section>

<section id="t-vectors">
<h2>A8 · Meaning from neighbours: word vectors, and their limit</h2>
<p>&ldquo;You shall know a word by the company it keeps&rdquo; (Firth 1957). The <b>distributional hypothesis</b> (Harris 1954) says that words used in
similar contexts have similar meanings. <i>Ragi</i> and <i>finger millet</i> are different strings, but both sit next to <i>grain</i>, <i>calcium</i>,
<i>sowing</i> and <i>Karnataka</i>. A word vector turns that company into numbers.</p>
{method_box("word2vec (Mikolov et al. 2013) slides a window over running text. <b>Skip-gram</b> learns to predict the words around a centre word; <b>CBOW</b> learns to predict the centre word from the words around it. The network is shallow: one projection layer, which is just a lookup table with one row per word. After training, that row is the word's vector.",
            "skip-gram: maximise Σ<sub>t</sub> Σ<sub>−c ≤ j ≤ c, j ≠ 0</sub> log P(w<sub>t+j</sub> | w<sub>t</sub>)<br>P(o | c) = exp(u<sub>o</sub>·v<sub>c</sub>) / Σ<sub>w</sub> exp(u<sub>w</sub>·v<sub>c</sub>)"
            "<small>v = centre (input) vectors, u = context (output) vectors; in practice the sum over the vocabulary is replaced by negative sampling.</small>",
            "<b>vector size</b> (100-300), <b>window c</b> (2-10), <b>min_count</b> (rare words get no vector), negative samples, epochs.",
            "Similar-word lists, query expansion (ragi → finger millet), features for small classifiers when no Transformer is available.",
            "Expecting one vector to hold every meaning of a word, or a vector for a word never seen in training.")}
<div class="grid2">
<div>
<table class="plain wide"><thead><tr><th>Centre word (window c = 2)</th><th>(centre, context) training pairs</th></tr></thead><tbody>
<tr><td>farmers <u>apply</u> neem cake before</td><td>(apply, farmers) (apply, neem) (apply, cake)</td></tr>
<tr><td>farmers apply <u>neem</u> cake before sowing</td><td>(neem, farmers) (neem, apply) (neem, cake) (neem, before)</td></tr>
<tr><td>apply neem <u>cake</u> before sowing</td><td>(cake, apply) (cake, neem) (cake, before) (cake, sowing)</td></tr>
</tbody></table>
<div class="box stat"><div class="box-title">Real numbers, Notebook section 13</div>A count-based cousin of word2vec (co-occurrence within 4 words → PPMI → SVD to 100
dimensions) on our 960 abstracts gives millet → {k("nb_millet")}; irrigation → {k("nb_irrigation")}; drought → {k("nb_drought")}. Nobody told the
computer these words belong together. &ldquo;blast&rdquo; occurs only {k("n_blast_tok")} times: no vector at all.</div>
</div>
<div>
<div class="box warn"><div class="box-title">The limit: one vector per word</div>A static vector mixes every sense of a word. <i>Blast</i> is a rice disease in
a plant-pathology paper and an explosion in a news report; <i>lodging</i> is a fallen crop and a place to stay; <i>bank</i> is a river bank and a
loan office. word2vec gives each of them a single vector, an average of the senses. <b>Transformers</b> (Session 2) give every word a vector that
depends on the sentence it is in.</div>
{myth("GloVe is an improved word2vec.", "GloVe (Pennington et al. 2014) is a different method: a weighted least-squares factorisation of the log co-occurrence counts. Both give static vectors.")}
{myth("king − man + woman = queen shows that vectors understand.", "Such analogies work only for some relations, and the usual demonstration excludes the three input words from the answers (otherwise the nearest word is often <i>king</i> itself). Misspellings and unseen words get no word2vec vector; subword models (fastText, WordPiece) handle them.")}
</div></div>
{F("word2vec", "word2vec: from a sliding window to word vectors")}
<div class="box key"><div class="box-title">Bridge to Session 2</div>Everything in this session counted strings: <i>ragi</i> and <i>finger millet</i> were
different columns, <i>bandilla</i> meant nothing, &ldquo;not resistant&rdquo; was one stop word away from &ldquo;resistant&rdquo;, and a classifier that
looked excellent on a random split scored {k("f1_tpl")} on new phrasings. Session 2 replaces counts with contextual vectors and asks how much of
that gap they close.</div>
</section>
</div>
'''

PLAN = f'''
<div class="grid2">
<table class="plain plan"><thead><tr><th>Minutes</th><th>Activity</th></tr></thead><tbody>
<tr><td colspan="2"><b>Theory (Part A) · 25 min</b></td></tr>
<tr><td>3</td><td>A1 the two desks (helpline, literature); NLP tasks; pipeline flowchart (Play)</td></tr>
<tr><td>6</td><td>A2 cleaning ladder, negation trap, stemming vs lemmas, Kannada and NFC; C1 explorer live with a Kannada message</td></tr>
<tr><td>3</td><td>A3 vocabulary, Zipf, bag of words, n-grams; C3 n-gram slider with &ldquo;not resistant&rdquo;</td></tr>
<tr><td>4</td><td>A4 TF-IDF worked by hand on four sentences; C2 matrix builder (toggle count → TF-IDF)</td></tr>
<tr><td>2</td><td>A5 cosine similarity and keyword search; synonyms problem</td></tr>
<tr><td>4</td><td>A6 logistic regression, macro-F1, confusion matrix; <b>the leakage lesson</b> (vote before revealing)</td></tr>
<tr><td>2</td><td>A7 NMF topics, keyword trends with denominators, hashing collisions</td></tr>
<tr><td>1</td><td>A8 distributional hypothesis, word2vec, one vector per word → Session 2</td></tr>
<tr><td colspan="2"><b>Practical (Part B, Notebook 1) · 35 min</b></td></tr>
<tr><td>4</td><td>Start Python; sections 1-2: two piles of text, cleaning ladder, negation check (Exercise 1)</td></tr>
<tr><td>5</td><td>Sections 3-5: Zipf, n-grams, TF-IDF by hand = scikit-learn</td></tr>
<tr><td>5</td><td>Sections 6-7: top terms per topic, cosine search (Exercise 2); C4 explorer</td></tr>
<tr><td>9</td><td>Section 8: classifier, random vs held-out templates, confusion matrix, misclassified messages (Exercise 3)</td></tr>
<tr><td>5</td><td>Section 9: confidence threshold, coverage vs accuracy, decision (Exercise 4)</td></tr>
<tr><td>5</td><td>Sections 10-13: NMF topics (Exercise 5), keyword trend and its caveat, hashing, word vectors from co-occurrence</td></tr>
<tr><td>2</td><td>Section 14: recommendation and limitations; quiz</td></tr>
</tbody></table>
<div>
<div class="box key"><div class="box-title">Learning outcomes</div><ol class="outcomes">
<li>Name the main NLP tasks and the text-mining pipeline, and match an agricultural question to a task.</li>
<li>Choose cleaning steps by task, and explain what stop-word removal, stemming and ASCII-only cleaning destroy (negation, numbers, Kannada).</li>
<li>Build a document-term matrix with n-grams and explain Zipf's law and sparsity.</li>
<li>Compute TF-IDF by hand with scikit-learn's smoothed idf and L2 normalisation, and use cosine similarity for search.</li>
<li>Train a TF-IDF + logistic-regression classifier, report macro-F1 and a confusion matrix, and recognise leakage from a random split.</li>
<li>Turn a classifier into a decision with a confidence threshold, and judge when it should not be automated.</li>
<li>Find topics with NMF, compute keyword trends with denominators, and state the limits of word counts and static word vectors.</li></ol></div>
<div class="box teach"><div class="box-title">🎓 How to run this session</div>
Project the page. In the theory part, press <b>Play</b> on each flowchart while you talk, and use the Part C explorers where the plan says (they need no
Python). Ask participants to press <b>Start Python now</b> during A6, so Python is ready for the practical; or to open the notebook in Colab. Run the
notebook cell by cell with the room. At section 8 stop before the second score and ask for a vote: this is the moment of the session. If time is short,
skip sections 12-13 (hashing, word vectors) and Exercises 4-5; they are short reading at home. End on the recommendation and the quiz.</div>
<div class="box stat"><div class="box-title">Before the class</div>Open the page once on the projector computer with internet: Python (Pyodide) loads
from a CDN and the browser caches it. Running all notebook cells here takes about a minute including the start of Python.</div>
</div></div>
'''

EXTRA_TITLE = "Interactive explorers"
EXTRA_TOC = [("c-clean", "C1 · Cleaning ladder"), ("c-tfidf", "C2 · Bag of words and TF-IDF"), ("c-ngram", "C3 · n-gram slider"),
             ("c-topics", "C4 · Topic terms and trends")]
EXTRA = f'''
<section class="part s1" id="explorer"><div class="part-head"><span class="tag">Part C</span><h1>Interactive explorers</h1></div>
<p class="part-sub">These run in your browser without Python. Their data (the 704 messages, the stop-word list, the topic terms and the yearly
counts) were computed in Python from the course data and the executed notebook.</p>

<h2 id="c-clean">C1 · Cleaning ladder: what each step keeps and destroys</h2>
<p>Pick a message (real rows of <code>farmer_queries.csv</code> and a few teaching sentences, including one in Kannada script) or type your own. Switch
the steps on and off. The first table follows this message up the ladder; the second counts the vocabulary of <b>all 704 messages</b> after each step.
With the default steps, the counts up to &ldquo;remove stop words&rdquo; equal the notebook's ({k("voc0")} → {k("voc4")}).</p>
<div class="controls"><label class="grow">message <select id="cl-pick"></select></label></div>
<input id="cl-text" type="text" aria-label="message to clean">
<div class="checks">
<label><input type="checkbox" id="cl-nfc" checked> Unicode NFC</label>
<label class="bad"><input type="checkbox" id="cl-ascii"> ASCII-only filter (a common mistake)</label>
<label><input type="checkbox" id="cl-lower" checked> lower-case</label>
<label><input type="checkbox" id="cl-punct" checked> remove punctuation</label>
<label><input type="checkbox" id="cl-num" checked> remove numbers</label>
<label><input type="checkbox" id="cl-stop" checked> remove stop words (scikit-learn list)</label>
<label><input type="checkbox" id="cl-keepneg"> keep negations</label>
<label><input type="checkbox" id="cl-stem"> stem (simplified suffix rules, not Porter)</label>
</div>
<div id="cl-out"></div>
<p class="stats" id="cl-notes"></p>
<div id="cl-vocab"></div>
<p class="small">The stemmer here is a <b>simplified</b> teaching version (a dozen suffix rules), not the Porter stemmer of the notebook, so the
vocabulary after stemming differs slightly from the notebook's {k("voc5")}.</p>

<h2 id="c-tfidf">C2 · Bag of words and TF-IDF matrix builder</h2>
<p>Edit up to five sentences and switch between <b>binary</b>, <b>count</b>, <b>tf</b> (count ÷ words in the sentence) and <b>TF-IDF</b>
(scikit-learn defaults: smoothed idf, L2 rows). Tokens are runs of two or more letters or digits, lower-cased, as in scikit-learn (here also
keeping Kannada vowel signs). With the four default sentences the numbers equal scikit-learn's to 10<sup>−9</sup> (checked automatically when the page
is tested); compare with the tables in A4.</p>
<div class="tfin"><input id="tf-1"><input id="tf-2"><input id="tf-3"><input id="tf-4"><input id="tf-5" placeholder="(optional fifth sentence)"></div>
<div class="controls"><label><input type="radio" name="tf-mode" value="binary"> binary</label><label><input type="radio" name="tf-mode" value="count"> count</label>
<label><input type="radio" name="tf-mode" value="tf"> tf</label><label><input type="radio" name="tf-mode" value="tfidf" checked> TF-IDF</label>
<button class="btn ghost" id="tf-reset" type="button">Reset sentences</button></div>
<p class="stats" id="tf-stats"></p>
<div id="tf-out"></div>
<div class="box try"><div class="box-title">Try</div>Add the word &ldquo;grain&rdquo; to every sentence: its idf drops to the minimum and its weight almost vanishes.
Type &ldquo;not resistant finger millet variety&rdquo; as a fifth sentence and compare its cosine with d2.</div>

<h2 id="c-ngram">C3 · n-gram slider</h2>
<p>n-grams are runs of n <b>consecutive</b> tokens. Slide n and watch the list; negation words are shown in red. Tick the box to remove stop words
first, as scikit-learn does, and see &ldquo;not resistant&rdquo; disappear. The counter below scans all 704 farmer messages: the larger n, the more
distinct n-grams and the more of them occur only once (sparsity).</p>
<div class="controls"><input id="ng-text" type="text" value="This ragi variety is not resistant to blast after heavy rain" aria-label="sentence">
<label class="grow">n <input id="ng-n" type="range" min="1" max="4" value="2"> <span id="ng-n-val">2</span></label>
<label><input type="checkbox" id="ng-stop"> remove stop words first</label></div>
<div id="ng-out" style="margin:8px 0 6px"></div>
<p class="stats" id="ng-stats"></p>

<h2 id="c-topics">C4 · Topic terms and keyword trends in 960 abstracts</h2>
<p>Left: the terms with the highest mean TF-IDF weight among the abstracts found by each search query (Notebook section 6). Right: the share of each
year's abstracts that mention a term (Notebook section 11); grey bars show how many abstracts each year has.</p>
<div class="controls"><label>search query <select id="tt-topic"></select></label></div>
<div id="tt-kw"></div>
<div class="grid2"><div id="c4a" class="plot"></div><div id="c4b" class="plot"></div></div>
<div class="box warn"><div class="box-title">Read the trend with care</div>The abstracts were chosen by OpenAlex relevance for six queries, not sampled
from the literature. Early years have few abstracts (one paper moves the share by several points), and the mix of queries changes over time
(crop-disease abstracts: {k("cd_early")} % of 2010-17, {k("cd_late")} % of 2024-26). A rising line can be a sampling effect.</div>
<h3>The six NMF topics (Notebook section 10, k = 6)</h3>
<table class="plain wide"><tbody id="tt-nmf"></tbody></table>
</section>
'''

DATA_FILES = ["farmer_queries.csv", "farmer_queries_split.csv", "agri_abstracts.csv"]
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "nltk"]
MICROPIP = []
SCRIPTS = ["s1_data.js", "s1_flows.js", "s1_explorer.js"]
GA = ("GA_Session1_Text_Mining.png", "Graphical abstract, Session 1: cleaning, counting, TF-IDF search, the leakage lesson, confidence routing and topics. Click for the full-size PNG.")
FILES_TABLE = [
    ("farmer_queries.csv", "704 <b>synthetic</b> farmer messages (teaching data written from phrasing templates inspired by Kisan Call Centre query "
                           "categories; no real messages): query, label (7 desks: disease, fertilizer, irrigation, market, pest, scheme, weather), "
                           "template_id. " + f"{K1.get('pct_codemix', '…')} % are Kannada-English code-mixed in Latin script."),
    ("farmer_queries_split.csv", "The honest split: template_id, test (True = the whole phrasing template is held out for testing; "
                                 f"{K1.get('n_tpl_test', '…')} of {K1.get('n_tpl_all', '…')} templates). Drop duplicate rows before merging."),
    ("agri_abstracts.csv", "960 real abstracts from OpenAlex, open access under Creative Commons licences (licence per row), 160 per search "
                           "query (crop disease, soil health, irrigation, pest management, crop yield, millets), 2010-2026: topic, title, year, "
                           "doi, journal, license, abstract."),
]
REFERENCES = '''
<li>Harris Z.S. (1954) Distributional structure. <em>Word</em> 10: 146-162. Firth J.R. (1957) A synopsis of linguistic theory 1930-1955. In <em>Studies in Linguistic Analysis</em>, 1-32. Blackwell, Oxford.</li>
<li>Zipf G.K. (1949) <em>Human Behavior and the Principle of Least Effort</em>. Addison-Wesley, Cambridge MA.</li>
<li>Spärck Jones K. (1972) A statistical interpretation of term specificity and its application in retrieval. <em>Journal of Documentation</em> 28: 11-21.</li>
<li>Salton G., Buckley C. (1988) Term-weighting approaches in automatic text retrieval. <em>Information Processing &amp; Management</em> 24: 513-523.</li>
<li>Porter M.F. (1980) An algorithm for suffix stripping. <em>Program</em> 14: 130-137.</li>
<li>Manning C.D., Raghavan P., Schütze H. (2008) <em>Introduction to Information Retrieval</em>. Cambridge University Press.</li>
<li>Robertson S., Zaragoza H. (2009) The probabilistic relevance framework: BM25 and beyond. <em>Foundations and Trends in Information Retrieval</em> 3: 333-389.</li>
<li>Jurafsky D., Martin J.H. <em>Speech and Language Processing</em>, 3rd edition draft (online, Stanford University).</li>
<li>Lee D.D., Seung H.S. (1999) Learning the parts of objects by non-negative matrix factorization. <em>Nature</em> 401: 788-791.</li>
<li>Blei D.M., Ng A.Y., Jordan M.I. (2003) Latent Dirichlet allocation. <em>Journal of Machine Learning Research</em> 3: 993-1022.</li>
<li>Weinberger K., Dasgupta A., Langford J., Smola A., Attenberg J. (2009) Feature hashing for large scale multitask learning. <em>Proc. ICML 2009</em>, 1113-1120.</li>
<li>Kaufman S., Rosset S., Perlich C., Stitelman O. (2012) Leakage in data mining: formulation, detection, and avoidance. <em>ACM Transactions on Knowledge Discovery from Data</em> 6(4): 15.</li>
<li>Mikolov T., Chen K., Corrado G., Dean J. (2013) Efficient estimation of word representations in vector space. arXiv:1301.3781. Mikolov T., Sutskever I., Chen K., Corrado G., Dean J. (2013) Distributed representations of words and phrases and their compositionality. <em>NeurIPS</em> 26.</li>
<li>Pennington J., Socher R., Manning C.D. (2014) GloVe: global vectors for word representation. <em>Proc. EMNLP 2014</em>, 1532-1543.</li>
<li>Levy O., Goldberg Y., Dagan I. (2015) Improving distributional similarity with lessons learned from word embeddings. <em>Transactions of the ACL</em> 3: 211-225.</li>
<li>Bojanowski P., Grave E., Joulin A., Mikolov T. (2017) Enriching word vectors with subword information. <em>Transactions of the ACL</em> 5: 135-146.</li>
<li>The Unicode Consortium. Unicode Standard Annex #15: Unicode Normalization Forms.</li>
<li>Priem J., Piwowar H., Orr R. (2022) OpenAlex: a fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833. (Source of the 960 abstracts; each under its article's Creative Commons licence.)</li>
<li>Pedregosa F. et al. (2011) Scikit-learn: machine learning in Python. <em>Journal of Machine Learning Research</em> 12: 2825-2830. Bird S., Klein E., Loper E. (2009) <em>Natural Language Processing with Python</em>. O'Reilly (NLTK). Open-source tools: scikit-learn, NLTK, pandas, matplotlib; Pyodide (in-browser Python); Plotly.js.</li>
'''


def glance(keys):
    a = keys.get("1", {})
    if not a:
        return ""
    return f'''<div class="glance">
 <div class="stat-tile"><div class="num">{a["f1_random"]} → {a["f1_tpl"]}</div><div class="lbl">macro-F1 of the same farmer-message classifier: random split → phrasings it has never seen (the leakage lesson)</div></div>
 <div class="stat-tile"><div class="num">{a["cov_tpl"]} % at {a["acc_tpl_tau"]} %</div><div class="lbl">messages answered automatically at confidence ≥ {a["tau"]}, and their accuracy, on new phrasings (random split: {a["cov_rnd"]} % at {a["acc_rnd"]} %)</div></div>
 <div class="stat-tile"><div class="num">{a["voc0"]} → {a["voc5"]}</div><div class="lbl">vocabulary of 704 messages up the cleaning ladder, losing "not", "top" and 19:19:19 on the way</div></div>
 <div class="stat-tile"><div class="num">{a["hapax_pct"]} %</div><div class="lbl">of the {a["vocab_abs"]} distinct words in 960 abstracts occur only once; the top 100 words are {a["top100_share"]} % of the text</div></div>
 <div class="stat-tile"><div class="num">{a["nmf_purity"]} %</div><div class="lbl">of abstracts fall in the NMF topic that matches their search query (6 topics, no labels used)</div></div>
 <div class="stat-tile"><div class="num">{a["n_ragi"]} vs {a["n_finger"]}</div><div class="lbl">abstracts saying "ragi" vs "finger millet": keyword search cannot see synonyms</div></div>
</div>'''
