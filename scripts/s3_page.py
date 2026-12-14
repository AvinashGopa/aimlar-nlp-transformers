"""Case studies (s3) page configuration: theory (Part A), session plan, Part C explorers, references.

Numbers on the page come from results/s3_nb{1,2,3}_keys.json, written when the notebooks are executed
(common/nbbuild.py s3). Importing this module also refreshes docs/assets/s3_data.js (scripts/s3_export.py).
"""
from s3_export import export

KEYS_ALL, _ = export()
K1, K2, K3 = KEYS_ALL["1"], KEYS_ALL["2"], KEYS_ALL["3"]


def k1(name):
    return K1.get(name, "…")


def k2(name):
    return K2.get(name, "…")


def k3(name):
    return K3.get(name, "…")


def F(name, caption):
    return f'<div class="flow-widget" data-flow="{name}" data-caption="{caption}"></div>'


META = {"ho": "s3", "label": "Case studies", "id": "s3", "title": "NLP for agricultural decisions", "short": "NLP case studies",
        "page": "cases.html",
        "lead": "Three end-to-end case studies, each a Google Colab notebook: routing farmers' helpline messages to the right expert desk, "
                "mining 960 research abstracts for a review, and answering extension questions from the literature with retrieval-augmented "
                "generation. Each case ends with a decision, a threshold where a person takes over, and an honest list of limitations."}

THEORY_TOC = [
    ("t-judge", "A1 · Judging an NLP system"), ("t-cs1", "A2 · Case 1: helpline triage"),
    ("t-cs2", "A3 · Case 2: literature mining"), ("t-cs3", "A4 · Case 3: ask the literature (RAG)"),
    ("t-deploy", "A5 · From case study to service"),
]

STYLE = '''<style>
.s3 table.plain td,.s3 table.plain th{vertical-align:top}
.s3 .methods-wrap{overflow-x:auto}
.s3 table.methods{font-size:13.5px}
.s3 table.methods td:first-child{font-weight:600;white-space:nowrap}
.s3 table.scen td:first-child{font-weight:600;width:150px}
.s3 .formula small{display:block;color:#5D6D75;font-size:12.5px;margin-top:3px}
.s3 .kn{font-family:"Noto Sans Kannada","Tunga","Kannada Sangam MN",system-ui,sans-serif}
.s3 .ex-row{display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:14px;margin:8px 0}
.s3 .ex-row select,.s3 .ex-row input[type=text]{font-size:14px;padding:3px 6px}
.s3 .ans{border-left:3px solid #8a979e;padding:8px 12px;margin:8px 0;background:#fff;font-size:14.5px;line-height:1.6}
.s3 .ans .sent{padding:1px 2px}
.s3 .f-supported{background:#E7F4F1}
.s3 .f-weak{background:#FFF4D6}
.s3 .f-none{background:#FBE9E4}
.s3 td.nowrap{white-space:nowrap}
.s3 .ans .cite{font-weight:700;color:#1F5C8B}
.s3 .legend-row{font-size:12.5px;color:#5D6D75;margin:4px 0 10px}
.s3 .legend-row span{padding:1px 6px;margin-right:8px}
.s3 .verdict{display:inline-block;padding:2px 10px;font-weight:700;border:1px solid}
.s3 .verdict.ok{color:#1F7A6E;border-color:#1F7A6E}
.s3 .verdict.no{color:#B03A2E;border-color:#B03A2E}
.s3 .scorebar{display:inline-block;height:9px;background:#1F5C8B;vertical-align:middle;margin-right:6px}
.s3 #c2-info{min-height:44px;font-size:14px;border-top:1px solid #dfe5e8;padding-top:6px}
.s3 .plot.tall{height:520px}
</style>'''


def methods_table(rows):
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td><td>{f}</td></tr>" for a, b, c, d, e, f in rows)
    return ('<div class="methods-wrap"><table class="plain wide methods"><thead><tr><th>Method</th><th>In plain words</th><th>Key formula</th>'
            f'<th>Main settings</th><th>Use it when</th><th>Common mistake</th></tr></thead><tbody>{body}</tbody></table></div>')


def scenario(who, problem, decision, data):
    return (f'<table class="plain scen"><tbody><tr><td>Who</td><td>{who}</td></tr><tr><td>Problem</td><td>{problem}</td></tr>'
            f'<tr><td>Decision</td><td>{decision}</td></tr><tr><td>Data</td><td>{data}</td></tr></tbody></table>')


THEORY = STYLE + f'''
<div class="s3">
<section id="t-judge">
<h2>A1 · How to judge an NLP system before trusting it</h2>
<p>A vendor, a student or a colleague shows you a model with "97 % accuracy". Before it touches a farmer's message, six questions decide
whether that number means anything. The three case studies on this page are built around them.</p>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">1 · Held-out evaluation, split by group</div>Test on examples the model has never seen, and
hold out <b>whole groups</b> (phrasing templates, farmers, districts, years), not single rows. In Case 1 the same TF-IDF model scores
macro-F1 <b>{k1("f1_random")}</b> on a random split of the messages and <b>{k1("f1_honest")}</b> on phrasing it has never seen: {k1("shared_tpl")} % of the
random test messages had a near-twin in training.</div>
<div class="box warn"><div class="box-title">2 · Leakage</div>Anything fitted or chosen on test data leaks: the vocabulary, the scaler, the
best epoch, the threshold. In the case studies the fine-tuning recipe is fixed in advance and the threshold is chosen on training data
(cross-validation over templates), then checked once on the test set.</div>
<div class="formula">F1<sub>k</sub> = 2·P<sub>k</sub>·R<sub>k</sub> / (P<sub>k</sub> + R<sub>k</sub>) &nbsp;·&nbsp; macro-F1 = (1/K) Σ<sub>k</sub> F1<sub>k</sub>
<small>P<sub>k</sub> = precision (of the messages sent to desk k, the share that belong there); R<sub>k</sub> = recall (of desk k's messages, the share found).
Every class counts equally, so a desk the model ignores pulls the score down even if it is small.</small></div>
<div class="box stat"><div class="box-title">3 · Macro-F1 and the confusion matrix</div>Accuracy hides a neglected class. TF-IDF in Case 1
has accuracy {k1("tfidf_acc")} % overall but F1 <b>{k1("tfidf_worst_f1")}</b> on the {k1("tfidf_worst_desk")} desk. The confusion matrix (rows = truth,
columns = prediction) shows which desks are mixed up.</div>
</div>
<div>
<div class="formula">coverage(τ) = share of inputs with confidence max<sub>k</sub> p<sub>k</sub> ≥ τ<br>accuracy(τ) = accuracy on those inputs only
<small>Raise τ: fewer inputs are handled automatically, but those are handled better. The rest go to a person.</small></div>
<div class="box stat"><div class="box-title">4 · Coverage vs accuracy</div>In Case 1 the best system routes <b>{k1("cov_best")} %</b> of new
messages automatically at τ = {k1("tau_best")}, and <b>{k1("acc_routed")} %</b> of those are right (all messages: {k1("acc_all")} %). Report both numbers,
never accuracy alone.</div>
<div class="box key"><div class="box-title">5 · Faithfulness (for systems that write)</div>A generated answer is faithful when every claim is
supported by the source it cites. Fluency is not evidence. Case 3 screens each sentence automatically (valid citation, word support) and
flags the rest for a person.</div>
<div class="box teach"><div class="box-title">6 · Human review and monitoring</div>Name the person who reads uncertain cases, samples the automatic
ones every week and re-measures after a change of data, model or season. Farmers' messages are personal data: store and share them
only with consent and for the stated purpose.</div>
</div></div>
<div class="box warn"><div class="box-title">Common misconception</div>"The model is 97 % accurate, so 97 % of farmers will get the right
answer." The 97 % holds only for data like the test set. New phrasing, a new district, Kannada script or a new pest outbreak change the
data, and the score must be measured again.</div>
{F("judge", "Before you trust an NLP system: six checks")}
</section>

<section id="t-cs1">
<h2>A2 · Case 1: farmer helpline triage</h2>
{scenario("The coordinator of a district farmers' helpline (Kisan Call Centre style), with 7 expert desks.",
          "Hundreds of WhatsApp/SMS messages a day in English, Kannada in Latin letters, or both, all read and forwarded by hand.",
          "Which system to switch on, and at what confidence a message is routed automatically instead of read by a person.",
          f"{k1('n_msgs')} <b>synthetic</b> messages written for teaching (no real KCC records), 7 balanced desks, {k1('pct_cm')} % code-mixed. "
          f"{k1('n_train')} training messages from {k1('n_train_tpl')} phrasing templates; {k1('n_test')} test messages from {k1('n_test_tpl')} templates never seen in training.")}
<h3>Five systems on the same held-out messages</h3>
{methods_table([
    ("(a) TF-IDF + logistic regression", "Weights of words and word pairs; a linear classifier learns which words point to which desk.",
     "w(t,d) = tf · [ln((1+n)/(1+df)) + 1], row L2-normalised; p = softmax(Wx + b)", "n-gram range, sublinear tf, regularisation C",
     "Baseline; lots of labelled data in a fixed vocabulary; you need to explain the decision word by word.",
     "Building the vocabulary on all data before splitting (leakage); trusting it on new phrasing."),
    ("(b) Zero-shot NLI", "An entailment model judges whether the message implies \"This example is <i>desk</i>\"; the most entailed desk wins.",
     "ŷ = argmax<sub>k</sub> logit<sub>entail</sub>(message, hypothesis<sub>k</sub>)", "hypothesis template, label wording",
     "No labelled data yet; quick prototype.", f"Assuming any wording works: long descriptions dropped it from {k1('nli_f1')} to {k1('nli_desc_f1')}."),
    ("(c) Zero-shot bge", "Embed the message and a one-line description of each desk; pick the most similar.",
     "ŷ = argmax<sub>k</sub> cos(e(msg), e(desc<sub>k</sub>)), cos = u·v for unit vectors", "the descriptions, CLS pooling, max length",
     "No labels, but you can describe each class in a sentence.", "Writing descriptions in English only when messages are code-mixed."),
    ("(d) bge + logistic regression", "The 768 embedding numbers become features for a simple classifier.",
     "p = softmax(W e(msg) + b), e ∈ ℝ<sup>768</sup>", "regularisation C (default), embedding model",
     "A few hundred labels; the usual best value for money.", "Fine-tuning before trying this cheap, strong option."),
    ("(e) Fine-tuned DistilBERT", "All 66 M weights of a small BERT are updated on the task.",
     "min<sub>θ</sub> Σ −log p<sub>θ</sub>(y | x), AdamW, lr 5×10⁻⁵", "epochs, learning rate, batch size, seed",
     "Thousands of varied, labelled examples; a GPU.", "Picking the epoch with the best test score; reporting one lucky seed."),
])}
<div class="grid2">
<div class="box stat"><div class="box-title">How to read the results (Notebook 1)</div>Macro-F1 on {k1("n_test")} messages with unseen phrasing:
TF-IDF <b>{k1("tfidf_f1")}</b>, NLI zero-shot <b>{k1("nli_f1")}</b>, bge zero-shot <b>{k1("bge_zs_f1")}</b>, bge + LR <b>{k1("bge_lr_f1")}</b>, fine-tuned
DistilBERT <b>{k1("ft_f1")}</b> ({k1("ft_min")}-{k1("ft_max")} over three seeds). Random guessing gives about 0.14. The embedding systems win because
bge already places <i>"ragi rate today"</i> near <i>"market price of tomato"</i>; fine-tuning 66 M weights on {k1("n_train")} repetitive messages overfits
the templates. On the {k1("n_cm_test")} code-mixed test messages the best system manages only {k1("cm_f1")} (English only: {k1("en_f1")}).</div>
<div class="box warn"><div class="box-title">What could go wrong</div><ul>
<li>The messages are synthetic and come from {k1("n_templates")} templates; real messages are longer, noisier and include voice-to-text errors.</li>
<li>Real Karnataka messages also arrive in <span class="kn">ಕನ್ನಡ</span> script, which these English models cannot read; a multilingual or Indic model
(MuRIL, IndicBERT, bge-m3) is needed.</li>
<li>A message can belong to two desks (<i>"rain damaged my paddy, insurance and spray both needed"</i>).</li>
<li>Confident mistakes exist: the threshold reduces them, it does not remove them.</li></ul></div>
</div>
{F("cs1_decision", "Choosing a triage system and a threshold")}
<p>Try it: the <a href="#c-cs1">C1 explorer</a> moves the threshold for any of the five systems with the real test predictions.</p>
</section>

<section id="t-cs2">
<h2>A3 · Case 2: literature mining for a review</h2>
{scenario("A PG scholar at a millet research station, planning a review on millets and crop health.",
          "960 abstracts are two weeks of reading; the right papers do not always use her words (<i>ragi</i> vs <i>finger millet</i>).",
          "A reading list for week one, and a note on which themes are growing.",
          f"{k2('n_papers')} real abstracts from OpenAlex, each under a Creative Commons licence, 160 per search query (crop disease, soil health, "
          f"irrigation, pest management, crop yield, millets), {k2('n_journals')} journals. The topic is the <b>search query</b>, not an expert label.")}
{methods_table([
    ("Keyword search (TF-IDF)", "Score = sum of the TF-IDF weights of the query words found in the abstract.",
     "score(q, d) = Σ<sub>t ∈ q</sub> w(t, d)", "stop words, min_df / max_df, sublinear tf",
     "Exact terms: pathogen names, chemicals, gene names.", "Assuming no hit means no paper: synonyms and other spellings are missed."),
    ("Meaning search (bge)", "Query and abstracts become unit vectors; rank by cosine similarity.",
     "score(q, d) = e(q) · e(d), ‖e‖ = 1", "query instruction, max length 512, model",
     "Questions in everyday words; synonyms; other languages' crop names.", "Trusting the top hit: it always returns something, relevant or not."),
    ("2-D map (PCA, UMAP)", "Squeeze 768 numbers to 2 so that similar papers sit together.",
     "UMAP keeps each point's k nearest neighbours close", "n_neighbors (50 here), min_dist (0.8 spreads the groups for reading), metric = cosine, seed",
     "Seeing the shape of a literature; spotting outliers.", "Reading distances between far-apart groups, or the axes, as meaningful."),
    ("K-means + TF-IDF labels", "Group nearby vectors; label each group by words much more frequent inside it than overall.",
     "min Σ<sub>i</sub> ‖e<sub>i</sub> − μ<sub>c(i)</sub>‖²; label = top terms of mean tf-idf<sub>cluster</sub> − mean tf-idf<sub>all</sub>", "k, n_init, seed",
     "Draft section headings for a review.", f"Treating clusters as natural kinds: silhouette here is only {k2('sil')}."),
    ("Trends by period", "Share of each period's papers that fall in each cluster.",
     "share<sub>c,p</sub> = n<sub>c,p</sub> / n<sub>p</sub>", "period boundaries",
     "A first look at growing themes.", "Reading a sample's growth as the field's growth."),
])}
<div class="grid2">
<div class="box stat"><div class="box-title">How to read the results (Notebook 2)</div>For <i>"ragi for diabetic patients"</i> the keyword and meaning
top-10 lists share only <b>{k2("ov_ragi")}</b> paper(s), and <b>{k2("nw_ragi")}</b> of the meaning hits contain none of the query words. K-means with k = 8 has
silhouette {k2("sil")} and agrees with the search topics at ARI {k2("ari")}: the clusters mostly rediscover the queries, with useful sub-themes
(two millet clusters, two crop-yield clusters). The disease-detection cluster grows from {k2("dis_old")} % of the 2010-19 sample to
{k2("dis_new")} % of the 2025-26 sample.</div>
<div class="box warn"><div class="box-title">What could go wrong</div><ul>
<li>Topic = the search query that found the paper; queries overlap.</li>
<li>Abstracts only: every claim must be checked in the full paper.</li>
<li>A sample of open-access, CC-licensed records: an absent theme (finger millet blast) may simply be outside the sample.</li>
<li>bge is an English model and reads at most 512 tokens.</li></ul></div>
</div>
{F("cs2_search", "Two ways to search: words or meaning")}
<p>Try it: the <a href="#c-cs2">C2 explorer</a> is the full map of the 960 abstracts, with titles, years and DOI links.</p>
</section>

<section id="t-cs3">
<h2>A4 · Case 3: ask the literature (retrieval-augmented generation)</h2>
{scenario("An extension scientist at a Krishi Vigyan Kendra, answering questions forwarded by the helpline desks.",
          "She wants fast draft answers backed by published sources she can check.",
          "When may a RAG draft go to a farmer, and when must a person check or write the answer?",
          "The same 960 abstracts as Case 2, one abstract per chunk; three questions: two in scope (millets and diabetes; fall armyworm without "
          "relying only on insecticides) and one out of scope (today's tomato price in Kolar APMC).")}
{methods_table([
    ("Chunking + dense retrieval", "Cut documents into passages, embed them once, and find the k passages closest to the question.",
     "top-k of e(q) · e(chunk<sub>i</sub>)", "chunk size and overlap, k = 4, embedding model",
     "A fixed, checkable collection (manuals, package of practices, papers).", "Chunks that cut a table or dose in half; k too small to cover the answer."),
    ("Refusal rule", "If even the best passage is a weak match, do not generate.",
     "answer only if max<sub>i</sub> score<sub>i</sub> ≥ 0.60", "the threshold (tune on real questions)",
     "Always, for advice that people act on.", "Setting it on three questions and never revisiting it."),
    ("Grounded prompt + small LLM", "The model sees only the numbered sources and rules: use only these facts, cite [n].",
     "P(answer | system rules, sources, question), greedy decoding", "model (Qwen2.5-0.5B → 1.5B on GPU), max tokens, chat template",
     "Drafting, summarising, answering from your own documents.", "Believing the sources cannot be ignored: models still add outside facts."),
    ("Faithfulness screen", "For each sentence: valid citation? share of its content words found in the cited source?",
     "support = |stems(sentence) ∩ stems(source)| / |stems(sentence)|", "minimum support (0.5), stemming",
     "A first, cheap check before a person reads.", "Treating word overlap as proof: a sentence can share words and still distort."),
    ("Translation (NLLB-200)", "A many-to-many translation model, here English → Kannada (kan_Knda).",
     "sequence-to-sequence, target language forced as first token", "source and target language codes, max tokens",
     "Reaching farmers in their language, with a human check.", "Translating pest and product names word by word."),
])}
<div class="grid2">
<div class="box stat"><div class="box-title">How to read the results (Notebook 3)</div>The two in-scope questions retrieve abstracts with best scores
<b>{k3("best_q1")}</b> and <b>{k3("best_q2")}</b>; the market-price question reaches only <b>{k3("best_q3")}</b> and is refused before any text is generated.
With the refusal rule switched off, the model answers it anyway from unrelated sources. The faithfulness screen marks
{k3("rag_supported")} of {k3("rag_sentences")} RAG sentences as supported, and flags {k3("rag_nocite")} without a citation and {k3("rag_badcite")} citing a source that
does not exist. The same model without retrieval writes fluent answers with no checkable source at all.</div>
<div class="box warn"><div class="box-title">Common misconception</div><b>"RAG removes hallucination."</b> It reduces it when the sources contain the
answer; the generator is only as reliable as the retrieved context, and small models still add or garble facts. And <b>"long context windows
make RAG unnecessary"</b>: models with windows of 200,000 tokens or more exist, but retrieval is still justified by cost, freshness, citations
and collections far larger than any window. For 960 vectors a matrix product is enough; for millions, a similarity-search library such as
FAISS does the same job faster.</div>
</div>
{F("cs3_guard", "Three guards around a generator")}
<p>Try it: the <a href="#c-cs3">C3 explorer</a> shows the retrieved sources, both answers and the faithfulness flags for each question.</p>
</section>

<section id="t-deploy">
<h2>A5 · From case study to service: a checklist</h2>
<table class="plain wide"><thead><tr><th>Question</th><th>Case 1 · triage</th><th>Case 2 · mining</th><th>Case 3 · RAG</th></tr></thead><tbody>
<tr><td>What does the model decide?</td><td>Nothing alone: it routes confident messages, people read the rest</td><td>Reading order, not quality</td><td>A draft; a specialist signs off</td></tr>
<tr><td>Where must a person take over?</td><td>Confidence below τ = {k1("tau_best")} (about {k1("to_human")} % of messages)</td><td>Every paper on the list is read in full</td><td>Retrieval score below 0.60; any flagged sentence; doses, chemicals, health, money</td></tr>
<tr><td>Data to collect next</td><td>Real, consented helpline messages, including Kannada script</td><td>Full texts; a database search with exact terms</td><td>Package-of-practices documents, KVK advisories</td></tr>
<tr><td>Better model when resources allow</td><td>Multilingual/Indic encoder (MuRIL, IndicBERT, bge-m3), then fine-tuning</td><td>Multilingual embeddings; full-text chunks</td><td>Qwen2.5-1.5B or larger on a GPU; IndicTrans2 or human translation</td></tr>
<tr><td>What to monitor</td><td>Weekly sample of routed messages; desk complaints</td><td>New papers each season</td><td>Flag rate, refusal rate, user corrections</td></tr>
</tbody></table>
<div class="box warn"><div class="box-title">Privacy and responsibility</div>Farmers' messages contain names, phone numbers, land details and sometimes
finances. Remove personal details before analysis, keep data in India-hosted systems where required, and never paste them into a public
chatbot. Whoever deploys a model is responsible for its advice; "the AI said so" is not an answer a farmer can act on.</div>
</section>
</div>
'''

PLAN = '''
<div class="grid2"><div>
<table class="plain"><thead><tr><th>Minutes</th><th>Activity</th></tr></thead><tbody>
<tr><td>0-4</td><td>A1: six checks before trusting an NLP system (play the flowchart)</td></tr>
<tr><td>4-16</td><td><b>Live: Case 1</b>. Scenario; the leakage result (random vs unseen phrasing); the five-system scoreboard; C1 explorer: move the threshold</td></tr>
<tr><td>16-28</td><td><b>Live: Case 3</b>. C3 explorer: the three questions, the refused question, RAG vs no-retrieval answers, faithfulness flags; show the Kannada output and why it needs checking</td></tr>
<tr><td>28-33</td><td>Case 2 tour: C2 map of 960 abstracts, keyword vs meaning search, the reading list. <b>Homework</b>: run Notebook 2 in Colab</td></tr>
<tr><td>33-35</td><td>The three decisions side by side (A5); quiz</td></tr>
</tbody></table>
<div class="box try"><div class="box-title">Homework</div>Notebook 2 in full (Colab, about 5 minutes on a CPU runtime); the exercises of Notebook 1;
Exercise 3 of Notebook 3 with <code>LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"</code> on a T4 GPU.</div>
</div>
<div>
<div class="box key"><div class="box-title">Learning outcomes</div><ol class="outcomes">
<li>Evaluate a text classifier honestly: group-held-out split, leakage, macro-F1, confusion matrix.</li>
<li>Compare TF-IDF, zero-shot NLI, zero-shot embeddings, embeddings + logistic regression and fine-tuning on the same data, and explain the ranking.</li>
<li>Turn a classifier into a decision with a confidence threshold chosen on training data (coverage vs accuracy).</li>
<li>Search, map, cluster and label a set of abstracts, and say what the results do and do not show.</li>
<li>Build a small RAG pipeline (retrieve, ground, generate, cite) with a refusal rule and a faithfulness screen.</li>
<li>Decide when a model's output may reach a farmer and when a person must check it.</li></ol></div>
<div class="box teach"><div class="box-title">🎓 How to run this session</div>
Project this page; the Part C explorers need no Python and carry the live demo. The notebooks are Colab notebooks: open one with
<b>Open in Colab</b>, then <b>Runtime → Run all</b>. A GPU is optional (<b>Runtime → Change runtime type → T4 GPU</b>); on a CPU runtime
Notebook 1 takes about 5-8 minutes (fine-tuning), Notebook 2 about 5 and Notebook 3 about 5 (plus 2.5 GB if the Kannada translation is on).
The first run downloads the models from Hugging Face (bge 440 MB, DistilBERT 270 MB each, Qwen 1 GB, NLLB 2.5 GB). On this page, the cells
marked "Runs in Colab" show outputs saved when the notebooks were executed; the other cells run in the browser.</div>
</div></div>
'''


EXTRA_TITLE = "Interactive explorers"
EXTRA_TOC = [("c-cs1", "C1 · Triage: models and threshold"), ("c-cs2", "C2 · Map of 960 abstracts"), ("c-cs3", "C3 · RAG answer viewer")]
EXTRA = f'''
<section class="part s3" id="explorer"><div class="part-head"><span class="tag">Part C</span><h1>Interactive explorers</h1></div>
<p class="part-sub">These run in your browser without Python. Every number comes from the executed notebooks (docs/assets/s3_data.js).</p>

<h2 id="c-cs1">C1 · Helpline triage: compare the systems and set the threshold</h2>
<p>The real predictions of the five systems on the {k1("n_test")} held-out messages (Notebook 1). Choose a system and move the threshold τ: messages whose
confidence is at least τ are routed automatically, the others go to a person. The dot on the curve is your τ; the dashed line marks the τ chosen on
training data for the best system ({k1("tau_best")}).</p>
<div class="ex-row"><label>system <select id="c1-model"></select></label>
<label class="grow">threshold τ <input id="c1-tau" type="range" min="0" max="0.95" step="0.01" value="0.38"> <span id="c1-tau-val"></span></label></div>
<div class="grid2"><div id="c1a" class="plot"></div><div id="c1b" class="plot"></div></div>
<p class="stats" id="c1-stats"></p>
<div id="c1c" class="plot"></div>

<h2 id="c-cs2">C2 · A map of 960 abstracts</h2>
<p>Each dot is one abstract, placed by UMAP from its bge embedding (Notebook 2): papers about similar things sit together. Colour by cluster or by
search topic, show one cluster, or highlight titles containing a word. Hover for the title; click a dot for the DOI link.</p>
<div class="ex-row"><label>colour by <select id="c2-color"><option value="cluster">cluster (k-means)</option><option value="topic">search topic</option></select></label>
<label>show <select id="c2-filter"></select></label>
<label>highlight titles containing <input id="c2-find" type="text" placeholder="e.g. finger millet" size="18"></label> <span id="c2-count" class="small"></span></div>
<div id="c2" class="plot tall"></div>
<div id="c2-info">Click a dot to see the paper.</div>
<div class="box warn"><div class="box-title">Read with care</div>Only closeness matters on a UMAP map; the axes have no units and distances between far-apart
groups mean little. Cluster labels are generated from distinctive words, not checked by an expert.</div>

<h2 id="c-cs3">C3 · Ask the literature: retrieved sources, answers and faithfulness flags</h2>
<p>For each of the three questions of Notebook 3: the four retrieved abstracts with their similarity scores, the refusal decision (threshold 0.60), the
RAG answer of Qwen2.5-0.5B with every sentence coloured by the faithfulness screen, and the same model's answer without retrieval.</p>
<div class="ex-row"><label>question <select id="c3-q"></select></label></div>
<div id="c3-body"></div>
</section>
'''

DATA_FILES = ["farmer_queries.csv", "farmer_queries_split.csv", "agri_abstracts.csv", "s3_abstract_emb_bge.npy", "s3_query_emb_bge.npy"]
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn"]
MICROPIP = []
SCRIPTS = ["s3_data.js", "s3_flows.js", "s3_explorer.js"]
GA = ("GA_Case_Studies.png", "Graphical abstract, case studies: helpline triage, literature mining and retrieval-augmented answers. Click for the full-size PNG.")
FILES_TABLE = [
    ("farmer_queries.csv", "704 <b>synthetic</b> farmer messages written for teaching (inspired by Kisan Call Centre query categories; no real records): "
                           "query, label (7 desks), template_id. About 15 % Kannada-English code-mixed in Latin script."),
    ("farmer_queries_split.csv", "template_id, test: the honest split (whole phrasing templates held out for testing)."),
    ("agri_abstracts.csv", "960 real open-access abstracts from OpenAlex, each under a Creative Commons licence (column license): topic (search query), "
                           "title, year, doi, journal, license, abstract."),
    ("s3_abstract_emb_bge.npy", "960 × 768 float16 bge-base-en-v1.5 embeddings of title + abstract (CLS pooling, unit length), made by scripts/s3_embed.py; "
                                "used by Notebooks 2 and 3."),
    ("s3_query_emb_bge.npy", "3 × 768 float16 bge embeddings of the three search queries of Notebook 2."),
]
REFERENCES = '''
<li>Devlin J., Chang M.-W., Lee K., Toutanova K. (2019) BERT: pre-training of deep bidirectional transformers for language understanding. <em>Proc. NAACL-HLT 2019</em>, 4171-4186.</li>
<li>Sanh V., Debut L., Chaumond J., Wolf T. (2019) DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.</li>
<li>Williams A., Nangia N., Bowman S. (2018) A broad-coverage challenge corpus for sentence understanding through inference. <em>Proc. NAACL-HLT 2018</em>, 1112-1122.</li>
<li>Yin W., Hay J., Roth D. (2019) Benchmarking zero-shot text classification: datasets, evaluation and entailment approach. <em>Proc. EMNLP-IJCNLP 2019</em>, 3914-3923.</li>
<li>Xiao S., Liu Z., Zhang P., Muennighoff N. (2023) C-Pack: packaged resources to advance general Chinese embedding. arXiv:2309.07597 (the BGE embedding models).</li>
<li>Salton G., Buckley C. (1988) Term-weighting approaches in automatic text retrieval. <em>Information Processing &amp; Management</em> 24: 513-523.</li>
<li>McInnes L., Healy J., Melville J. (2018) UMAP: uniform manifold approximation and projection for dimension reduction. arXiv:1802.03426.</li>
<li>Lewis P. et al. (2020) Retrieval-augmented generation for knowledge-intensive NLP tasks. <em>Advances in Neural Information Processing Systems</em> 33: 9459-9474.</li>
<li>Ji Z. et al. (2023) Survey of hallucination in natural language generation. <em>ACM Computing Surveys</em> 55(12): 1-38.</li>
<li>Qwen Team (2024) Qwen2.5 technical report. arXiv:2412.15115.</li>
<li>NLLB Team, Costa-jussà M.R. et al. (2022) No language left behind: scaling human-centered machine translation. arXiv:2207.04672.</li>
<li>Chow C.K. (1970) On optimum recognition error and reject tradeoff. <em>IEEE Transactions on Information Theory</em> 16: 41-46.</li>
<li>Kapoor S., Narayanan A. (2023) Leakage and the reproducibility crisis in machine-learning-based science. <em>Patterns</em> 4(9): 100804.</li>
<li>Priem J., Piwowar H., Orr R. (2022) OpenAlex: a fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833.</li>
<li>Wolf T. et al. (2020) Transformers: state-of-the-art natural language processing. <em>Proc. EMNLP 2020: System Demonstrations</em>, 38-45. Pedregosa F. et al. (2011) Scikit-learn: machine learning in Python. <em>J Mach Learn Res</em> 12: 2825-2830.</li>
<li>Models used (Hugging Face): BAAI/bge-base-en-v1.5, typeform/distilbert-base-uncased-mnli, distilbert-base-uncased, Qwen/Qwen2.5-0.5B-Instruct, facebook/nllb-200-distilled-600M. Data: OpenAlex (CC0 metadata), abstracts under their articles' CC licences.</li>
'''


def glance(keys):
    a, b, c = keys.get("1", {}), keys.get("2", {}), keys.get("3", {})
    if not a:
        return ""
    return f'''<div class="glance">
 <div class="stat-tile"><div class="num">{a["f1_random"]} → {a["f1_honest"]}</div><div class="lbl">macro-F1 of the same TF-IDF model: random split vs unseen phrasing (leakage, Case 1)</div></div>
 <div class="stat-tile"><div class="num">{a["bge_lr_f1"]}</div><div class="lbl">best triage system, bge embeddings + logistic regression (TF-IDF {a["tfidf_f1"]}, fine-tuned DistilBERT {a["ft_f1"]})</div></div>
 <div class="stat-tile"><div class="num">{a["cov_best"]} % at {a["acc_routed"]} %</div><div class="lbl">messages routed automatically at τ = {a["tau_best"]}, and their accuracy; the rest go to a person</div></div>
 <div class="stat-tile"><div class="num">{b.get("ov_ragi", "")} of 10</div><div class="lbl">papers shared by keyword and meaning search for "ragi for diabetic patients" (Case 2)</div></div>
 <div class="stat-tile"><div class="num">{c.get("best_q3", "")} &lt; 0.60</div><div class="lbl">retrieval score of the out-of-scope question: refused instead of answered (Case 3)</div></div>
</div>'''
