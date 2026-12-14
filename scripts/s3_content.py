"""Case studies (s3): three end-to-end NLP case studies for agricultural decisions, each a Colab notebook.

CS1  Farmer helpline triage: route a farmer's message to the right expert desk (5 systems, one held-out split)
CS2  Literature mining of 960 CC-licensed abstracts: keyword vs meaning search, a map, clusters, a reading list
CS3  RAG "Ask the literature": grounded answers with numbered sources, a faithfulness check and a refusal rule

The bge embeddings of the abstracts are precomputed by scripts/s3_embed.py (data/s3_abstract_emb_bge.npy) so that
browser cells can rank papers with NumPy; the CS2 notebook recomputes them in a HEAVY cell and checks agreement.
"""
from shared import C, FLOW, HEAVY, I, M, SETUP, TEACH, X

META = {"ho": "s3", "label": "Case studies", "title": "NLP for agricultural decisions", "page": "cases.html",
        "data_note": "`farmer_queries.csv`: 704 **synthetic** farmer messages written for teaching (inspired by Kisan Call Centre "
                     "query categories; no real KCC record is used), 7 expert desks, about 15 % Kannada-English code-mixed in Latin "
                     "script. `agri_abstracts.csv`: 960 real open-access abstracts from OpenAlex, each under a Creative Commons "
                     "licence (listed per row), 160 per search topic."}

SETUP_S3 = SETUP('''
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def load_npy(name):
    """Load a NumPy array shipped with the course (local file, or downloaded from GitHub in Colab)."""
    path = data_path(name)
    if path.startswith("http"):
        import io, urllib.request
        return np.load(io.BytesIO(urllib.request.urlopen(path).read()))
    return np.load(path)

COL = {"navy": "#0F1D26", "teal": "#1F7A6E", "rust": "#C0632B", "lime": "#8DB32A", "blue": "#1F5C8B", "grey": "#8a979e"}''')

NOTEBOOKS = {}
KEYS = {}
CHECKS = {}

# ==================================================================================================== CS1
NOTEBOOKS["1"] = dict(
    file="CS1_Farmer_Helpline_Triage", title="Case 1 · Farmer helpline triage: which desk should answer?",
    parts="≈ 15 min live · leakage, TF-IDF, zero-shot NLI, bge embeddings, fine-tuned DistilBERT, a confidence threshold",
    intro="""
A district farmers' helpline receives hundreds of WhatsApp and SMS messages a day: *"fall armyworm in my maize, what to spray?"*,
*"ragi bele eshtu ivattu"* (what is the ragi price today?), *"PM-KISAN hana yake bandilla"* (why has the PM-KISAN money not come?).
Each message must reach the right **expert desk** (pest, disease, fertilizer, irrigation, weather, market, scheme). Today a staff
member reads and forwards every message. Can a model do the first sorting, and **which messages should still be read by a person**?
We compare five systems on the **same held-out messages** and end with a deployment decision. The messages are synthetic
(teaching data); the method is what carries over to real helpline data.
""",
    cells=[
        SETUP_S3,
        M("## 1 · The scenario and the data"),
        M("""
**Who:** the helpline coordinator. **Problem:** 7 desks, one inbox, messages in English, Kannada written in Latin letters, or a mix.
**Decision:** which system to switch on, and at what confidence a message is routed automatically instead of being read by a person.

The file has one row per message: the text, the correct desk (`label`) and the **phrasing template** it was generated from
(`template_id`). The split file marks whole templates as test templates: every test message is phrased in a way that the training
messages never use. This mimics the real situation, where tomorrow's farmers will not copy yesterday's wording.
"""),
        FLOW("cs1_triage", "Helpline triage: from a farmer's message to the right desk"),
        C('''
# Load the messages and the honest (template-held-out) split
import re
queries = pd.read_csv(data_path("farmer_queries.csv"))
split = pd.read_csv(data_path("farmer_queries_split.csv")).drop_duplicates("template_id")
queries = queries.merge(split, on="template_id", how="left")
DESKS = sorted(queries["label"].unique())

# Kannada words written in Latin letters that occur in the messages (used only to flag code-mixed text)
KANNADA_WORDS = {"nalli", "ide", "enu", "madbeku", "gidakke", "hula", "bandide", "yava", "aushadhi", "hodibeku", "ele", "mele",
                 "madodu", "roga", "hege", "ge", "gobbara", "kodbeku", "eshtu", "haakabeku", "male", "yavaga", "baratte", "alli",
                 "bele", "ivattu", "hana", "yake", "bandilla", "vime", "neeru", "dina", "ondu", "sala"}
def is_code_mixed(text):
    return bool(set(re.findall(r"[a-z]+", text.lower())) & KANNADA_WORDS)
queries["code_mixed"] = queries["query"].map(is_code_mixed)

train_df = queries[~queries["test"]].reset_index(drop=True)
test_df = queries[queries["test"]].reset_index(drop=True)
pct_code_mixed = 100 * queries["code_mixed"].mean()
print(f"{len(queries)} messages, {queries.template_id.nunique()} phrasing templates, {len(DESKS)} desks")
print(f"training: {len(train_df)} messages from {train_df.template_id.nunique()} templates | "
      f"test: {len(test_df)} messages from {test_df.template_id.nunique()} unseen templates")
print(f"code-mixed (Kannada words in Latin letters): {pct_code_mixed:.1f} % of all messages")
desk_table = pd.DataFrame({"train": train_df.label.value_counts(), "test": test_df.label.value_counts(),
                           "test_templates": test_df.groupby("label").template_id.nunique()}).loc[DESKS]
desk_table.T
'''),
        C('''
# Two example messages per desk (from the test set)
examples = test_df.groupby("label").sample(2, random_state=1)[["label", "query", "code_mixed"]]
examples
'''),
        I("""
There are **{{n_msgs}} messages** from **{{n_templates}} phrasing templates**. **{{n_train}}** messages ({{n_train_tpl}} templates)
are used for training and **{{n_test}}** messages from **{{n_test_tpl}} templates the model never sees** for testing.
About **{{pct_cm}} %** of the messages contain Kannada words in Latin letters (*bele* = price, *male* = rain, *neeru* = water,
*roga* = disease). The desks are balanced in the full file, but the test set is not ({{test_min}} to {{test_max}} messages per desk),
so we report **macro-F1**, which gives every desk the same weight.
"""),
        TEACH("""
Read three messages aloud and ask the room to route them. Then show *"rain damaged my paddy, insurance and spray both needed"*:
is it scheme, disease or weather? Real helplines have such messages; a model will make mistakes on them, and so do people.
"""),
        M("## 2 · How to judge a triage system: the leakage trap"),
        M("""
The usual recipe, a **random** 75/25 split of the messages, puts different wordings of the **same template** in both training and test:
*"how to control aphids in chilli"* in training and *"how to control thrips in ragi"* in test. The model only has to recognise the
template, and the score looks wonderful. We run the same simple model on a random split and on the honest template split.
"""),
        C('''
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_predict
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

def tfidf_lr():
    """TF-IDF of words and word pairs, then a multinomial logistic regression."""
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(max_iter=2000, C=10))

# (1) random split of messages: the usual, leaky recipe
rand_train, rand_test = train_test_split(queries, test_size=len(test_df), stratify=queries["label"], random_state=42)
leaky_model = tfidf_lr().fit(rand_train["query"], rand_train["label"])
f1_random = f1_score(rand_test["label"], leaky_model.predict(rand_test["query"]), average="macro")
shared_tpl = 100 * rand_test["template_id"].isin(rand_train["template_id"]).mean()

# (2) template split: the honest recipe
honest_model = tfidf_lr().fit(train_df["query"], train_df["label"])
f1_honest = f1_score(test_df["label"], honest_model.predict(test_df["query"]), average="macro")
print(f"random split  : macro-F1 {f1_random:.2f}  ({shared_tpl:.0f} % of test messages share a template with training)")
print(f"template split: macro-F1 {f1_honest:.2f}  (0 % shared: phrasing never seen in training)")
'''),
        I("""
The same model scores **macro-F1 {{f1_random}}** on a random split but only **{{f1_honest}}** on unseen phrasing. On the random split
**{{shared_tpl}} %** of the test messages share a template with a training message: the model was tested on near-copies. This gap is
**leakage**. A helpline would be disappointed on day one, because real farmers do not reuse our templates. From here on, every model
is trained on the training templates only and scored on the same {{n_test}} held-out messages.
"""),
        TEACH("""
This is the most important minute of the case. Ask: "a vendor shows you 97 % accuracy on their test set: what is your first
question?" (Answer: how was the test set built? Could near-duplicates be in both halves?)
"""),
        M("## 3 · System (a): TF-IDF + logistic regression (runs in your browser)"),
        M("""
Each message becomes a long, sparse vector of word and word-pair weights (TF-IDF); a logistic regression learns one weight per
term and desk. It is fast, cheap, and explainable (you can list the words that push a message to a desk). It knows nothing about
meaning: *rate* and *price* are unrelated columns unless both occur in the training messages.

We keep every system's predicted **probabilities** for the test messages, because we will need them for the threshold in section 6.
"""),
        C('''
results, test_probs = [], {}

def record(name, family, proba, seconds):
    """Score one system on the held-out messages (proba: n_test x 7, columns in DESKS order)."""
    pred = np.array(DESKS)[proba.argmax(axis=1)]
    row = {"system": name, "family": family,
           "macro_F1": f1_score(test_df["label"], pred, average="macro"),
           "accuracy_%": 100 * accuracy_score(test_df["label"], pred), "seconds": seconds}
    results[:] = [r for r in results if r["system"] != name] + [row]
    test_probs[name] = proba
    print(f"{name:42s} macro-F1 {row['macro_F1']:.2f} | accuracy {row['accuracy_%']:.1f} % | {seconds:.1f} s")
    return pred

import time
t0 = time.time()
tfidf_model = tfidf_lr().fit(train_df["query"], train_df["label"])
assert list(tfidf_model.classes_) == DESKS
pred_tfidf = record("(a) TF-IDF + logistic regression", "trained on 522 messages",
                    tfidf_model.predict_proba(test_df["query"]), time.time() - t0)
per_desk_tfidf = pd.Series(f1_score(test_df["label"], pred_tfidf, average=None, labels=DESKS), index=DESKS)
per_desk_tfidf.round(2).to_frame("F1 per desk").T
'''),
        C('''
# What did it learn? The 6 terms with the largest weight for three desks
vec, clf = tfidf_model.named_steps["tfidfvectorizer"], tfidf_model.named_steps["logisticregression"]
terms = np.array(vec.get_feature_names_out())
top_terms = {d: ", ".join(terms[np.argsort(-clf.coef_[DESKS.index(d)])[:6]]) for d in ["market", "weather", "scheme"]}
for d, t in top_terms.items():
    print(f"{d:8s}: {t}")
'''),
        I("""
On unseen phrasing TF-IDF reaches **macro-F1 {{tfidf_f1}}** (accuracy {{tfidf_acc}} %). It does best on the **{{tfidf_best_desk}}** desk
(F1 {{tfidf_best_f1}}) and worst on **{{tfidf_worst_desk}}** (F1 {{tfidf_worst_f1}}). The learned terms mix real cues with template
artefacts (market: *{{tt_market}}*; weather: *{{tt_weather}}*): words such as *near* or *this* only separate the desks because of how the
training templates happen to be phrased. With {{n_train_tpl}} training templates the model latches on to whatever separates them.
"""),
        M("## 4 · Systems (b)-(e): Transformers (run in Colab)"),
        M("""
The next cells need PyTorch and download models from Hugging Face the first time (Colab: **Runtime → Run all**; a T4 GPU is optional
and makes the fine-tuning about ten times faster). Four Transformer systems, from no training data at all to full fine-tuning:

| System | Uses training messages? | Idea |
|---|---|---|
| (b) zero-shot NLI | no | ask an entailment model "does this message entail *This example is market prices*?" for each desk |
| (c) zero-shot bge | no | embed the message and a one-line description of each desk; pick the most similar desk |
| (d) bge + logistic regression | yes | the same embeddings as features for a simple classifier |
| (e) fine-tuned DistilBERT | yes | update all 66 million weights of a small BERT on the training messages |
"""),
        HEAVY('''
# Libraries, device and the desk descriptions used by the zero-shot systems
import gc, torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print("device:", device, "| torch", torch.__version__)
print("Models downloaded on first use (Colab): typeform/distilbert-base-uncased-mnli about 270 MB, "
      "BAAI/bge-base-en-v1.5 about 440 MB, distilbert-base-uncased about 270 MB.")

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

LABEL_PHRASE = {"disease": "plant disease", "fertilizer": "fertilizer", "irrigation": "irrigation", "market": "market prices",
                "pest": "insect pests", "scheme": "government schemes", "weather": "weather"}
DESCRIPTION = {
    "disease": "plant diseases caused by fungus, bacteria or virus: spots, wilt, rot, mildew, blight on leaves or fruits",
    "fertilizer": "fertilizer, manure and nutrients: dose, timing and nutrient deficiency of the crop",
    "irrigation": "irrigation and water: how often to water, drip, borewell, canal water and soil moisture",
    "market": "market prices of produce, mandi and APMC rates, selling, storage and buyers",
    "pest": "insects, worms, borers or mites attacking the crop and how to control them",
    "scheme": "government schemes, subsidies, crop insurance, loans and PM-KISAN payments",
    "weather": "weather: rain forecast, temperature, monsoon, storms and their effect on farm work"}
'''),
        M("""
**(b) Zero-shot NLI.** A model trained on *natural language inference* (does sentence A entail sentence B?) can classify without any
examples: the message is the premise, and *"This example is {desk}."* is the hypothesis. The desk with the highest entailment score
wins. We try two wordings of the hypothesis: short desk names and the one-line descriptions.
"""),
        HEAVY('''
nli_name = "typeform/distilbert-base-uncased-mnli"
nli_tok = AutoTokenizer.from_pretrained(nli_name)
nli_model = AutoModelForSequenceClassification.from_pretrained(nli_name).to(device).eval()
ENTAIL = [i for lab, i in nli_model.config.label2id.items() if lab.lower().startswith("entail")][0]

def entailment_scores(texts, hypotheses, batch=32):
    """Entailment logit of every (message, hypothesis) pair: n_texts x n_hypotheses."""
    out = np.zeros((len(texts), len(hypotheses)))
    with torch.no_grad():
        for j, hyp in enumerate(hypotheses):
            for i in range(0, len(texts), batch):
                chunk = texts[i:i + batch]
                enc = nli_tok(chunk, [hyp] * len(chunk), padding=True, truncation=True, return_tensors="pt").to(device)
                out[i:i + len(chunk), j] = nli_model(**enc).logits[:, ENTAIL].cpu().numpy()
    return out

t0 = time.time()
test_texts = test_df["query"].tolist()
nli_names = entailment_scores(test_texts, [f"This example is {LABEL_PHRASE[d]}." for d in DESKS])
pred_nli = record("(b) zero-shot NLI (DistilBERT-MNLI)", "no training messages", softmax(nli_names), time.time() - t0)
nli_desc = entailment_scores(test_texts, [f"This message is about {DESCRIPTION[d]}." for d in DESKS])
f1_nli_desc = f1_score(test_df["label"], np.array(DESKS)[nli_desc.argmax(axis=1)], average="macro")
print(f"same model, long descriptions as hypotheses: macro-F1 {f1_nli_desc:.2f}")
del nli_model; gc.collect()
'''),
        I("""
Zero-shot NLI reaches **macro-F1 {{nli_f1}}** with short desk names, and only **{{nli_desc_f1}}** when the hypotheses are the longer
descriptions. Zero-shot classification is very sensitive to how the labels are worded, and this small NLI model was trained on
English news-style sentences, not on farmers' messages.
"""),
        M("""
**(c) and (d) Sentence embeddings (bge-base-en-v1.5).** bge turns any text into a 768-number vector such that texts with similar
meaning get similar vectors (cosine similarity close to 1). We load it with plain `transformers`: take the vector of the first
token ([CLS]) and scale it to length 1. Then **(c)** picks the desk whose *description* is most similar to the message (no
training data), and **(d)** trains a logistic regression on the 768 numbers of the training messages.
"""),
        HEAVY('''
bge_name = "BAAI/bge-base-en-v1.5"
bge_tok = AutoTokenizer.from_pretrained(bge_name)
bge_model = AutoModel.from_pretrained(bge_name).to(device).eval()

def bge_embed(texts, max_length=64, batch=32):
    """CLS-pooled, L2-normalised bge vectors (n_texts x 768)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = bge_tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            cls = bge_model(**enc).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
    return np.vstack(out)

t0 = time.time()
train_emb = bge_embed(train_df["query"].tolist())
test_emb = bge_embed(test_texts)
desk_emb = bge_embed([DESCRIPTION[d] for d in DESKS])
embed_seconds = time.time() - t0
print("embeddings:", train_emb.shape, test_emb.shape, desk_emb.shape, f"in {embed_seconds:.1f} s")

# (c) zero-shot: cosine similarity to the desk descriptions (softmax with temperature 0.05 turns them into probabilities)
sims = test_emb @ desk_emb.T
pred_bge_zs = record("(c) zero-shot bge (similarity to descriptions)", "no training messages", softmax(sims / 0.05), embed_seconds)

# (d) bge vectors + logistic regression (default settings, no tuning on the test set)
t0 = time.time()
bge_lr = LogisticRegression(max_iter=3000).fit(train_emb, train_df["label"])
pred_bge_lr = record("(d) bge embeddings + logistic regression", "trained on 522 messages",
                     bge_lr.predict_proba(test_emb), embed_seconds + time.time() - t0)

# out-of-fold probabilities on the TRAINING messages (5 folds of whole templates): used later to choose a threshold
oof_bge = cross_val_predict(LogisticRegression(max_iter=3000), train_emb, train_df["label"], groups=train_df["template_id"],
                            cv=GroupKFold(n_splits=5), method="predict_proba")
del bge_model; gc.collect()
'''),
        I("""
Without a single training message, bge zero-shot reaches **macro-F1 {{bge_zs_f1}}**, already above TF-IDF ({{tfidf_f1}}). Adding a logistic
regression on the same vectors lifts it to **{{bge_lr_f1}}** (accuracy {{bge_lr_acc}} %). The embedding already places *"ragi rate today"*
near *"market price of tomato"*, so the classifier needs far fewer examples to generalise to new wording.
"""),
        M("""
**(e) Fine-tuned DistilBERT.** Fine-tuning updates every weight of a pre-trained model for our task: DistilBERT plus a new 7-way output
layer, 5 passes (epochs) over the 522 training messages, learning rate 5 × 10⁻⁵ falling linearly to 0, batches of 16. The recipe is
fixed in advance; we do **not** pick the epoch that looks best on the test set (that would be another form of leakage). Fine-tuning
with little data is noisy, so we repeat it with three random seeds.
"""),
        HEAVY('''
ft_name = "distilbert-base-uncased"
ft_tok = AutoTokenizer.from_pretrained(ft_name)
desk_id = {d: i for i, d in enumerate(DESKS)}
enc_train = ft_tok(train_df["query"].tolist(), padding=True, truncation=True, max_length=48, return_tensors="pt")
enc_test = ft_tok(test_texts, padding=True, truncation=True, max_length=48, return_tensors="pt")
y_train_t = torch.tensor([desk_id[d] for d in train_df["label"]])

def fine_tune(seed, epochs=5, lr=5e-5, batch=16):
    """Plain PyTorch training loop (works with every transformers version); returns test probabilities."""
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(ft_name, num_labels=len(DESKS)).to(device)
    steps = epochs * ((len(y_train_t) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / steps)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order, losses = torch.randperm(len(y_train_t), generator=gen), []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            out = model(input_ids=enc_train["input_ids"][idx].to(device), attention_mask=enc_train["attention_mask"][idx].to(device),
                        labels=y_train_t[idx].to(device))
            out.loss.backward(); opt.step(); sched.step(); opt.zero_grad()
            losses.append(out.loss.item())
        print(f"  seed {seed} epoch {epoch + 1}: mean training loss {np.mean(losses):.3f}")
    model.eval()
    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in enc_test.items()}).logits.cpu().numpy()
    del model, opt; gc.collect()
    return softmax(logits)

t0 = time.time()
ft_probs = {seed: fine_tune(seed) for seed in (42, 7, 2026)}
ft_seconds = (time.time() - t0) / 3
ft_seed_f1 = {s: f1_score(test_df["label"], np.array(DESKS)[p.argmax(axis=1)], average="macro") for s, p in ft_probs.items()}
print("macro-F1 by seed:", {s: round(v, 2) for s, v in ft_seed_f1.items()})
pred_ft = record("(e) fine-tuned DistilBERT (seed 42)", "trained on 522 messages", ft_probs[42], ft_seconds)
'''),
        I("""
Fine-tuned DistilBERT reaches **macro-F1 {{ft_f1}}** with seed 42; over three seeds it ranges from **{{ft_min}} to {{ft_max}}**. The
training loss falls close to zero (it learns the training templates almost perfectly), yet the held-out score stays below bge + logistic
regression: **{{n_train}} messages from {{n_train_tpl}} templates are too few, and too repetitive, to retrain 66 million weights**. Fine-tuning pays
off with thousands of varied, real messages; with little data, a good pre-trained embedding plus a simple classifier is the safer choice.
"""),
        TEACH("""
Do not present fine-tuning as automatically the best. Ask: "what would change if the helpline gave us 20,000 real, labelled messages?"
(Fine-tuning, ideally of a multilingual or Indic model such as MuRIL or IndicBERT, would very likely win.)
"""),
        M("## 5 · The comparison, the best system's confusions and its mistakes"),
        HEAVY('''
board = pd.DataFrame(results).set_index("system").sort_values("macro_F1", ascending=False)
best_name = board.index[0]
plt.figure(figsize=(8, 3.6))
colors = [COL["teal"] if s == best_name else COL["grey"] for s in board.index[::-1]]
plt.barh(board.index[::-1], board["macro_F1"][::-1], color=colors)
for y, v in enumerate(board["macro_F1"][::-1]):
    plt.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=9)
plt.axvline(1 / len(DESKS), color=COL["rust"], ls="--", lw=1)
plt.text(1 / len(DESKS) + 0.01, -0.6, "random guessing", color=COL["rust"], fontsize=8)
plt.xlim(0, 1); plt.xlabel("macro-F1 on 182 messages with unseen phrasing")
plt.grid(axis="y", alpha=0)
plt.show()
board.round({"macro_F1": 2, "accuracy_%": 1, "seconds": 1})
'''),
        HEAVY('''
# Confusion matrix of the best system (rows = true desk, columns = predicted desk)
best_pred = np.array(DESKS)[test_probs[best_name].argmax(axis=1)]
cm = confusion_matrix(test_df["label"], best_pred, labels=DESKS)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.imshow(cm, cmap="Blues")
for i in range(len(DESKS)):
    for j in range(len(DESKS)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks(range(len(DESKS))); ax.set_xticklabels(DESKS, rotation=45, ha="right")
ax.set_yticks(range(len(DESKS))); ax.set_yticklabels(DESKS)
ax.set_xlabel("predicted desk"); ax.set_ylabel("true desk"); ax.grid(False)
plt.tight_layout(); plt.show()
off = pd.DataFrame(cm, index=DESKS, columns=DESKS)
np.fill_diagonal(off.values, 0)
top_confusion = off.stack().sort_values(ascending=False).head(3)
print("most frequent confusions (true -> predicted):")
for (t, p), n in top_confusion.items():
    print(f"  {t:10s} -> {p:10s} {n} messages")
best_cm_f1 = {"code-mixed": f1_score(test_df.label[test_df.code_mixed], best_pred[test_df.code_mixed], average="macro"),
              "English only": f1_score(test_df.label[~test_df.code_mixed], best_pred[~test_df.code_mixed], average="macro")}
print({k: round(v, 2) for k, v in best_cm_f1.items()}, "| code-mixed test messages:", int(test_df.code_mixed.sum()))
'''),
        HEAVY('''
# Eight misclassified messages of the best system, most confident first
best_conf = test_probs[best_name].max(axis=1)
wrong = test_df.assign(predicted=best_pred, confidence=best_conf.round(2))[best_pred != test_df["label"]]
wrong.sort_values("confidence", ascending=False)[["query", "label", "predicted", "confidence"]].head(8)
'''),
        I("""
The best system is **{{best_name}}** with macro-F1 **{{best_f1}}** (TF-IDF {{tfidf_f1}}, NLI zero-shot {{nli_f1}}, bge zero-shot {{bge_zs_f1}},
fine-tuned DistilBERT {{ft_f1}}). Its most frequent confusion is **{{conf1_true}} → {{conf1_pred}}** ({{conf1_n}} messages). On the
{{n_cm_test}} code-mixed test messages its macro-F1 is **{{cm_f1}}**, against {{en_f1}} on English-only messages: an English model
cannot read *bele*, *male* or *roga*. Some errors are confident ones: a model's probability is not a guarantee.
"""),
        M("## 6 · A confidence threshold: route the sure messages, send the rest to a person"),
        M("""
No system is right on every message, but each gives a confidence (its largest probability). Route a message automatically only if the
confidence is at least a threshold τ; otherwise a staff member reads it. Raising τ lowers **coverage** (the share routed automatically)
and raises the **accuracy of the routed messages**. We choose τ on the **training** messages (out-of-fold predictions, whole templates
held out in each fold), aiming at 90 % accuracy, and only then look at the test messages.
"""),
        C('''
def coverage_table(conf, correct, thresholds=np.round(np.arange(0.0, 1.0, 0.1), 1)):
    """Coverage and accuracy of the messages whose confidence is at least each threshold."""
    rows = []
    for t in thresholds:
        keep = conf >= t
        rows.append({"threshold": t, "coverage_%": 100 * keep.mean(),
                     "accuracy_routed_%": 100 * correct[keep].mean() if keep.any() else np.nan})
    return pd.DataFrame(rows).set_index("threshold")

def pick_threshold(conf, correct, target=0.90, min_kept=20):
    """Smallest threshold whose routed messages reach the target accuracy (None if it is never reached)."""
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        keep = conf >= t
        if keep.sum() >= min_kept and correct[keep].mean() >= target:
            return float(t)
    return None

# Browser version with the TF-IDF model: out-of-fold probabilities on the training messages, 5 folds of whole templates
oof_tfidf = cross_val_predict(tfidf_lr(), train_df["query"], train_df["label"], groups=train_df["template_id"],
                              cv=GroupKFold(n_splits=5), method="predict_proba")
oof_ok_tfidf = np.array(DESKS)[oof_tfidf.argmax(axis=1)] == train_df["label"].values
tau_tfidf = pick_threshold(oof_tfidf.max(axis=1), oof_ok_tfidf)
print("TF-IDF threshold for 90 % accuracy on unseen templates (chosen on training data):", tau_tfidf)
tfidf_test_conf = tfidf_model.predict_proba(test_df["query"]).max(axis=1)
coverage_table(tfidf_test_conf, pred_tfidf == test_df["label"].values).round(1).T
'''),
        I("""
For TF-IDF, the out-of-fold check on the training templates says: **{{tau_tfidf_text}}**. Look at the test table: even the most confident
TF-IDF messages are not routed reliably. A keyword model cannot be made safe simply by raising the threshold.
"""),
        HEAVY('''
# The best system: choose tau on the out-of-fold TRAINING predictions, then apply it once to the test messages
oof_ok_bge = np.array(DESKS)[oof_bge.argmax(axis=1)] == train_df["label"].values
tau_best = pick_threshold(oof_bge.max(axis=1), oof_ok_bge, target=0.90)
best_ok = best_pred == test_df["label"].values
routed = best_conf >= tau_best
cov_best, acc_routed = 100 * routed.mean(), 100 * best_ok[routed].mean()
acc_all = 100 * best_ok.mean()
print(f"tau chosen on training templates: {tau_best}")
print(f"test: {cov_best:.0f} % of messages routed automatically, {acc_routed:.1f} % of them correct "
      f"(all messages, no threshold: {acc_all:.1f} %); {100 - cov_best:.0f} % go to a person")

plt.figure(figsize=(7.5, 4))
for name, col in zip(board.index, [COL["teal"], COL["blue"], COL["rust"], COL["lime"], COL["grey"]]):
    conf_n = test_probs[name].max(axis=1)
    ok_n = np.array(DESKS)[test_probs[name].argmax(axis=1)] == test_df["label"].values
    order = np.argsort(-conf_n)
    cov = np.arange(1, len(order) + 1) / len(order) * 100
    plt.plot(cov, 100 * np.cumsum(ok_n[order]) / np.arange(1, len(order) + 1), color=col, lw=2.2 if name == best_name else 1.3,
             label=name)
plt.scatter([cov_best], [acc_routed], color=COL["navy"], zorder=5)
plt.annotate(f"tau = {tau_best}", (cov_best, acc_routed), xytext=(8, -14), textcoords="offset points", fontsize=9)
plt.xlabel("coverage: % of messages routed automatically (most confident first)")
plt.ylabel("accuracy of routed messages (%)")
plt.ylim(0, 102); plt.legend(fontsize=7.5, loc="lower left")
plt.show()
'''),
        I("""
With **τ = {{tau_best}}**, chosen on the training templates only, the best system routes **{{cov_best}} %** of the test messages
automatically, and **{{acc_routed}} %** of those reach the right desk (without a threshold: {{acc_all}} %). The other {{to_human}} % are
read by a person. The 90 % target was applied to the training templates; on new phrasing the routed accuracy came out at
{{routed_vs_target}}. A threshold never transfers exactly from one set of messages to another, so it must be re-checked on real
messages after deployment.
"""),
        M("## 7 · Decision and limitations"),
        I("""
**Decision for the helpline.** Deploy **{{best_name}}** as a *first sorter*, not as a replacement for staff: route a message
automatically only when its confidence is at least **{{tau_best}}** (about {{cov_best}} % of messages in our test), and put every other
message in the human queue. Do **not** deploy TF-IDF (macro-F1 {{tfidf_f1}} on unseen phrasing) or the NLI zero-shot model ({{nli_f1}}),
and do not fine-tune DistilBERT until thousands of real, varied messages are labelled.

**Limitations.** (1) The messages are **synthetic** and come from only {{n_templates}} templates; real Kisan Call Centre messages are
noisier, longer and include voice-to-text errors, so every number here must be re-measured on real data. (2) Code-mixed messages are
handled poorly (macro-F1 {{cm_f1}}), and real Karnataka messages also arrive in **Kannada script**, which these English models do not
read: a multilingual model (for example MuRIL, IndicBERT or multilingual bge-m3) is needed. (3) Some messages belong to two desks;
a single label hides that. (4) Monitor after deployment: log the routed messages, check a weekly sample, and re-choose τ.
"""),
        TEACH("""
End with the question: "who is accountable when the model routes a pest emergency to the market desk?" The threshold and the human
queue are how we keep a person responsible for the uncertain cases.
"""),
        M("## 8 · Exercises"),
        X("Exercise 1 · Character n-grams for spelling variation",
          """Code-mixed messages spell the same word in many ways (*huLa*, *hula*). TF-IDF on **character** n-grams (pieces of 2 to 5 letters
inside words) can match such variants. Fill in the blanks, fit the model on the training messages and compare its held-out macro-F1
with the word model ({{tfidf_f1}}). Runs in the browser.""",
          '''
char_model = make_pipeline(TfidfVectorizer(analyzer="____", ngram_range=(2, 5), sublinear_tf=True),
                           LogisticRegression(max_iter=2000, C=10))
char_model.fit(train_df["____"], train_df["label"])
f1_char = f1_score(test_df["label"], char_model.predict(test_df["query"]), average="____")
print(f"character n-grams: macro-F1 {f1_char:.2f}  (word n-grams: {f1_honest:.2f})")
''',
          '''
char_model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                           LogisticRegression(max_iter=2000, C=10))
char_model.fit(train_df["query"], train_df["label"])
f1_char = f1_score(test_df["label"], char_model.predict(test_df["query"]), average="macro")
print(f"character n-grams: macro-F1 {f1_char:.2f}  (word n-grams: {f1_honest:.2f})")
'''),
        X("Exercise 2 · Leakage with another random seed",
          """Is the random-split score a fluke? Repeat the **random** split with `random_state` 1, 2 and 3 and print the macro-F1 each time.
Compare with the template split. Runs in the browser.""",
          '''
for seed in [1, 2, 3]:
    a, b = train_test_split(queries, test_size=len(test_df), stratify=queries["label"], random_state=____)
    m = tfidf_lr().fit(a["query"], a["label"])
    print(seed, round(f1_score(b["label"], m.predict(b["____"]), average="macro"), 2))
''',
          '''
for seed in [1, 2, 3]:
    a, b = train_test_split(queries, test_size=len(test_df), stratify=queries["label"], random_state=seed)
    m = tfidf_lr().fit(a["query"], a["label"])
    print(seed, round(f1_score(b["label"], m.predict(b["query"]), average="macro"), 2))
'''),
        M("""
### ✍ Exercise 3 · Teach the zero-shot model some Kannada (Colab)
The zero-shot bge system only knows the English desk descriptions. Add Kannada words in Latin letters to two descriptions (for example
*bele* and *dhara* to market, *male* to weather, *neeru* to irrigation) and re-run system (c). Does macro-F1 on the code-mixed test
messages improve? The solution reloads bge, so it needs Colab or Jupyter.
"""),
        HEAVY('''
# Exercise 3 · solution
bge_model = AutoModel.from_pretrained(bge_name).to(device).eval()
new_desc = dict(DESCRIPTION)
new_desc["market"] += "; bele, dhara, rate eshtu (price in Kannada)"
new_desc["weather"] += "; male (rain in Kannada), forecast"
new_desc["irrigation"] += "; neeru (water in Kannada), how many days"
new_desc["disease"] += "; roga (disease in Kannada)"
new_desk_emb = bge_embed([new_desc[d] for d in DESKS])
pred_new = np.array(DESKS)[(test_emb @ new_desk_emb.T).argmax(axis=1)]
pred_old = np.array(DESKS)[(test_emb @ desk_emb.T).argmax(axis=1)]
cmx = test_df["code_mixed"].values
for name, p in [("original descriptions", pred_old), ("with Kannada words", pred_new)]:
    print(f"{name:22s} all: {f1_score(test_df.label, p, average='macro'):.2f} | "
          f"code-mixed: {f1_score(test_df.label[cmx], p[cmx], average='macro'):.2f}")
del bge_model; gc.collect()
'''),
    ])

KEYS["1"] = {
    "n_msgs": "len(queries)", "n_templates": "queries.template_id.nunique()",
    "n_train": "len(train_df)", "n_test": "len(test_df)",
    "n_train_tpl": "train_df.template_id.nunique()", "n_test_tpl": "test_df.template_id.nunique()",
    "pct_cm": "round(pct_code_mixed, 1)",
    "test_min": "int(desk_table['test'].min())", "test_max": "int(desk_table['test'].max())",
    "f1_random": "format(f1_random, '.2f')", "f1_honest": "format(f1_honest, '.2f')", "shared_tpl": "round(shared_tpl)",
    "tfidf_f1": "format(board.loc['(a) TF-IDF + logistic regression', 'macro_F1'], '.2f')",
    "tfidf_acc": "round(board.loc['(a) TF-IDF + logistic regression', 'accuracy_%'], 1)",
    "tfidf_best_desk": "per_desk_tfidf.idxmax()", "tfidf_best_f1": "format(per_desk_tfidf.max(), '.2f')",
    "tt_market": "top_terms['market']", "tt_weather": "top_terms['weather']",
    "tfidf_worst_desk": "per_desk_tfidf.idxmin()", "tfidf_worst_f1": "format(per_desk_tfidf.min(), '.2f')",
    "nli_f1": "format(board.loc['(b) zero-shot NLI (DistilBERT-MNLI)', 'macro_F1'], '.2f')",
    "nli_desc_f1": "format(f1_nli_desc, '.2f')",
    "bge_zs_f1": "format(board.loc['(c) zero-shot bge (similarity to descriptions)', 'macro_F1'], '.2f')",
    "bge_lr_f1": "format(board.loc['(d) bge embeddings + logistic regression', 'macro_F1'], '.2f')",
    "bge_lr_acc": "round(board.loc['(d) bge embeddings + logistic regression', 'accuracy_%'], 1)",
    "ft_f1": "format(board.loc['(e) fine-tuned DistilBERT (seed 42)', 'macro_F1'], '.2f')",
    "ft_min": "format(min(ft_seed_f1.values()), '.2f')", "ft_max": "format(max(ft_seed_f1.values()), '.2f')",
    "ft_seconds": "round(ft_seconds)",
    "best_name": "best_name", "best_f1": "format(board.loc[best_name, 'macro_F1'], '.2f')",
    "conf1_true": "top_confusion.index[0][0]", "conf1_pred": "top_confusion.index[0][1]", "conf1_n": "int(top_confusion.iloc[0])",
    "n_cm_test": "int(test_df.code_mixed.sum())",
    "cm_f1": "format(best_cm_f1['code-mixed'], '.2f')", "en_f1": "format(best_cm_f1['English only'], '.2f')",
    "tau_tfidf_text": "('no threshold reaches 90 % accuracy' if tau_tfidf is None else f'a threshold of {tau_tfidf} would be needed')",
    "tau_best": "tau_best", "cov_best": "round(cov_best)", "acc_routed": "round(acc_routed, 1)", "acc_all": "round(acc_all, 1)",
    "to_human": "round(100 - cov_best)",
    "routed_vs_target": "(f'{acc_routed:.1f} %, close to the target' if abs(acc_routed - 90) <= 3 else "
                        "(f'{acc_routed:.1f} %, above the target' if acc_routed > 90 else f'{acc_routed:.1f} %, below the target'))",
    "x_cs1": "json.dumps({'desks': DESKS, 'best': best_name, 'tau': tau_best, 'n_test': len(test_df), "
             "'models': [{'name': n, 'f1': round(float(board.loc[n, 'macro_F1']), 3), 'acc': round(float(board.loc[n, 'accuracy_%']), 1), "
             "'conf': [round(float(v), 3) for v in test_probs[n].max(axis=1)], "
             "'ok': [int(v) for v in (np.array(DESKS)[test_probs[n].argmax(axis=1)] == test_df['label'].values)]} for n in board.index], "
             "'cm': confusion_matrix(test_df['label'], best_pred, labels=DESKS).tolist(), "
             "'random_f1': round(float(f1_random), 3), 'honest_f1': round(float(f1_honest), 3)})",
}
CHECKS["1"] = [
    "len(queries) == 704 and len(test_df) + len(train_df) == 704",
    "train_df.template_id.isin(test_df.template_id).sum() == 0",
    "10 < pct_code_mixed < 20",
    "f1_random > f1_honest + 0.3",
    "'near' in top_terms['market'].split(', ') and 'this' in top_terms['weather'].split(', ')",
    "shared_tpl > 90",
    "best_name == '(d) bge embeddings + logistic regression'",
    "board.loc['(c) zero-shot bge (similarity to descriptions)', 'macro_F1'] > board.loc['(a) TF-IDF + logistic regression', 'macro_F1']",
    "board.loc['(d) bge embeddings + logistic regression', 'macro_F1'] > board.loc['(c) zero-shot bge (similarity to descriptions)', 'macro_F1']",
    "board.loc['(d) bge embeddings + logistic regression', 'macro_F1'] > max(ft_seed_f1.values())",
    "f1_nli_desc < board.loc['(b) zero-shot NLI (DistilBERT-MNLI)', 'macro_F1']",
    "best_cm_f1['code-mixed'] < best_cm_f1['English only']",
    "tau_tfidf is None or tau_tfidf > 0.5",
    "tau_best is not None and acc_routed > acc_all and cov_best < 100",
    "abs(board.loc['(a) TF-IDF + logistic regression', 'macro_F1'] - f1_honest) < 1e-9",
]

# ==================================================================================================== CS2
NOTEBOOKS["2"] = dict(
    file="CS2_Literature_Mining", title="Case 2 · Literature mining: 960 abstracts for a review on millets and crop health",
    parts="homework (≈ 30 min) · keyword vs meaning search, a map of the literature, clusters, trends, a reading list",
    intro="""
A PG scholar at a millet research station is planning a review on **millets and crop health**: nutrition claims, the diseases and pests
that limit millet yields, and the new phone-based tools for diagnosing crop diseases. Reading 960 abstracts takes about two weeks. Can
text mining help her decide **what to read first** and **which themes are growing**? We compare keyword search with meaning-based
(embedding) search, draw a map of the literature, label clusters automatically, look at trends by year, and end with a reading list
with DOI links. The abstracts are real, openly licensed OpenAlex records.
""",
    cells=[
        SETUP_S3,
        M("## 1 · The scenario and the data"),
        M("""
**Who:** a researcher planning a review. **Problem:** too many abstracts, and the right papers do not always use her words (*ragi* or
*finger millet*? *smartphone app* or *mobile-based CNN*?). **Decision:** a reading list for week one, and a short note on which themes
are growing.

Each row of `agri_abstracts.csv` is one paper: title, year, DOI, journal, licence and abstract. The `topic` column is the **search
query** that found the paper (160 papers per query), not an expert's label: a paper on millet pests was found by the *millets*
query but is equally about pest management.
"""),
        FLOW("cs2_mining", "Literature mining: from 960 abstracts to a reading list"),
        C('''
papers = pd.read_csv(data_path("agri_abstracts.csv"))
papers["text"] = papers["title"].fillna("") + ". " + papers["abstract"].fillna("")
papers["n_words"] = papers["abstract"].str.split().str.len()
print(f"{len(papers)} abstracts, {papers.year.min()}-{papers.year.max()}, {papers.journal.nunique()} journals, "
      f"{papers.n_words.mean():.0f} words per abstract on average")
pd.DataFrame({"papers": papers.topic.value_counts(), "median_year": papers.groupby("topic").year.median()}).T
'''),
        C('''
by_year = papers.groupby("year").size()
plt.figure(figsize=(8, 3))
plt.bar(by_year.index, by_year.values, color=COL["blue"])
plt.xlabel("publication year"); plt.ylabel("abstracts"); plt.show()
share_recent = 100 * (papers.year >= 2023).mean()
print(f"{share_recent:.0f} % of the abstracts are from 2023 or later")
'''),
        I("""
The corpus has **{{n_papers}} abstracts** from **{{n_journals}} journals**, about {{mean_words}} words each. **{{share_recent}} %** are from
2023 or later. This is partly real growth and partly how the sample was drawn (open-access, CC-licensed records returned by a search
engine), so the year profile of the corpus is not a measure of research activity.
"""),
        M("## 2 · Keyword search (TF-IDF)"),
        M("""
Keyword search scores each abstract by the TF-IDF weights of the query words it contains: rare, specific words count more than common
ones. It is transparent and fast, but it finds only papers that **use the query's words**.
"""),
        C('''
from sklearn.feature_extraction.text import TfidfVectorizer
kw_vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.5)
X_kw = kw_vec.fit_transform(papers["text"])
print("TF-IDF matrix:", X_kw.shape, "(papers x terms)")

def keyword_scores(query):
    return (X_kw @ kw_vec.transform([query]).T).toarray().ravel()

QUERIES = ["ragi for diabetic patients",
           "diseases and insect pests that reduce millet yields",
           "smartphone apps that diagnose crop diseases from leaf photos"]
for q in QUERIES:
    s = keyword_scores(q)
    print(f"{q!r}: {(s > 0).sum()} abstracts contain at least one query word")
'''),
        M("## 3 · Meaning search with sentence embeddings (bge)"),
        M("""
An embedding model turns each abstract into a vector of 768 numbers such that texts with similar **meaning** lie close together. The
query is embedded the same way (bge adds a short instruction in front of search queries), and papers are ranked by **cosine
similarity** (the dot product of unit-length vectors). Embedding 960 abstracts takes about a minute on a laptop CPU and a few seconds
on a GPU; we save the matrix so that everything after this cell (and Case 3) can reuse it.
"""),
        HEAVY('''
import gc, time, torch
from transformers import AutoTokenizer, AutoModel
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print("device:", device, "| model downloaded on first use (Colab): BAAI/bge-base-en-v1.5, about 440 MB")
bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
bge_model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device).eval()
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

def bge_embed(texts, max_length=512, batch=16):
    """CLS-pooled, L2-normalised bge vectors (n_texts x 768); abstracts longer than 512 tokens are cut."""
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = bge_tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            out.append(torch.nn.functional.normalize(bge_model(**enc).last_hidden_state[:, 0], dim=-1).cpu().numpy())
    return np.vstack(out)

t0 = time.time()
emb_bge = bge_embed(papers["text"].tolist())
qemb_bge = bge_embed([QUERY_INSTRUCTION + q for q in QUERIES], max_length=64)
embed_s = time.time() - t0
n_truncated = int(sum(len(bge_tok(t)["input_ids"]) > 512 for t in papers["text"]))
print(f"{emb_bge.shape[0]} abstracts -> {emb_bge.shape} in {embed_s:.0f} s; {n_truncated} abstracts were longer than 512 tokens (cut)")
try:                                                     # compare with the copy shipped with the course
    emb_check = float(np.abs(emb_bge - load_npy("s3_abstract_emb_bge.npy").astype(np.float32)).max())
    print(f"largest difference from the course's saved copy: {emb_check:.4f} (float16 rounding)")
except Exception:
    emb_check = None
np.save("s3_abstract_emb_bge.npy", emb_bge.astype(np.float16))          # 1.5 MB: reused below and in Case 3
np.save("s3_query_emb_bge.npy", qemb_bge.astype(np.float16))
del bge_model; gc.collect()
'''),
        M("""
The next cells run **in your browser too**: they read the saved embedding matrix (and the three query vectors), so ranking is just a
matrix product in NumPy.
"""),
        C('''
E = load_npy("s3_abstract_emb_bge.npy").astype(np.float32)        # 960 x 768, rows of length 1
QE = load_npy("s3_query_emb_bge.npy").astype(np.float32)          # 3 x 768, the three QUERIES above
print("embeddings:", E.shape, "| row lengths", np.round(np.linalg.norm(E[:3], axis=1), 3))

def semantic_scores(qi):
    return E @ QE[qi]

def contains_query_word(i, query):
    words = [w for w in re.findall(r"[a-z]+", query.lower()) if w not in STOP and len(w) > 2]
    return any(re.search(r"\\b" + w, papers.text.iloc[i].lower()) for w in words)

import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as STOP
compare_rows, overlap10, no_word_hits = [], {}, {}
for qi, q in enumerate(QUERIES):
    sem, kw = semantic_scores(qi), keyword_scores(q)
    top_sem, top_kw = np.argsort(-sem)[:10], np.argsort(-kw)[:10]
    overlap10[q] = len(set(top_sem) & set(top_kw))
    no_word_hits[q] = sum(not contains_query_word(i, q) for i in top_sem)
    for rank in range(5):
        i, j = top_sem[rank], top_kw[rank]
        compare_rows.append({"query": q, "rank": rank + 1,
                             "meaning search (bge)": f"{papers.title[i][:70]} [{sem[i]:.2f}]",
                             "keyword search (TF-IDF)": f"{papers.title[j][:70]} [{kw[j]:.2f}]"})
search_compare = pd.DataFrame(compare_rows)
for q in QUERIES:
    print(f"{q!r}: top-10 lists share {overlap10[q]} papers; {no_word_hits[q]} of the top-10 meaning hits contain none of the query words")
search_compare[search_compare["query"] == QUERIES[0]].drop(columns="query").set_index("rank")
'''),
        C('''
search_compare[search_compare["query"] == QUERIES[2]].drop(columns="query").set_index("rank")
'''),
        I("""
For *"ragi for diabetic patients"* the two top-10 lists share only **{{ov_ragi}} paper(s)**, and **{{nw_ragi}} of the 10 meaning hits contain
none of the query words**: they speak of millets, *diabetes* or *glucose* instead. Keyword search, meanwhile, ranks a paper on
gluten-free foods first, because it happens to share some of the query's words. For the smartphone query the lists share
{{ov_phone}} paper(s): meaning search also ranks a paper that says *mobile application* instead of *smartphone app*. For the millet pests
query they share {{ov_pests}}. Neither list is "correct": keyword search is precise about words, embeddings about meaning,
and a careful reviewer runs both.
"""),
        TEACH("""
Ask a millet scientist in the room for a query in their own words and run Exercise 3 live (in Colab). The interesting moments are
when the two lists disagree; ask the room which list they would trust and why.
"""),
        M("## 4 · A map of the literature"),
        M("""
To see 960 abstracts at once we squeeze the 768 numbers into 2. **PCA** (browser) keeps the directions of largest variance;
**UMAP** (Colab) keeps each paper's nearest neighbours together, so groups show up more clearly. The axes have no units: only
closeness matters. Colours are the search topic.
"""),
        C('''
from sklearn.decomposition import PCA
pca_xy = PCA(n_components=2, random_state=0).fit_transform(E)
TOPIC_COL = dict(zip(sorted(papers.topic.unique()), [COL["rust"], COL["blue"], COL["teal"], COL["lime"], COL["navy"], "#6A4C93"]))
plt.figure(figsize=(7, 5))
for t, part in papers.groupby("topic"):
    plt.scatter(pca_xy[part.index, 0], pca_xy[part.index, 1], s=8, alpha=0.7, color=TOPIC_COL[t], label=t)
plt.xlabel("PCA 1"); plt.ylabel("PCA 2"); plt.legend(fontsize=8, markerscale=2); plt.show()
'''),
        HEAVY('''
try:
    import umap
    map_xy = umap.UMAP(n_neighbors=50, min_dist=0.8, metric="cosine", random_state=42).fit_transform(E)
    map_method = "UMAP"
except ImportError:                                   # Colab without umap-learn: t-SNE gives a similar picture
    from sklearn.manifold import TSNE
    map_xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=42).fit_transform(E)
    map_method = "t-SNE"
plt.figure(figsize=(7, 5.2))
for t, part in papers.groupby("topic"):
    plt.scatter(map_xy[part.index, 0], map_xy[part.index, 1], s=8, alpha=0.7, color=TOPIC_COL[t], label=t)
plt.xlabel(f"{map_method} 1"); plt.ylabel(f"{map_method} 2"); plt.legend(fontsize=8, markerscale=2); plt.show()
'''),
        M("## 5 · Clusters, automatic labels and trends"),
        M("""
**K-means** splits the embedding vectors into k groups whose members are close to the group mean. We choose k = 8 (a few more than the 6
search topics, to let sub-themes appear) and check the **silhouette** score (−1 to 1: how much closer a paper is to its own cluster
than to the next one). The **label** of a cluster is its five most distinctive TF-IDF terms: words much more common in the cluster than
in the whole corpus. Labels are generated, not checked by an expert.
"""),
        C('''
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
K_CLUSTERS = 8
km = KMeans(n_clusters=K_CLUSTERS, n_init=10, random_state=42).fit(E)
papers["cluster"] = km.labels_
sil = silhouette_score(E, km.labels_, metric="cosine")
ari = adjusted_rand_score(papers.topic, papers.cluster)
terms = np.array(kw_vec.get_feature_names_out())
overall = np.asarray(X_kw.mean(axis=0)).ravel()
labels_rows = []
for c in range(K_CLUSTERS):
    members = (papers.cluster == c).values
    lift = np.asarray(X_kw[members].mean(axis=0)).ravel() - overall
    main_topic = papers.topic[members].value_counts()
    labels_rows.append({"cluster": c, "papers": int(members.sum()), "label (top TF-IDF terms)": ", ".join(terms[np.argsort(-lift)[:5]]),
                        "main search topic": main_topic.index[0], "share_%": round(100 * main_topic.iloc[0] / members.sum()),
                        "median_year": int(papers.year[members].median())})
cluster_table = pd.DataFrame(labels_rows).set_index("cluster")
CLUSTER_LABEL = {c: r["label (top TF-IDF terms)"].split(", ")[:3] for c, r in cluster_table.iterrows()}
print(f"k = {K_CLUSTERS}: silhouette {sil:.3f} | agreement with the search topics (adjusted Rand index) {ari:.2f}")
cluster_table
'''),
        I("""
The silhouette is only **{{sil}}**: the clusters touch each other, as research themes do. Agreement with the search topics is
**ARI {{ari}}** (1 = identical), so the clusters mostly rediscover the queries, with two useful refinements: the millets papers split into
**{{millet_clusters}} clusters** (*{{millet_label_a}}* and *{{millet_label_b}}*), and the crop-yield papers into {{yield_clusters}}
(*{{yield_label_a}}* and *{{yield_label_b}}*: classical machine learning versus deep learning). These sub-themes are what a reviewer can use as section headings,
after reading a few papers in each.
"""),
        C('''
# Share of each period's papers that fall in each cluster (shares, because the corpus has many more recent papers)
periods = pd.cut(papers.year, [2009, 2019, 2022, 2024, 2026], labels=["2010-19", "2020-22", "2023-24", "2025-26"])
trend = pd.crosstab(papers.cluster, periods, normalize="columns") * 100
plt.figure(figsize=(8, 4))
palette = [COL["navy"], COL["teal"], COL["rust"], COL["lime"], COL["blue"], COL["grey"], "#6A4C93", "#D4A017"]
for c in trend.index:
    plt.plot(trend.columns.astype(str), trend.loc[c], marker="o", color=palette[c], label=f"{c}: {', '.join(CLUSTER_LABEL[c][:2])}")
plt.ylabel("% of the period's abstracts"); plt.xlabel("publication period")
plt.legend(fontsize=7.5, ncol=2, loc="upper left"); plt.show()
disease_cluster = int(cluster_table[cluster_table["main search topic"] == "crop disease"]["papers"].idxmax())
trend.round(1)
'''),
        I("""
The cluster led by *{{dis_label}}* holds **{{dis_old}} %** of the 2010-19 abstracts and **{{dis_new}} %** of the 2025-26 abstracts: in this
sample, disease detection is the fastest-growing theme. Read this as a hint to check with a proper bibliometric search, not
as a count of all research: the corpus has 160 papers per query and only CC-licensed open-access records.
"""),
        M("## 6 · Decision: a reading list for week one"),
        M("""
For the review we combine the two millet questions: each paper gets its **best** similarity to either query, and we list the top 12
with DOI links, year, licence and cluster label. The list is a starting point for reading, not a verdict on quality.
"""),
        C('''
review_score = np.maximum(semantic_scores(0), semantic_scores(1))
top12 = np.argsort(-review_score)[:12]
reading = papers.loc[top12, ["title", "year", "journal", "license", "doi", "cluster"]].copy()
reading.insert(0, "score", review_score[top12].round(3))
reading["cluster_label"] = reading.cluster.map(lambda c: ", ".join(CLUSTER_LABEL[c]))
reading_html = "".join(f"<tr><td>{r.score}</td><td><a href='{r.doi}' target='_blank'>{r.title}</a></td><td>{r.year}</td>"
                       f"<td>{r.license}</td><td>{r.cluster_label}</td></tr>" for r in reading.itertuples())
display(HTML("<table><thead><tr><th>score</th><th>title (DOI link)</th><th>year</th><th>licence</th><th>cluster</th></tr></thead>"
             f"<tbody>{reading_html}</tbody></table>"))
reading.drop(columns="cluster").to_csv("s3_reading_list.csv", index=False)
offer_download("s3_reading_list.csv")
'''),
        I("""
The reading list starts with *{{read_first}}* ({{read_first_year}}). **{{read_recent}} of the 12** papers are from 2023 or later and
{{read_ccby}} carry the most open licence (CC BY). **Decision:** read these 12 abstracts' full texts in week one, use the cluster labels as
draft section headings, and repeat keyword searches for the exact terms (*Pyricularia*, *blast*, *Eleusine*) that embeddings may rank
low.

**Limitations.** (1) The topic is the **search query** that found a paper, not an expert label, and the queries overlap. (2) Only
**abstracts**, so a claim found here must be checked in the full paper. (3) The corpus is a sample of open-access, CC-licensed records;
an absent theme may simply be outside the sample (for example, finger millet blast barely appears). (4) bge is an English model and
cuts abstracts after 512 tokens. (5) Cluster labels and trends depend on k and on the sample; treat them as hypotheses.
"""),
        M("## 7 · Exercises"),
        X("Exercise 1 · More like this",
          """A good paper leads to other good papers. Find the 5 abstracts most similar to the paper *"Footprint of Millets on Type 2 Diabetic
Mellitus: A short review"*, using only the saved embeddings (no model needed: runs in the browser).""",
          '''
seed_paper = papers.index[papers.title.str.startswith("Footprint of Millets")][0]
sims = E @ E[____]
sims[seed_paper] = -1                     # do not return the paper itself
nearest = np.argsort(-sims)[:____]
papers.loc[nearest, ["title", "year"]].assign(similarity=sims[nearest].round(3))
''',
          '''
seed_paper = papers.index[papers.title.str.startswith("Footprint of Millets")][0]
sims = E @ E[seed_paper]
sims[seed_paper] = -1                     # do not return the paper itself
nearest = np.argsort(-sims)[:5]
papers.loc[nearest, ["title", "year"]].assign(similarity=sims[nearest].round(3))
'''),
        X("Exercise 2 · How many clusters?",
          """Compute the silhouette score for k = 4, 6, 8, 10 and 12. Which k has the highest silhouette? Would you choose it for a review?
(Runs in the browser in a few seconds.)""",
          '''
for k in [4, 6, 8, 10, 12]:
    labels_k = KMeans(n_clusters=____, n_init=5, random_state=42).fit_predict(E)
    print(k, round(silhouette_score(E, ____, metric="cosine"), 3))
''',
          '''
for k in [4, 6, 8, 10, 12]:
    labels_k = KMeans(n_clusters=k, n_init=5, random_state=42).fit_predict(E)
    print(k, round(silhouette_score(E, labels_k, metric="cosine"), 3))
'''),
        M("""
### ✍ Exercise 3 · Your own query (Colab)
Write a query in your own words (for example *"zinc and iron biofortification of pearl millet"*), embed it with bge and compare the top 5
with keyword search. The solution reloads bge, so it needs Colab or Jupyter.
"""),
        HEAVY('''
# Exercise 3 · solution
my_query = "zinc and iron biofortification of pearl millet"
bge_model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device).eval()
my_vec = bge_embed([QUERY_INSTRUCTION + my_query], max_length=64)[0]
del bge_model; gc.collect()
my_sem, my_kw = E @ my_vec, keyword_scores(my_query)
pd.DataFrame({"meaning search": [papers.title[i][:75] for i in np.argsort(-my_sem)[:5]],
              "keyword search": [papers.title[i][:75] for i in np.argsort(-my_kw)[:5]]}, index=range(1, 6))
'''),
    ])

KEYS["2"] = {
    "n_papers": "len(papers)", "n_journals": "papers.journal.nunique()", "mean_words": "round(papers.n_words.mean())",
    "share_recent": "round(share_recent)",
    "ov_ragi": "overlap10[QUERIES[0]]", "nw_ragi": "no_word_hits[QUERIES[0]]",
    "ov_pests": "overlap10[QUERIES[1]]", "ov_phone": "overlap10[QUERIES[2]]",
    "n_truncated": "n_truncated", "embed_s": "round(embed_s)", "emb_check": "round(emb_check, 4)",
    "sil": "round(sil, 2)", "ari": "round(ari, 2)",
    "millet_clusters": "int((cluster_table['main search topic'] == 'millets').sum())",
    "millet_label_a": "cluster_table[cluster_table['main search topic'] == 'millets']['label (top TF-IDF terms)'].iloc[0]",
    "millet_label_b": "cluster_table[cluster_table['main search topic'] == 'millets']['label (top TF-IDF terms)'].iloc[1]",
    "yield_label_a": "cluster_table[cluster_table['main search topic'] == 'crop yield']['label (top TF-IDF terms)'].iloc[0]",
    "yield_label_b": "cluster_table[cluster_table['main search topic'] == 'crop yield']['label (top TF-IDF terms)'].iloc[1]",
    "yield_clusters": "int((cluster_table['main search topic'] == 'crop yield').sum())",
    "dis_label": "', '.join(CLUSTER_LABEL[disease_cluster])",
    "dis_old": "round(trend.loc[disease_cluster, '2010-19'], 1)", "dis_new": "round(trend.loc[disease_cluster, '2025-26'], 1)",
    "read_first": "reading.title.iloc[0]", "read_first_year": "int(reading.year.iloc[0])",
    "read_recent": "int((reading.year >= 2023).sum())", "read_ccby": "int((reading.license == 'cc-by').sum())",
    "map_method": "map_method",
    "x_cs2": "json.dumps({'map_method': map_method, 'k': K_CLUSTERS, "
             "'labels': {int(c): ', '.join(v) for c, v in CLUSTER_LABEL.items()}, "
             "'pts': [[round(float(map_xy[i, 0]), 3), round(float(map_xy[i, 1]), 3), int(papers.cluster[i]), papers.topic[i], int(papers.year[i]), "
             "papers.title[i][:110], papers.doi[i], papers.journal[i] if isinstance(papers.journal[i], str) else ''] for i in range(len(papers))], "
             "'reading': [{'title': r.title, 'year': int(r.year), 'doi': r.doi, 'score': float(r.score)} for r in reading.itertuples()]}, ensure_ascii=False)",
}
CHECKS["2"] = [
    "len(papers) == 960",
    "emb_check is not None and emb_check < 0.01",
    "np.allclose(np.linalg.norm(E, axis=1), 1, atol=0.01)",
    "overlap10[QUERIES[0]] <= 3 and no_word_hits[QUERIES[0]] >= 3",
    "overlap10[QUERIES[2]] <= 5",
    "0 < sil < 0.4",
    "0.4 < ari < 0.95",
    "(cluster_table['main search topic'] == 'millets').sum() == 2",
    "(cluster_table['main search topic'] == 'crop yield').sum() == 2",
    "sorted(['machine' in l for l in cluster_table[cluster_table['main search topic'] == 'crop yield']['label (top TF-IDF terms)']]) == [False, True]",
    "any('deep' in l for l in cluster_table[cluster_table['main search topic'] == 'crop yield']['label (top TF-IDF terms)'])",
    "trend.loc[disease_cluster, '2025-26'] > 2 * trend.loc[disease_cluster, '2010-19']",
    "(trend['2025-26'] - trend['2010-19']).idxmax() == disease_cluster",
    "any('mobile application' in papers.title[i].lower() for i in np.argsort(-semantic_scores(2))[:10])",
    "not any('mobile application' in papers.title[i].lower() for i in np.argsort(-keyword_scores(QUERIES[2]))[:10])",
    "'gluten' in papers.title[np.argsort(-keyword_scores(QUERIES[0]))[0]].lower()",
    "(papers.text.str.lower().str.contains('blast')).sum() < 10",
    "reading.year.iloc[0] > 2000",
]

# ==================================================================================================== CS3
NOTEBOOKS["3"] = dict(
    file="CS3_RAG_Ask_The_Literature", title="Case 3 · Ask the literature: retrieval-augmented answers with sources",
    parts="≈ 12 min live · retrieval, grounded prompt, Qwen2.5-0.5B, no-retrieval comparison, faithfulness check, refusal rule, Kannada",
    intro="""
An extension scientist at a Krishi Vigyan Kendra (KVK) receives questions that the helpline desks of Case 1 forward to her: *"which
millets are good for people with diabetes?"*, *"how do we manage fall armyworm without spraying every week?"*. She wants a draft
answer **backed by published sources**, with the sources listed so that she can check them. **Retrieval-augmented generation (RAG)**
does this: find the most relevant abstracts first, then ask a language model to answer **only from them**, citing each source. We build
the whole pipeline with small open models, compare it with the same model answering from memory, check the answers, and add a rule
that refuses when the literature has nothing relevant.
""",
    cells=[
        SETUP_S3,
        M("## 1 · The scenario, the questions and the index"),
        M("""
**Who:** a KVK extension scientist. **Problem:** fast, sourced draft answers to farmers' questions. **Decision:** when may a RAG
draft go to a farmer, and when must a person check or write the answer?

Three questions: two that the abstracts can answer, and one (a market price today) that no research abstract can answer.

**Chunks.** RAG retrieves *chunks* of text. Our abstracts average about 216 words, short enough to be one chunk each (long PDFs would be
cut into passages of a few hundred words, with some overlap). Each chunk is one numbered source with its title, year and DOI.
"""),
        FLOW("cs3_rag", "Retrieval-augmented generation: ask the literature"),
        C('''
papers = pd.read_csv(data_path("agri_abstracts.csv"))
papers["text"] = papers["title"].fillna("") + ". " + papers["abstract"].fillna("")
words = papers["abstract"].str.split().str.len()
QUESTIONS = ["Which millets are good for people with diabetes, and why?",
             "How can fall armyworm in maize be managed without relying only on chemical insecticides?",
             "What is today's market price of tomato in Kolar APMC?"]
n_long = int((words * 1.3 > 512).sum())           # rough rule: 1 English word is about 1.3 tokens
print(f"{len(papers)} chunks (one abstract each): median {words.median():.0f} words, longest {words.max()} words")
print(f"about {n_long} abstracts may exceed bge's 512-token limit and are cut at the end")
'''),
        M("""
### A keyword retriever first (runs in your browser)
Before any neural model, a TF-IDF retriever already returns *something* for each question. Notice what it does with the third question.
"""),
        C('''
from sklearn.feature_extraction.text import TfidfVectorizer
rvec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.5)
R = rvec.fit_transform(papers["text"])
for q in QUESTIONS:
    s = (R @ rvec.transform([q]).T).toarray().ravel()
    top = np.argsort(-s)[:3]
    print(q)
    for i in top:
        print(f"   {s[i]:.3f}  {papers.title[i][:90]}")
'''),
        I("""
Keyword retrieval returns three papers even for the tomato-price question (the best has score {{kw_q3_best}}), because some abstracts
contain *tomato*, *market* or *price*. A retriever always returns its top k; **it never says "nothing relevant"** unless we add a rule.
"""),
        M("## 2 · Retrieval with bge embeddings, and a refusal rule"),
        M("""
We reuse the bge vectors of the 960 abstracts computed in Case 2 (the file `s3_abstract_emb_bge.npy`), embed each question with the
same model and take the **top k = 4** abstracts by cosine similarity. **Refusal rule:** if even the best abstract scores below
**0.60**, the system answers *"I cannot answer this from the research literature"* and does not call the language model. The value 0.60
was set by looking at a handful of in-scope and out-of-scope questions; a real service must tune it on a few hundred real questions.
"""),
        HEAVY('''
import gc, time, torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
print("device:", device)
print("Models downloaded on first use (Colab): BAAI/bge-base-en-v1.5 about 440 MB, Qwen/Qwen2.5-0.5B-Instruct about 1 GB, "
      "facebook/nllb-200-distilled-600M about 2.5 GB (only if RUN_NLLB = True).")
TOP_K, REFUSE_BELOW = 4, 0.60
E = load_npy("s3_abstract_emb_bge.npy").astype(np.float32)          # computed in Case 2: 960 x 768
bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
bge_model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device).eval()

def embed_question(q):
    enc = bge_tok(["Represent this sentence for searching relevant passages: " + q], return_tensors="pt").to(device)
    with torch.no_grad():
        return torch.nn.functional.normalize(bge_model(**enc).last_hidden_state[:, 0], dim=-1).cpu().numpy()[0]

retrieved = {}
for q in QUESTIONS:
    s = E @ embed_question(q)
    top = np.argsort(-s)[:TOP_K]
    retrieved[q] = [(int(i), float(s[i])) for i in top]
    print(f"\\n{q}\\n   best score {s[top[0]]:.3f} -> {'ANSWER' if s[top[0]] >= REFUSE_BELOW else 'REFUSE'}")
    for r, (i, sc) in enumerate(retrieved[q], 1):
        print(f"   [{r}] {sc:.3f}  {papers.title[i][:85]} ({papers.year[i]})")
best_scores = {q: retrieved[q][0][1] for q in QUESTIONS}
del bge_model; gc.collect()
'''),
        I("""
The two in-scope questions find abstracts with best scores **{{best_q1}}** and **{{best_q2}}**; the market-price question reaches only
**{{best_q3}}**, below the 0.60 threshold, so the refusal rule stops it before any text is generated. Scores between about 0.5 and 0.6 are
"related words, wrong question": the retrieved papers mention tomato or markets but not today's price in Kolar.
"""),
        M("## 3 · A grounded prompt and a small open language model"),
        M("""
The prompt gives the model the numbered sources and strict instructions: use only these facts, 2 to 4 sentences, a source number after
each sentence. We use **Qwen2.5-0.5B-Instruct** (half a billion parameters, runs on a laptop CPU) with its **chat template** and
**greedy decoding** (always the most likely next token), so the saved answers below are reproducible; sampling would give a different
answer on every run. Each abstract is shortened to its first 120 words to keep the prompt small.

**Want better answers?** In Colab choose *Runtime → Change runtime type → T4 GPU* and set `LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"`
(about 3 GB) in the next cell; nothing else changes. Larger instruction-tuned models cite and summarise far more reliably.
"""),
        HEAVY('''
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"          # in Colab with a GPU try "Qwen/Qwen2.5-1.5B-Instruct"
llm_tok = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(LLM_NAME).to(device).eval()
print(LLM_NAME, f"{sum(p.numel() for p in llm.parameters()) / 1e6:.0f} M parameters")

def generate(messages, max_new_tokens=220):
    """Greedy generation with the model's chat template; returns the reply text."""
    prompt = llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = llm_tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = llm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=llm_tok.eos_token_id)
    return llm_tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def shorten(text, n=120):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")

def grounded_messages(question, hits):
    sources = "\\n\\n".join(f"[{r}] {papers.title[i]} ({papers.year[i]}). {shorten(papers.abstract[i])}" for r, (i, _) in enumerate(hits, 1))
    return [{"role": "system", "content": "You are a careful agricultural extension assistant."},
            {"role": "user", "content": f"Read the sources and answer the question.\\n\\n{sources}\\n\\nQuestion: {question}\\n\\n"
                                        "Instructions: use only facts from the sources; write 2 to 4 sentences; "
                                        "after each sentence write the source number in square brackets, e.g. [1]."}]

demo_prompt = grounded_messages(QUESTIONS[0], retrieved[QUESTIONS[0]])[1]["content"]
print(f"\\nThe prompt for question 1 ({len(llm_tok(demo_prompt)['input_ids'])} tokens), first 900 characters:\\n")
print(demo_prompt[:900], "...")
'''),
        HEAVY('''
REFUSAL = "I cannot answer this from the research literature in this collection. Please ask the relevant desk or a subject expert."
rag_record = []
t0 = time.time()
for q in QUESTIONS:
    hits = retrieved[q]
    if best_scores[q] < REFUSE_BELOW:
        answer, refused = REFUSAL, True
    else:
        answer, refused = generate(grounded_messages(q, hits)), False
    rag_record.append({"question": q, "refused": refused, "answer": answer,
                       "sources": [{"n": r, "idx": i, "title": papers.title[i], "year": int(papers.year[i]), "doi": papers.doi[i], "score": round(s, 3)}
                                   for r, (i, s) in enumerate(hits, 1)]})
    print("=" * 100, f"\\nQ: {q}\\n\\nRAG answer:\\n{answer}\\n")
    if not refused:
        for src in rag_record[-1]["sources"]:
            print(f"  [{src['n']}] {src['title'][:80]} ({src['year']}) {src['doi']}")
rag_seconds = (time.time() - t0) / 2
'''),
        M("## 4 · The same model without retrieval"),
        M("""
Now the same model, same greedy decoding, but **no sources**: it must answer from what it absorbed during training. Read the answers
carefully; they sound just as confident.
"""),
        HEAVY('''
closed_record = {}
for q in QUESTIONS:
    closed_record[q] = generate([{"role": "system", "content": "You are an agricultural extension assistant. Keep the answer under 120 words."},
                                 {"role": "user", "content": q}])
    print("=" * 100, f"\\nQ: {q}\\n\\nNo-retrieval answer:\\n{closed_record[q]}\\n")

# What would RAG have said about the market price if we had NOT applied the refusal rule?
forced_q3 = generate(grounded_messages(QUESTIONS[2], retrieved[QUESTIONS[2]]))
print("=" * 100, f"\\nQuestion 3 with the refusal rule switched off (sources scored {best_scores[QUESTIONS[2]]:.2f} at best):\\n{forced_q3}")
'''),
        I("""
Without retrieval the model answers every question fluently, with **no source** a scientist could check. For the market-price question,
switching the refusal rule off makes the RAG prompt answer from unrelated sources: *"{{forced_q3_short}}"*. The retrieved papers
contain no tomato price for Kolar, so whatever number or claim appears there is **invented or misattributed**. Retrieval reduces
hallucination only when the sources really contain the answer; the refusal rule protects the rest.
"""),
        M("## 5 · A simple faithfulness check"),
        M("""
Does each sentence of an answer actually come from the source it cites? A full check needs a person (or a second model), but a simple
automatic screen catches many problems. For every sentence we (1) read the cited numbers [n], (2) flag a citation of a source that
does not exist, (3) take the sentence's content words (no stop words, at least 4 letters, compared by their first 5 letters so that
*pesticides* matches *pesticide*) and measure what share of them appear in the cited source. Sentences without a valid citation, or
with less than half of their words in the source, are flagged. The checker itself is plain Python and **runs in your browser**.
"""),
        C('''
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\\s+|\\n+", text.strip())
    return [p.strip() for p in parts if len(re.findall(r"[A-Za-z]{3,}", p)) >= 3]

def content_stems(text):
    words = re.findall(r"[a-z]{4,}", re.sub(r"\\[\\d+\\]", " ", text.lower()))
    return {w[:5] for w in words if w not in ENGLISH_STOP_WORDS}

def check_faithfulness(answer, source_texts, min_support=0.5):
    """One row per sentence: cited sources, share of its content words found in the cited source(s), and a flag."""
    rows = []
    for sent in split_sentences(answer):
        cited = [int(n) for n in re.findall(r"\\[(\\d+)\\]", sent)]
        valid = [n for n in cited if 1 <= n <= len(source_texts)]
        stems = content_stems(sent)
        support = max((len(stems & content_stems(source_texts[n - 1])) / max(len(stems), 1) for n in valid), default=0.0)
        best_src = max(range(1, len(source_texts) + 1), key=lambda n: len(stems & content_stems(source_texts[n - 1])))
        if cited and len(valid) < len(cited):
            flag = "cites a source that does not exist"
        elif not valid:
            flag = "no citation"
        elif support < min_support:
            flag = "weak support"
        else:
            flag = "supported"
        rows.append({"sentence": sent, "cited": cited, "support": round(support, 2), "flag": flag, "best_matching_source": best_src})
    return pd.DataFrame(rows)

# A toy test you can edit: source [1] says something about drip irrigation; the second sentence is invented
toy_sources = ["Drip irrigation reduced water use by 30 percent in tomato and increased yield in a two-year field trial."]
toy_answer = "Drip irrigation reduced water use by about 30 percent in tomato [1]. It also doubles farmer income in every district [1]."
check_faithfulness(toy_answer, toy_sources)
'''),
        HEAVY('''
faith_tables = {}
for rec in rag_record + [{"question": QUESTIONS[2] + " (refusal switched off)", "answer": forced_q3,
                          "sources": rag_record[2]["sources"], "refused": False}]:
    if rec["refused"]:
        continue
    src_texts = [papers.text[s["idx"]] for s in rec["sources"]]
    faith_tables[rec["question"]] = check_faithfulness(rec["answer"], src_texts)
for q in QUESTIONS[:2]:                                  # the no-retrieval answers, checked against the same retrieved sources
    src_texts = [papers.text[i] for i, _ in retrieved[q]]
    faith_tables[q + " (no retrieval)"] = check_faithfulness(closed_record[q], src_texts)
faith_summary = pd.DataFrame({q: t["flag"].value_counts() for q, t in faith_tables.items()}).fillna(0).astype(int).T
for q, t in faith_tables.items():
    print("\\n" + q)
    for r in t.itertuples():
        print(f"   [{r.flag:34s}] support {r.support:.2f} | {r.sentence[:110]}")
faith_summary
'''),
        I("""
Across the two answered questions, the RAG answers have **{{rag_supported}} supported sentence(s)** out of {{rag_sentences}}; the screen
flags **{{rag_nocite}}** sentence(s) without a citation and **{{rag_badcite}}** citing a source number that does not exist (the prompt gave
only {{top_k}} sources). The no-retrieval answers, checked against the same sources, have {{closed_supported}} supported sentence(s) out of
{{closed_sentences}}.

Read the RAG answers themselves, too. The 0.5 B model did not write an answer with citations: it wrote **one numbered line per source**,
a summary of each abstract, and in the fall-armyworm answer it kept numbering past [4] and was cut off by the token limit. Two of its
"supported" lines summarise the sources on nematodes and on millet pests: their words are in the cited source, but they **do not answer a
question about fall armyworm in maize**. Word overlap catches invented citations and off-source sentences; it cannot judge relevance or
subtle distortion. A person must read the flagged and the unflagged sentences before anything reaches a farmer.
"""),
        TEACH("""
Put a RAG answer and the no-retrieval answer side by side on the screen and ask which one the room would forward to a farmer. Most
people trust the fluent one; then show the faithfulness table. The lesson is "check the sources", not "RAG is safe".
"""),
        M("## 6 · Optional: the answer in Kannada (NLLB-200)"),
        M("""
Farmers in Karnataka should get answers in Kannada. **NLLB-200** (Meta's *No Language Left Behind* model, 600 M parameters, distilled)
translates between 200 languages, including Kannada (`kan_Knda`). It downloads about 2.5 GB, so it is behind a switch: set
`RUN_NLLB = False` to skip it. We translate sentence by sentence (long inputs are more often truncated or garbled) after removing the
source numbers. **A Kannada speaker must check every translation**: technical terms are often translated word by word.
"""),
        HEAVY('''
RUN_NLLB = True                                         # set to False to skip the 2.5 GB download
del llm; gc.collect()                                   # free the language model first: one model in memory at a time
if RUN_NLLB:
    from transformers import AutoModelForSeq2SeqLM
    nllb_tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn")
    nllb = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(device).eval()
    english = [re.sub(r"\\s*\\[\\d+\\]", "", s).strip() for s in split_sentences(rag_record[1]["answer"])]
    enc = nllb_tok(english, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = nllb.generate(**enc, forced_bos_token_id=nllb_tok.convert_tokens_to_ids("kan_Knda"), max_new_tokens=160, do_sample=False)
    kannada = nllb_tok.batch_decode(out, skip_special_tokens=True)
    for en, kn in zip(english, kannada):
        print("EN:", en, "\\nKN:", kn, "\\n")
    del nllb; gc.collect()
'''),
        I("""
The Kannada output looks fluent, but it has **not been checked by a Kannada speaker** for this course, and even a quick look shows
problems with technical words: *biopesticides* is rendered correctly as ಜೈವಿಕ ಕೀಟನಾಶಕಗಳು in the second sentence, but as ಜೈವಿಕ
ಪಳೆಯುಳಿಕೆಗಳ (*biological fossils*) in the seventh. In a separate test while preparing the course, NLLB turned *fall armyworm* into roughly
*"autumn military worm"*. Pest, disease and product names need a glossary or a human translator; a wrong name in an advisory can send a
farmer to the wrong remedy.
"""),
        M("## 7 · Decision: when is RAG fit for advisory use?"),
        I("""
**Decision for the KVK.** Use RAG to draft answers **for staff**, not to answer farmers directly, under four rules:
(1) refuse when the best retrieval score is below the threshold (here 0.60; the market-price question scored {{best_q3}});
(2) show every source with its DOI next to the answer; (3) run the faithfulness screen and send any answer with a flagged sentence
back to a person; (4) a subject-matter specialist signs off any advice on pesticide doses, chemicals, finance or health (the millet and
diabetes answer is a health claim). The no-retrieval model must not be used for advice at all.

**Limitations.** The index has only 960 abstracts, so most farmer questions are out of scope; abstracts are summaries, not full
methods or doses; a 0.5-billion-parameter model summarises and cites poorly (a 1.5-7 B model on a GPU does much better, and a hosted
model better still, at the cost of sending data outside); the threshold was set on three questions; the word-overlap check is a screen,
not proof; and the Kannada translation needs a human check. Each draft took about **{{rag_seconds}} s** on a laptop CPU.
"""),
        M("## 8 · Exercises"),
        X("Exercise 1 · Catch an invented claim",
          """Write an answer about the toy drip-irrigation source with one correct sentence and one sentence that cites a source number that
does not exist (for example [3]). Run the checker. Which flag does each sentence get? Runs in the browser.""",
          '''
my_answer = "Drip irrigation cut water use by 30 percent in tomato [1]. ____ [3]."
check_faithfulness(my_answer, ____)
''',
          '''
my_answer = "Drip irrigation cut water use by 30 percent in tomato [1]. Farmers should apply urea every week during flowering [3]."
check_faithfulness(my_answer, toy_sources)
'''),
        X("Exercise 2 · How many sources?",
          """With the keyword retriever, print the top 6 papers for a question of your own (for example *"Does drip irrigation save water in
sugarcane?"*). Would 4 sources be enough? Runs in the browser.""",
          '''
my_q = "Does drip irrigation save water in sugarcane?"
s = (R @ rvec.transform([____]).T).toarray().ravel()
for i in np.argsort(-s)[:____]:
    print(f"{s[i]:.3f}  {papers.title[i][:90]}")
''',
          '''
my_q = "Does drip irrigation save water in sugarcane?"
s = (R @ rvec.transform([my_q]).T).toarray().ravel()
for i in np.argsort(-s)[:6]:
    print(f"{s[i]:.3f}  {papers.title[i][:90]}")
'''),
        M("""
### ✍ Exercise 3 · Your own question through the full pipeline (Colab)
Ask your own question. The solution reloads bge and Qwen, applies the refusal rule, generates and checks the answer. In Colab with a
T4 GPU, also try `LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"` and compare the faithfulness table.
"""),
        HEAVY('''
# Exercise 3 · solution
my_question = "Does drip irrigation save water and increase yield?"
bge_model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").to(device).eval()
s = E @ embed_question(my_question)
del bge_model; gc.collect()
hits = [(int(i), float(s[i])) for i in np.argsort(-s)[:TOP_K]]
print(f"best retrieval score {hits[0][1]:.3f}")
if hits[0][1] < REFUSE_BELOW:
    print(REFUSAL)
else:
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME).to(device).eval()
    my_answer = generate(grounded_messages(my_question, hits))
    del llm; gc.collect()
    print(my_answer, "\\n")
    for r, (i, sc) in enumerate(hits, 1):
        print(f"  [{r}] {sc:.3f} {papers.title[i][:80]} {papers.doi[i]}")
    display(check_faithfulness(my_answer, [papers.text[i] for i, _ in hits]))
'''),
    ])

KEYS["3"] = {
    "n_long": "n_long",
    "kw_q3_best": "round(float(np.sort((R @ rvec.transform([QUESTIONS[2]]).T).toarray().ravel())[-1]), 3)",
    "best_q1": "round(best_scores[QUESTIONS[0]], 2)", "best_q2": "round(best_scores[QUESTIONS[1]], 2)",
    "best_q3": "round(best_scores[QUESTIONS[2]], 2)",
    "top_k": "TOP_K",
    "forced_q3_short": "(lambda t: t if len(t) <= 220 else t[:217].rsplit(' ', 1)[0] + ' ...')(' '.join(forced_q3.split()))",
    "rag_sentences": "int(sum(len(faith_tables[q]) for q in QUESTIONS[:2]))",
    "rag_supported": "int(sum((faith_tables[q].flag == 'supported').sum() for q in QUESTIONS[:2]))",
    "rag_nocite": "int(sum((faith_tables[q].flag == 'no citation').sum() for q in QUESTIONS[:2]))",
    "rag_badcite": "int(sum((faith_tables[q].flag == 'cites a source that does not exist').sum() for q in QUESTIONS[:2]))",
    "closed_sentences": "int(sum(len(faith_tables[q + ' (no retrieval)']) for q in QUESTIONS[:2]))",
    "closed_supported": "int(sum((faith_tables[q + ' (no retrieval)'].flag == 'supported').sum() for q in QUESTIONS[:2]))",
    "rag_seconds": "round(rag_seconds)",
    "x_cs3": "json.dumps({'threshold': REFUSE_BELOW, 'model': LLM_NAME, 'questions': [dict(r, closed=closed_record[r['question']], "
             "faith=faith_tables[r['question']].to_dict('records') if r['question'] in faith_tables else [], "
             "closed_faith=faith_tables[r['question'] + ' (no retrieval)'].to_dict('records') if r['question'] + ' (no retrieval)' in faith_tables else [], "
             "forced=(forced_q3 if r['refused'] else None), "
             "forced_faith=(faith_tables[r['question'] + ' (refusal switched off)'].to_dict('records') if r['refused'] else [])) "
             "for r in rag_record], 'kannada': (list(zip(english, kannada)) if RUN_NLLB else [])}, ensure_ascii=False, default=str)",
}
CHECKS["3"] = [
    "len(papers) == 960 and len(QUESTIONS) == 3",
    "best_scores[QUESTIONS[0]] >= REFUSE_BELOW and best_scores[QUESTIONS[1]] >= REFUSE_BELOW",
    "best_scores[QUESTIONS[2]] < REFUSE_BELOW",
    "rag_record[2]['refused'] and not rag_record[0]['refused'] and not rag_record[1]['refused']",
    "float(np.sort((R @ rvec.transform([QUESTIONS[2]]).T).toarray().ravel())[-1]) > 0",
    "all(len(rag_record[i]['answer']) > 40 for i in (0, 1))",
    "sum((faith_tables[q].flag == 'supported').sum() for q in QUESTIONS[:2]) < sum(len(faith_tables[q]) for q in QUESTIONS[:2])",
    "any(('nematode' in r.sentence.lower()) and r.flag == 'supported' for r in faith_tables[QUESTIONS[1]].itertuples())",
    "any(('millet' in r.sentence.lower()) and r.flag == 'supported' for r in faith_tables[QUESTIONS[1]].itertuples())",
    "re.match(r'\\s*\\[1\\]', rag_record[0]['answer']) and re.match(r'\\s*\\[1\\]', rag_record[1]['answer'])",
    "max(int(n) for n in re.findall(r'\\[(\\d+)\\]', rag_record[1]['answer'])) > TOP_K",
    "not rag_record[1]['answer'].rstrip().endswith('.')",
    "not RUN_NLLB or ('ಜೈವಿಕ ಕೀಟನಾಶಕ' in kannada[1] and 'ಪಳೆಯುಳಿಕೆ' in kannada[6])",
    "check_faithfulness(toy_answer, toy_sources).flag.tolist()[0] == 'supported'",
    "check_faithfulness(toy_answer, toy_sources).flag.tolist()[1] == 'weak support'",
    "sum(len(faith_tables[q]) for q in QUESTIONS[:2]) >= 2",
    "not RUN_NLLB or all(re.search('[\\u0C80-\\u0CFF]', k) for k in kannada)",
]
