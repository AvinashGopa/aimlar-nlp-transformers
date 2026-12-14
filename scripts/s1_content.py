"""Session 1 · Text mining: practical notebook (Part B).

NB1  Text mining farmer messages and research abstracts (≈ 35 min, every cell runs in the browser)
"""
from shared import C, FLOW, I, M, SETUP, TEACH, X

META = {"ho": "s1", "label": "Session 1", "title": "Text mining: teaching a computer to read by counting",
        "page": "textmining.html",
        "data_note": "704 farmer messages (`farmer_queries.csv`): **synthetic** teaching data written from phrasing templates "
                     "inspired by Kisan Call Centre query categories (7 classes; some Kannada-English code-mixed in Latin script); "
                     "no real farmer's message is used. `farmer_queries_split.csv` marks whole phrasing templates held out for testing. "
                     "960 real research abstracts (`agri_abstracts.csv`) from OpenAlex, open access under Creative Commons licences, "
                     "160 for each of six search queries (2010-2026)."}

SETUP_S1 = SETUP('\nimport re, unicodedata\nfrom collections import Counter\n'
                 'import warnings\nwarnings.filterwarnings("ignore", category=FutureWarning)')

NOTEBOOKS = {}
KEYS = {}
CHECKS = {}

NOTEBOOKS["1"] = dict(
    file="S1_NB1_Text_Mining", title="Text mining farmer messages and research abstracts",
    parts="≈ 35 min · cleaning, counting, TF-IDF, search, classification, leakage, topics, trends",
    intro="""
Two people, two piles of text. An **extension scientist** at a helpline has 704 farmer messages and must send each one to
the right expert (pest, disease, fertilizer, irrigation, weather, market or scheme). A **researcher** has 960 abstracts
and wants to know what they are about, find the ones on a question, and see which ideas are rising. Neither can read
everything. In this notebook we teach the computer to read **by counting words**: we clean the text, count it, weight
the counts with TF-IDF, search, classify, find topics and trends, and end with a decision the helpline could act on.
Every cell runs here in your browser.
""",
    cells=[
        SETUP_S1,
        M("## 1 · Two piles of text"),
        M("""
The farmer messages are **synthetic**: they were written for this course from phrasing templates inspired by the
categories of Kisan Call Centre questions, with crop, place, pest and disease names filled in at random. Some are
written the way many Karnataka farmers type: **Kannada words in Latin letters** mixed with English ("ragi ge yava
gobbara kodbeku" = which manure should I give to ragi). The abstracts are real: open-access papers with a Creative
Commons licence, found on OpenAlex by six search queries. Let us look at both.
"""),
        C('''
queries = pd.read_csv(data_path("farmer_queries.csv"))
abstracts = pd.read_csv(data_path("agri_abstracts.csv"))
print(f"{len(queries)} farmer messages in {queries['label'].nunique()} classes | "
      f"{len(abstracts)} research abstracts from {abstracts['topic'].nunique()} search queries")

# Kannada words typed in Latin letters (taken from the message templates): a simple flag for code-mixed messages
KANNADA_LATIN = {"nalli", "alli", "ide", "enu", "madbeku", "madodu", "gidakke", "hula", "bandide", "yava", "aushadhi",
                 "hodibeku", "ele", "mele", "roga", "hege", "ge", "gobbara", "kodbeku", "eshtu", "haakabeku", "male",
                 "yavaga", "baratte", "bele", "ivattu", "hana", "yake", "bandilla", "vime", "dina", "ondu", "sala", "neeru"}

def is_code_mixed(text):
    return any(w in KANNADA_LATIN for w in re.findall(r"[a-z]+", text.lower()))

queries["code_mixed"] = queries["query"].apply(is_code_mixed)
n_codemix = int(queries["code_mixed"].sum())
abstract_len = abstracts["abstract"].str.split().str.len()
print(f"code-mixed Kannada-English messages: {n_codemix} ({100 * n_codemix / len(queries):.1f} %)")
print(f"abstracts: {abstract_len.mean():.0f} words on average (shortest {abstract_len.min()}, longest {abstract_len.max()})")
display(queries.sample(8, random_state=3)[["query", "label", "code_mixed"]])
queries["label"].value_counts().rename("messages").to_frame().T
'''),
        I("""
The helpline pile has **{{n_q}} messages** in 7 balanced classes; **{{n_codemix}} ({{pct_codemix}} %)** contain Kannada words in
Latin script. The research pile has **{{n_abs}} abstracts** of about {{abs_words}} words each. Note the **topic** column of the
abstracts: it is the *search query* that found the paper, not an expert's label, so the topics overlap (a millet-yield paper
could have been found by either query).
"""),

        # ------------------------------------------------------------------ 2 cleaning
        M("## 2 · Cleaning is task-specific: a cleaning ladder"),
        M("""
Before a computer can count words it must decide **what a word is**. We climb a "cleaning ladder", one step at a time,
and after each step count the **tokens** (word occurrences) and the **vocabulary** (distinct words) over all 704 messages.
Each step makes the vocabulary smaller, and each step can destroy something useful. Which steps are right depends on
the task.
"""),
        FLOW("ladder_nb", "The cleaning ladder used in this notebook"),
        C('''
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS     # scikit-learn's English stop-word list
from nltk.stem import PorterStemmer                                 # the classic Porter (1980) stemmer
stemmer = PorterStemmer()

def strip_punct(text):
    """Replace every Unicode punctuation character (category P...) by a space: letters of every script survive."""
    return "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)

def ladder(text):
    """The tokens of one message after each step of the cleaning ladder."""
    steps = {}
    toks = text.split();                                       steps["0 split on spaces"] = toks
    toks = [t.lower() for t in toks];                          steps["1 lower-case"] = toks
    toks = strip_punct(" ".join(toks)).split();                steps["2 remove punctuation"] = toks
    toks = [t for t in toks if not t.isdigit()];               steps["3 remove numbers"] = toks
    toks = [t for t in toks if t not in ENGLISH_STOP_WORDS];   steps["4 remove stop words"] = toks
    toks = [stemmer.stem(t) for t in toks];                    steps["5 stem (Porter)"] = toks
    return steps

ladders = [ladder(q) for q in queries["query"]]
step_names = list(ladders[0])
ladder_table = pd.DataFrame({
    "tokens": [sum(len(l[s]) for l in ladders) for s in step_names],
    "vocabulary": [len({t for l in ladders for t in l[s]}) for s in step_names]}, index=step_names)
ladder_table
'''),
        M("Now follow two messages up the ladder: one with a fertilizer grade, one code-mixed."),
        C('''
ex_grade = queries.index[queries["query"].str.contains("19:19:19") & queries["query"].str.contains("price")][0]
ex_mixed = queries.index[queries["query"].str.contains("eshtu haakabeku")][0]
for i in (ex_grade, ex_mixed):
    print("MESSAGE:", queries.loc[i, "query"])
    for s in step_names:
        print(f"  {s:22s} {ladders[i][s]}")
    print()
top_dressing = queries["query"].str.lower().str.contains("top dressing")
print("messages about 'top dressing':", int(top_dressing.sum()),
      "| after stop-word removal:", ladders[queries.index[top_dressing][0]]["4 remove stop words"])
'''),
        I("""
Raw splitting gives **{{voc0}}** distinct "words" because "Ragi", "ragi" and "ragi," count as three. Lower-casing brings this to
{{voc1}}, removing punctuation to {{voc2}}, removing numbers to {{voc3}}, removing stop words to {{voc4}} and stemming to
**{{voc5}}**: the vocabulary has shrunk by {{voc_drop}} %. But look at what was lost on the way: the fertilizer grade
**19:19:19** became three numbers and then disappeared; "top dressing" lost **top**, which is on scikit-learn's stop-word list,
so it became just "dressing". The Kannada words passed through untouched: the English stop list does not know that
"ge", "alli" or "ide" are function words.
"""),
        M("""
**The negation trap.** Stop-word lists are lists of very common words: *the, of, is, to*. Most lists also contain
**not, no, nor, never, without**. Removing them is harmless for search, and dangerous for meaning.
"""),
        C('''
negation_pairs = ["This ragi variety is not resistant to blast.", "This ragi variety is resistant to blast.",
                  "No infestation of stem borer was seen.", "Infestation of stem borer was seen."]
for s in negation_pairs:
    print(f"{s:46s} -> {ladder(s)['4 remove stop words']}")
neg_in_list = [w for w in ["not", "no", "nor", "never", "without", "cannot", "none", "neither"] if w in ENGLISH_STOP_WORDS]
odd_in_list = [w for w in ["system", "top", "less", "more", "fire", "bill", "interest", "please"] if w in ENGLISH_STOP_WORDS]
abs_lower = abstracts["abstract"].str.lower()
abs_negation_pct = 100 * abs_lower.str.contains(r"\\b(?:not|no|without|never)\\b").mean()
abs_system_n = int(abs_lower.str.contains(r"\\bsystems?\\b").sum())
print("negation words on the stop list:", neg_in_list)
print("agricultural words also on the list:", odd_in_list)
print(f"abstracts containing not / no / without / never: {abs_negation_pct:.1f} %")
print(f"abstracts using the word 'system(s)' (e.g. farming system, irrigation system): {abs_system_n}")
'''),
        I("""
After stop-word removal, "**not** resistant to blast" and "resistant to blast" give the **same** tokens, and so do the two
stem-borer sentences: the meaning has flipped. This is not rare in science: **{{abs_neg_pct}} %** of our abstracts contain
*not*, *no*, *without* or *never*. The same list also deletes "system", which {{abs_system_n}} abstracts use (farming system,
irrigation system), as well as "top", "less" and "more". **Rule:** for search, removing stop words is fine; for meaning
(classification of claims, sentiment, extraction of results) keep negations, or do not remove stop words at all.
"""),
        X("Exercise 1 · A stop list that keeps negations",
          "Make your own stop list: scikit-learn's list **minus** the negation words. Check that the two blast sentences now "
          "give different tokens.",
          '''
MY_STOP = ENGLISH_STOP_WORDS - {____}
for s in negation_pairs[:2]:
    toks = [t for t in strip_punct(s.lower()).split() if t not in MY_STOP]
    print(toks)
''', '''
MY_STOP = ENGLISH_STOP_WORDS - {"not", "no", "nor", "never", "without", "cannot", "none", "neither"}
for s in negation_pairs[:2]:
    toks = [t for t in strip_punct(s.lower()).split() if t not in MY_STOP]
    print(toks)
# The first list now keeps 'not': ['ragi', 'variety', 'not', 'resistant', 'blast'] vs ['ragi', 'variety', 'resistant', 'blast']
'''),
        M("""
**Stemming versus lemmatisation.** A *stemmer* chops word endings by rules, so related forms share one key; the key
need not be a real word. A *lemmatiser* looks the word up in a dictionary and returns its dictionary form (*lemma*). Full
lemmatisers (spaCy, WordNet) need large dictionaries, so here the lemma column is a small hand-written illustration.
"""),
        C('''
LEMMA = {"fisher": "fisher", "fishing": "fish", "irrigation": "irrigation", "irrigated": "irrigate", "irrigating": "irrigate",
         "varieties": "variety", "variety": "variety", "studies": "study", "disease": "disease", "diseased": "diseased",
         "resistance": "resistance", "resistant": "resistant", "organic": "organic", "organization": "organization",
         "production": "production", "produced": "produce"}
stem_table = pd.DataFrame({"word": list(LEMMA), "Porter stem": [stemmer.stem(w) for w in LEMMA],
                           "lemma (dictionary form)": list(LEMMA.values())})
stem_table.set_index("word").T
'''),
        I("""
The stemmer produces keys that are **not words**: irrigation → *irrig*, varieties → *varieti*, disease → *diseas*. It merges
**organic** and **organization** into one key, *organ* (a false friend), and it does **not** turn *fisher* into *fish*. A
lemmatiser keeps *organic* and *organization* apart and returns real words. Stemming is cheap and helps search a little;
for anything a person will read, prefer lemmas or no normalisation at all.
"""),
        M("""
**Kannada and Unicode.** Many cleaning recipes on the internet keep only the letters a-z. Try that on a Kannada message.
Kannada letters are followed by *vowel signs* and the *virama* (the halant that joins consonants); Unicode calls these
"marks", not letters. And one visible syllable can be stored in two ways (pre-composed or as base + sign), which is what
**Unicode normalisation** (NFC) fixes.
"""),
        C('''
kannada_msg = "ರಾಗಿಗೆ ಯಾವ ಗೊಬ್ಬರ ಹಾಕಬೇಕು?"      # "Which fertiliser should I apply to ragi?"
kn_ascii = re.sub(r"[^a-zA-Z0-9 ]", "", kannada_msg).split()          # the common 'keep a-z only' recipe
kn_sklearn = re.findall(r"(?u)\\b\\w\\w+\\b", kannada_msg)               # scikit-learn's default token_pattern
kn_unicode = strip_punct(unicodedata.normalize("NFC", kannada_msg)).split()
print("ASCII-only cleaning      :", kn_ascii)
print("scikit-learn default     :", kn_sklearn)
print("split + Unicode-aware    :", kn_unicode)

kn_nfd = unicodedata.normalize("NFD", kannada_msg)                   # the same text, stored decomposed
print("\\nlooks the same:", kn_nfd, "| same string?", kn_nfd == kannada_msg,
      f"| lengths {len(kannada_msg)} vs {len(kn_nfd)} code points",
      "| same after NFC?", unicodedata.normalize("NFC", kn_nfd) == kannada_msg)
'''),
        I("""
ASCII-only cleaning deletes the whole message: **{{kn_ascii_n}} tokens** are left. scikit-learn's default token pattern keeps
only **{{kn_sklearn_n}}** fragments ({{kn_sklearn_tokens}}), because it treats vowel signs and the virama as word boundaries. Splitting on
spaces and removing only punctuation keeps all **{{kn_unicode_n}}** Kannada words. Two strings that look identical can differ in
storage ({{kn_len}} vs {{kn_len_nfd}} code points): normalise every text to **NFC** before counting, or the same word is counted
as two. For Kannada in scikit-learn, pass your own tokenizer (`TfidfVectorizer(tokenizer=..., token_pattern=None)`).
"""),
        TEACH("""
Ask the room: "a farmer writes *eshtu*, another *estu*, a third *yeshtu*: how many words is that?" Spelling variation in
romanised Kannada is the norm, so word counts split one word into many. Character n-grams (Exercise 3) and subword
tokenisers (Session 2) are the remedies. Keep the 19:19:19 example on screen: cleaning that is right for one task deletes the
key fact for another.
"""),

        # ------------------------------------------------------------------ 3 counting
        M("## 3 · Counting words: vocabulary and Zipf's law"),
        M("""
Now the researcher's pile. We split every abstract into lower-case words (runs of the letters a-z; the abstracts are in
English) and count them. A handful of words are everywhere and most words are rare: **Zipf's law** says the frequency of
the word of rank r falls roughly as 1/r, a straight line of slope about −1 on log-log axes.
"""),
        C('''
abstract_tokens = [re.findall(r"[a-z]+", t.lower()) for t in abstracts["abstract"]]
word_counts = Counter(w for toks in abstract_tokens for w in toks)
n_tokens_abs, vocab_abs = sum(word_counts.values()), len(word_counts)
hapax_pct = 100 * sum(c == 1 for c in word_counts.values()) / vocab_abs
zipf_freq = np.array(sorted(word_counts.values(), reverse=True))
zipf_rank = np.arange(1, len(zipf_freq) + 1)
top100_share = 100 * zipf_freq[:100].sum() / n_tokens_abs
zone = (zipf_rank >= 10) & (zipf_rank <= 1000)                      # fit the middle of the curve
zipf_slope, zipf_icpt = np.polyfit(np.log10(zipf_rank[zone]), np.log10(zipf_freq[zone]), 1)
print(f"{n_tokens_abs:,} tokens, {vocab_abs:,} distinct words; {hapax_pct:.1f} % of the words occur only once")
print(f"the 100 most frequent words make up {top100_share:.1f} % of all tokens; Zipf slope (ranks 10-1000) = {zipf_slope:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
top_words = pd.DataFrame(word_counts.most_common(15), columns=["word", "count"])
ax[0].barh(top_words["word"][::-1], top_words["count"][::-1], color="#1F5C8B")
ax[0].set_xlabel("occurrences in 960 abstracts")
ax[1].loglog(zipf_rank, zipf_freq, ".", ms=2, color="#8a979e", label="words")
ax[1].loglog(zipf_rank[zone], 10 ** (zipf_icpt + zipf_slope * np.log10(zipf_rank[zone])), color="#C0632B", lw=2,
             label=f"fit: slope {zipf_slope:.2f}")
ax[1].set_xlabel("rank of the word")
ax[1].set_ylabel("frequency")
ax[1].legend()
plt.tight_layout()
plt.show()
'''),
        I("""
The 960 abstracts contain **{{n_tokens_abs}} tokens** but only **{{vocab_abs}} distinct words**. The most frequent word is
"{{top_word}}"; the 100 most frequent words make up **{{top100_share}} %** of all the text, while **{{hapax_pct}} %** of the
distinct words occur only once. The log-log plot is close to a straight line of slope **{{zipf_slope}}** (Zipf: about −1). So a
word count is dominated by a few function words, and most of the vocabulary is too rare to learn much from: the two facts that
TF-IDF (section 5) and minimum-frequency filters address.
"""),

        # ------------------------------------------------------------------ 4 n-grams
        M("## 4 · Bag of words, n-grams and the document-term matrix"),
        M("""
A **bag of words** keeps how often each word occurs in a document and forgets the order. Stack one row per document and
one column per word and you get the **document-term matrix** (DTM). **n-grams** are runs of *n consecutive* words; adding
bigrams (2-grams) brings back a little order ("drip irrigation", "not resistant"), at the price of many more columns.
"""),
        C('''
from sklearn.feature_extraction.text import CountVectorizer
ngram_rows = {}
for n in (1, 2, 3):
    cv_n = CountVectorizer(ngram_range=(n, n))
    dtm_n = cv_n.fit_transform(abstracts["abstract"])
    totals_n = np.asarray(dtm_n.sum(axis=0)).ravel()
    ngram_rows[f"{n}-grams"] = {"columns": dtm_n.shape[1],
                                "non-zero cells %": 100 * dtm_n.nnz / (dtm_n.shape[0] * dtm_n.shape[1]),
                                "seen only once %": 100 * np.mean(totals_n == 1)}
ngram_table = pd.DataFrame(ngram_rows).T
display(ngram_table.round(2))

cv_bi = CountVectorizer(ngram_range=(2, 2), stop_words="english", min_df=2)
bi_totals = pd.Series(np.asarray(cv_bi.fit_transform(abstracts["abstract"]).sum(axis=0)).ravel(),
                      index=cv_bi.get_feature_names_out()).sort_values(ascending=False)
bi_totals.head(12).rename("count").to_frame().T
'''),
        I("""
With single words the DTM has **{{dtm_cols1}} columns** and only **{{dtm_dense1}} %** of its cells are non-zero: a bag of
words is extremely **sparse**. Bigrams give {{dtm_cols2}} columns and trigrams {{dtm_cols3}}, of which {{tri_once}} % occur only once.
The most frequent bigrams are real phrases: "{{bi1}}", "{{bi2}}", "{{bi3}}". (One trap: scikit-learn removes stop words *before*
forming n-grams, so "control **of** pests" becomes the bigram "control pests", a pair that never stood side by side.)
"""),
        C('''
demo_sentences = ["variety is not resistant to blast", "variety is resistant to blast"]
cv_keep = CountVectorizer(ngram_range=(1, 2)).fit(demo_sentences)
cv_drop = CountVectorizer(ngram_range=(1, 2), stop_words="english").fit(demo_sentences)
print("with stop words kept    :", list(cv_keep.get_feature_names_out()))
print("with stop words removed :", list(cv_drop.get_feature_names_out()))
rows_drop = cv_drop.transform(demo_sentences).toarray()
print("the two sentences have identical rows after stop-word removal:", bool((rows_drop[0] == rows_drop[1]).all()))
'''),
        I("""
With stop words kept, the bigram **"not resistant"** is a column of its own and the two sentences differ. With the English
stop list they become identical rows. n-grams can rescue negation only if the negation word survives cleaning.
"""),

        # ------------------------------------------------------------------ 5 TF-IDF
        M("## 5 · TF-IDF by hand, then check against scikit-learn"),
        M("""
Raw counts favour words that are everywhere. **TF-IDF** re-weights them: a word counts more if it is frequent **in this
document** (tf) and rare **across documents** (idf). scikit-learn's default, which we compute by hand on four short
sentences:

* tf(t, d) = number of times term t occurs in document d
* idf(t) = ln((1 + n) / (1 + df(t))) + 1, where n = number of documents and df(t) = number of documents containing t
* weight = tf × idf, then each document's row is divided by its length (L2 norm) so that every row has length 1
"""),
        C('''
tiny_docs = ["finger millet blast reduces grain yield",
             "blast resistant finger millet variety",
             "drip irrigation improves grain yield",
             "soil moisture guides drip irrigation"]
tiny_tokens = [d.split() for d in tiny_docs]
tiny_vocab = sorted({w for t in tiny_tokens for w in t})
tiny_counts = pd.DataFrame([[t.count(w) for w in tiny_vocab] for t in tiny_tokens],
                           columns=tiny_vocab, index=["d1", "d2", "d3", "d4"])
n_tiny = len(tiny_docs)
tiny_df = (tiny_counts > 0).sum()                                 # document frequency of each term
tiny_idf = np.log((1 + n_tiny) / (1 + tiny_df)) + 1                # smoothed idf (scikit-learn default)
tiny_raw = tiny_counts * tiny_idf                                  # tf x idf
tiny_norms = np.sqrt((tiny_raw ** 2).sum(axis=1))                  # length of each document vector
tiny_hand = tiny_raw.div(tiny_norms, axis=0)                       # L2 normalisation
display(pd.DataFrame({"df": tiny_df, "idf": tiny_idf}).T.round(4))
display(tiny_hand.round(3))
'''),
        C('''
from sklearn.feature_extraction.text import TfidfVectorizer
tiny_vec = TfidfVectorizer()                      # defaults: lower-case, smooth_idf=True, norm="l2", sublinear_tf=False
tiny_sk = pd.DataFrame(tiny_vec.fit_transform(tiny_docs).toarray(), columns=tiny_vec.get_feature_names_out(),
                       index=tiny_hand.index)
tiny_max_diff = float(np.abs(tiny_sk[tiny_vocab].values - tiny_hand.values).max())
print(f"largest difference between our hand computation and scikit-learn: {tiny_max_diff:.1e}")
print("idf from scikit-learn for 'blast' and 'variety':",
      dict(zip(["blast", "variety"], tiny_vec.idf_[[tiny_vec.vocabulary_["blast"], tiny_vec.vocabulary_["variety"]]].round(4))))
'''),
        I("""
There are {{tiny_n_terms}} distinct terms. "blast" occurs in 2 of the 4 sentences, so idf = ln(5/3) + 1 = **{{idf_blast}}**;
"variety" occurs in only 1, so idf = ln(5/2) + 1 = **{{idf_variety}}**: rarer words get more weight. In d1 the raw tf × idf
vector has length {{d1_norm}}; dividing by it gives "blast" a final weight of **{{w_d1_blast}}** in d1. Our hand computation
equals scikit-learn's to within {{tiny_max_diff}} (rounding noise): TF-IDF is a **weighting** of counts, not a frequency, and
every row has unit length. The Part C explorer computes the same table live.
"""),

        # ------------------------------------------------------------------ 6 top terms
        M("## 6 · What is each pile about? Top TF-IDF terms per topic"),
        M("""
Fit TF-IDF on all 960 abstracts (words and bigrams; English stop words removed; terms in fewer than 3 abstracts or in more
than half of them dropped; `sublinear_tf=True` uses 1 + ln(tf) so that a word repeated ten times does not dominate). Then
average the rows of each topic: the terms with the highest mean weight describe that topic.
"""),
        C('''
tfidf_abs = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5, ngram_range=(1, 2), sublinear_tf=True)
X_abs = tfidf_abs.fit_transform(abstracts["abstract"])
abs_terms = tfidf_abs.get_feature_names_out()
topic_names = list(abstracts["topic"].unique())
topic_top = {}
for tp in topic_names:
    mean_w = np.asarray(X_abs[(abstracts["topic"] == tp).values].mean(axis=0)).ravel()
    order = np.argsort(-mean_w)[:12]
    topic_top[tp] = [(abs_terms[i], float(mean_w[i])) for i in order]
print(f"TF-IDF matrix: {X_abs.shape[0]} abstracts x {X_abs.shape[1]:,} terms")
pd.DataFrame({tp: [t for t, _ in topic_top[tp][:8]] for tp in topic_names})
'''),
        I("""
The matrix has {{abs_tfidf_cols}} columns. The top terms read like a summary: crop disease → "{{tt_disease}}", soil health →
"{{tt_soil}}", irrigation → "{{tt_irrigation}}", pest management → "{{tt_pest}}", crop yield → "{{tt_yield}}", millets →
"{{tt_millets}}". Bigrams such as "machine learning" and "finger millet" appear because we asked for them. The C4 explorer
plots these weights.
"""),

        # ------------------------------------------------------------------ 7 search
        M("## 7 · Keyword search with cosine similarity"),
        M("""
A search query is just a very short document. Turn it into a TF-IDF vector with the **same** vectorizer and compare it
with every abstract by **cosine similarity**, cos(q, d) = q·d / (‖q‖ ‖d‖). Because every row already has length 1, the
cosine is a plain dot product, and the whole search is one sparse matrix product.
"""),
        FLOW("search_nb", "Keyword search over the abstracts"),
        C('''
def search(query, k=5):
    """Rank all abstracts by cosine similarity to the query (TF-IDF space of section 6)."""
    q_vec = tfidf_abs.transform([query])
    scores = (X_abs @ q_vec.T).toarray().ravel()          # rows are L2-normalised: dot product = cosine
    top = np.argsort(-scores)[:k]
    hits = abstracts.iloc[top][["topic", "year", "title"]].assign(cosine=scores[top].round(3))
    hits["title"] = hits["title"].str.slice(0, 80)
    return hits, scores

hits_blast, scores_blast = search("finger millet blast resistance")
display(hits_blast)
has_blast = abs_lower.str.contains(r"\\bblast\\b")
n_blast_abs = int(has_blast.sum())
blast_rank = pd.Series(scores_blast).rank(ascending=False, method="min")
best_blast_rank = int(blast_rank[has_blast].min())
print(f"abstracts that contain the word 'blast': {n_blast_abs}")
for idx in abstracts.index[has_blast]:
    print(f"  rank {int(blast_rank[idx]):4d}  [{abstracts.loc[idx, 'topic']}] {abstracts.loc[idx, 'title'][:85]}")
'''),
        C('''
hits_drip, _ = search("drip irrigation water saving")
display(hits_drip)
n_ragi = int(abs_lower.str.contains(r"\\bragi\\b").sum())
n_finger = int(abs_lower.str.contains(r"\\bfinger millet\\b").sum())
n_eleusine = int(abs_lower.str.contains(r"\\beleusine\\b").sum())
n_ragi_only = int((abs_lower.str.contains(r"\\bragi\\b") & ~abs_lower.str.contains(r"\\bfinger millet\\b")).sum())
print(f"abstracts mentioning 'ragi': {n_ragi} | 'finger millet': {n_finger} | 'Eleusine': {n_eleusine} | "
      f"'ragi' but never 'finger millet': {n_ragi_only}")
'''),
        I("""
The drip query works well: the top hit "{{drip_top}}" has cosine {{drip_top_cos}} and the next hits are irrigation papers too. The
blast query is more instructive. It does find the one millet abstract that mentions blast-resistant finger millet (rank
{{best_blast_rank}}, cosine {{blast_top_cos}}), but only **{{n_blast_abs}} of 960 abstracts** mention blast at all, so hits 2-5 are general
millet papers matched only on "finger millet", with almost the same score ({{blast_second_cos}}). A keyword search always returns a
ranked list; the score never says "there is nothing more to find". (The two rice-blast abstracts rank {{blast_other_ranks}}: the query
asked for finger millet.) Keyword search also misses synonyms: {{n_finger}} abstracts say "finger millet", {{n_ragi}} say
"ragi" and {{n_eleusine}} use the Latin name; {{n_ragi_only}} say "ragi" but never "finger millet", so a search for one name cannot
find them. Search by *meaning* (embeddings, Session 2) addresses exactly this.
"""),
        X("Exercise 2 · Search for your own question",
          "Search the abstracts for a question of your own (for example *pearl millet drought tolerance* or *soil organic carbon "
          "under conservation tillage*). Then search for `ragi` and for `finger millet` and count how many of the top 10 titles "
          "the two searches share.",
          '''
my_hits, _ = search("____", k=5)
display(my_hits)
top_ragi = set(search("ragi", k=10)[0]["title"])
top_finger = set(search(____, k=10)[0]["title"])
print("titles shared by the two top-10 lists:", len(top_ragi & top_finger))
''', '''
my_hits, _ = search("pearl millet drought tolerance", k=5)
display(my_hits)
top_ragi = set(search("ragi", k=10)[0]["title"])
top_finger = set(search("finger millet", k=10)[0]["title"])
print("titles shared by the two top-10 lists:", len(top_ragi & top_finger))
# Two names for one crop give two almost different result lists: keyword search matches strings, not meaning.
'''),

        # ------------------------------------------------------------------ 8 classifier + leakage
        M("## 8 · Sorting farmer messages: a classifier, and the leakage lesson"),
        M("""
The extension scientist wants each new message sent to the right desk automatically. The standard first model is
**TF-IDF + logistic regression**: words and bigrams as features, one weight per feature and class. The vectorizer is inside
a `Pipeline`, so its vocabulary and idf are learned **from the training messages only** (fitting them on all messages
would leak information from the test set).

The question that decides everything is **how we test**. The messages were written from phrasing templates (88 of them).
A **random split** puts messages from the same template into both training and test: the test then contains near-copies of
training messages. The honest split, in `farmer_queries_split.csv`, holds out **whole templates**, so every test message is
phrased in a way the model has never seen, as on a real helpline.
"""),
        FLOW("leakage_nb", "Two ways to test the same classifier"),
        C('''
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

split = pd.read_csv(data_path("farmer_queries_split.csv")).drop_duplicates()     # one row per template
msgs = queries.merge(split, on="template_id", how="left")
assert msgs["test"].notna().all()

def make_classifier():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=3000))

n_test_msgs = int(msgs["test"].sum())
# A · random split (same test size, same class shares)
rnd_train, rnd_test = train_test_split(msgs, test_size=n_test_msgs, stratify=msgs["label"], random_state=42)
clf_random = make_classifier().fit(rnd_train["query"], rnd_train["label"])
pred_random = clf_random.predict(rnd_test["query"])
# B · whole templates held out: unseen phrasing
tpl_train, tpl_test = msgs[~msgs["test"]], msgs[msgs["test"]]
clf_tpl = make_classifier().fit(tpl_train["query"], tpl_train["label"])
pred_tpl = clf_tpl.predict(tpl_test["query"])

f1_random = f1_score(rnd_test["label"], pred_random, average="macro")
f1_tpl = f1_score(tpl_test["label"], pred_tpl, average="macro")
acc_random = accuracy_score(rnd_test["label"], pred_random)
acc_tpl = accuracy_score(tpl_test["label"], pred_tpl)
print(f"training {len(tpl_train)} / test {len(tpl_test)} messages; {split['test'].sum()} of {len(split)} templates held out")
print(f"A random split      : macro-F1 {f1_random:.2f} | accuracy {100 * acc_random:.1f} %")
print(f"B unseen phrasing   : macro-F1 {f1_tpl:.2f} | accuracy {100 * acc_tpl:.1f} %")
'''),
        M("Why such a gap? For each test message, find its most similar training message (cosine of TF-IDF vectors)."),
        C('''
def nearest_train_similarity(train, test):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train["query"])
    sims = (vec.transform(test["query"]) @ vec.transform(train["query"]).T).toarray()
    return sims.max(axis=1)

nn_random = nearest_train_similarity(rnd_train, rnd_test)
nn_tpl = nearest_train_similarity(tpl_train, tpl_test)
tpl_seen_pct = 100 * rnd_test["template_id"].isin(rnd_train["template_id"]).mean()
print(f"random split: {tpl_seen_pct:.0f} % of test messages come from a template that is also in training")
print(f"median similarity to the nearest training message: random {np.median(nn_random):.2f} | unseen phrasing {np.median(nn_tpl):.2f}")
plt.figure(figsize=(8, 3.2))
bins = np.linspace(0, 1, 26)
plt.hist(nn_random, bins=bins, alpha=0.75, color="#C0632B", label="A random split")
plt.hist(nn_tpl, bins=bins, alpha=0.75, color="#1F5C8B", label="B unseen phrasing")
plt.xlabel("cosine similarity of a test message to its nearest training message")
plt.ylabel("test messages")
plt.legend()
plt.show()
'''),
        I("""
**The leakage lesson.** The same model scores macro-F1 **{{f1_random}}** on a random split and **{{f1_tpl}}** when the phrasing is
new (accuracy {{acc_random}} % vs {{acc_tpl}} %). With a random split, **{{tpl_seen_pct}} %** of the test messages come from a template
that is also in training, and the median test message is a near-copy of a training message (similarity {{nn_random_med}} vs
{{nn_tpl_med}}). The random-split score measures memory of phrasings, not understanding. A helpline receives new phrasings
every day, so **{{f1_tpl}}** is the number to report. (The honest score is above chance, 1/7 = 0.14, but far from usable.)
"""),
        TEACH("""
This is the story moment of the session. Before showing the second line of output, ask the room to vote: "the random split
gives {{f1_random}}; what will the unseen-phrasing score be?" Then show the histogram: near-duplicates are leakage. Ask where
the same trap hides in their own work: the same farmer, field, plant, image or year in both training and test.
"""),
        M("Which classes suffer, and what has the model learned? The confusion matrix of the honest test:"),
        C('''
classes = list(clf_tpl.classes_)
cm_tpl = confusion_matrix(tpl_test["label"], pred_tpl, labels=classes)
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.imshow(cm_tpl, cmap="Blues")
ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
ax.set_yticks(range(len(classes)), classes)
ax.set_xlabel("predicted desk")
ax.set_ylabel("true desk")
ax.grid(False)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, cm_tpl[i, j], ha="center", va="center", color="white" if cm_tpl[i, j] > cm_tpl.max() / 2 else "black")
plt.tight_layout()
plt.show()
recall_tpl = pd.Series(100 * cm_tpl.diagonal() / cm_tpl.sum(axis=1), index=classes).sort_values()
recall_tpl.round(1).rename("recall %").to_frame().T
'''),
        C('''
vec_tpl = clf_tpl.named_steps["tfidfvectorizer"]
lr_tpl = clf_tpl.named_steps["logisticregression"]
feat_tpl = vec_tpl.get_feature_names_out()
top_ngrams = pd.DataFrame({c: feat_tpl[np.argsort(-lr_tpl.coef_[i])[:6]] for i, c in enumerate(lr_tpl.classes_)})
display(top_ngrams)

conf_tpl = clf_tpl.predict_proba(tpl_test["query"]).max(axis=1)
wrong = tpl_test.assign(predicted=pred_tpl, confidence=conf_tpl.round(2))[pred_tpl != tpl_test["label"].values]
mixed_err = 100 * (1 - accuracy_score(tpl_test.loc[tpl_test["code_mixed"], "label"], pred_tpl[tpl_test["code_mixed"].values]))
english_err = 100 * (1 - accuracy_score(tpl_test.loc[~tpl_test["code_mixed"], "label"], pred_tpl[~tpl_test["code_mixed"].values]))
print(f"{len(wrong)} of {len(tpl_test)} test messages sent to the wrong desk | error rate: code-mixed {mixed_err:.0f} %, English {english_err:.0f} %")
wrong.sample(10, random_state=1)[["query", "label", "predicted", "confidence"]]
'''),
        I("""
On new phrasings the best class is **{{best_class}}** (recall {{best_recall}} %) and the worst is **{{worst_class}}** (recall
**{{worst_recall}} %**): its held-out templates ("subsidy for drip irrigation in ...", "subsidy on tractor ...", "Fasal Bima Yojana
last date ...") share few words with the scheme messages seen in training, so {{scheme_to_n}} of {{scheme_n}} went to the
**{{scheme_to}}** desk. The strongest n-grams per class include template filler such as {{filler_examples}}: the model has partly
learned the *phrasing templates*, not the topics. **{{n_wrong}}** of {{n_test_tpl}} messages go to the wrong desk; code-mixed messages
are misrouted {{mixed_err}} % of the time against {{english_err}} % for English ones. Keep these examples visible: they show what counting words cannot do.
"""),
        X("Exercise 3 · Character n-grams for unseen phrasing",
          "Replace word n-grams by **character** n-grams inside word boundaries (`analyzer=\"char_wb\"`, `ngram_range=(3, 5)`). "
          "They match parts of words, so *gobbara* and *gobbar* or *fertilizer* and *fertiliser* share features. Train on the "
          "template split and compare macro-F1 with the word model.",
          '''
clf_char = make_pipeline(TfidfVectorizer(analyzer=____, ngram_range=(3, 5), sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=3000))
clf_char.fit(tpl_train["query"], tpl_train["label"])
f1_char = f1_score(tpl_test["label"], clf_char.predict(tpl_test["query"]), average="macro")
print(f"unseen phrasing: words {f1_tpl:.2f} | characters {f1_char:.2f}")
''', '''
clf_char = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=3000))
clf_char.fit(tpl_train["query"], tpl_train["label"])
f1_char = f1_score(tpl_test["label"], clf_char.predict(tpl_test["query"]), average="macro")
print(f"unseen phrasing: words {f1_tpl:.2f} | characters {f1_char:.2f}")
# A small gain at best: character pieces help with spelling variants, but they cannot know that a new phrasing means
# the same thing. That needs a model of meaning (Session 2).
'''),

        # ------------------------------------------------------------------ 9 decision
        M("## 9 · Decision support: answer automatically, or send to an expert?"),
        M("""
A helpline does not need a model that is always right; it needs to know **when to trust it**. Logistic regression gives
a probability for each desk. Route a message automatically only if the top probability is at least a threshold τ;
send the rest to a human expert. For each τ we measure **coverage** (share answered automatically) and the **accuracy**
of those automatic answers, on both kinds of test.
"""),
        FLOW("routing_nb", "Confidence threshold: automatic routing or a human expert"),
        C('''
def coverage_table(clf, test):
    proba = clf.predict_proba(test["query"])
    conf = proba.max(axis=1)
    correct = clf.classes_[proba.argmax(axis=1)] == test["label"].values
    rows = []
    for tau in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        auto = conf >= tau
        rows.append({"tau": tau, "answered automatically %": 100 * auto.mean(),
                     "accuracy of those %": 100 * correct[auto].mean() if auto.any() else np.nan})
    return pd.DataFrame(rows).set_index("tau"), proba

cov_tpl, proba_tpl = coverage_table(clf_tpl, tpl_test)
cov_rnd, proba_rnd = coverage_table(clf_random, rnd_test)
TAU = 0.4
top2_tpl = 100 * np.mean([lab in clf_tpl.classes_[np.argsort(-p)[:2]] for p, lab in zip(proba_tpl, tpl_test["label"])])
display(pd.concat({"B unseen phrasing": cov_tpl, "A random split": cov_rnd}, axis=1).round(1))

plt.figure(figsize=(7, 3.6))
for tab, name, col in [(cov_rnd, "A random split", "#C0632B"), (cov_tpl, "B unseen phrasing", "#1F5C8B")]:
    plt.plot(tab["answered automatically %"], tab["accuracy of those %"], "o-", color=col, label=name)
    plt.annotate(f"tau {TAU}", (tab.loc[TAU, "answered automatically %"], tab.loc[TAU, "accuracy of those %"]),
                 textcoords="offset points", xytext=(6, -12), fontsize=8, color=col)
plt.xlabel("messages answered automatically (%)")
plt.ylabel("accuracy of automatic answers (%)")
plt.legend()
plt.show()
print(f"unseen phrasing: the true desk is among the model's top two suggestions for {top2_tpl:.1f} % of messages")
'''),
        I("""
On the random split the threshold looks like a solution: at τ = {{tau}}, **{{cov_rnd}} %** of messages are answered
automatically with **{{acc_rnd}} %** accuracy; we would switch the experts off. On new phrasings the same τ answers only
**{{cov_tpl}} %** automatically, and those answers are right only **{{acc_tpl_tau}} %** of the time (all messages: {{acc_all_tpl}} %).
The model's confidence is better than nothing but not trustworthy, because the confidence itself was learned from familiar
phrasings. The true desk is among the top **two** suggestions for {{top2_tpl}} % of messages.
"""),
        X("Exercise 4 · A threshold from costs",
          "Suppose a message answered by an expert costs **1** unit of staff time and a wrongly routed automatic answer costs "
          "**4** units (a delayed or wrong answer to a farmer). For each τ, compute the cost per 100 messages on the "
          "unseen-phrasing test and find the cheapest τ. (In practice τ must be chosen on validation data, not on the test.)",
          '''
COST_EXPERT, COST_WRONG = 1, ____
conf_b = proba_tpl.max(axis=1)
right_b = clf_tpl.classes_[proba_tpl.argmax(axis=1)] == tpl_test["label"].values
taus = np.round(np.arange(0.15, 0.80, 0.05), 2)
cost = [100 * (COST_EXPERT * np.mean(conf_b < t) + COST_WRONG * np.mean((conf_b >= t) & ~right_b)) for t in taus]
print(taus[int(np.argmin(cost))], round(min(cost), 1))
''', '''
COST_EXPERT, COST_WRONG = 1, 4
conf_b = proba_tpl.max(axis=1)
right_b = clf_tpl.classes_[proba_tpl.argmax(axis=1)] == tpl_test["label"].values
taus = np.round(np.arange(0.15, 0.80, 0.05), 2)
cost = [100 * (COST_EXPERT * np.mean(conf_b < t) + COST_WRONG * np.mean((conf_b >= t) & ~right_b)) for t in taus]
print(f"cheapest tau = {taus[int(np.argmin(cost))]:.2f}: {min(cost):.1f} units per 100 messages "
      f"(all to experts: {100 * COST_EXPERT}; all automatic: {cost[0]:.1f})")
# With unseen phrasing, errors are so frequent that sending (almost) everything to experts is the cheapest choice.
'''),

        # ------------------------------------------------------------------ 10 topics
        M("## 10 · Topics in 960 abstracts with NMF"),
        M("""
The researcher's question is different: *what are these papers about*, without any labels. **Non-negative matrix
factorisation** (NMF) writes the TF-IDF matrix as a product of two non-negative matrices, X (abstracts × terms) ≈ W (abstracts ×
k topics) · H (k topics × terms). Each row of H is a **topic**, a weighted list of words; each row of W says how much of each
topic an abstract contains. We remove words that are common in every scientific abstract ("study", "results", "using" ...)
and ask for k = 6 topics. Then we check whether the topics match the six search queries, which NMF never saw.
"""),
        C('''
from sklearn.decomposition import NMF
SCIENCE_STOP = ["study", "studies", "results", "using", "used", "based", "research", "paper", "data", "analysis",
                "different", "effect", "effects", "high", "significant", "significantly", "also", "showed", "increase", "increased"]
tfidf_nmf = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS) + SCIENCE_STOP, min_df=5, max_df=0.5)
X_nmf = tfidf_nmf.fit_transform(abstracts["abstract"])
nmf = NMF(n_components=6, init="nndsvda", random_state=0, max_iter=500)
doc_topic = nmf.fit_transform(X_nmf)
nmf_terms = tfidf_nmf.get_feature_names_out()
nmf_words = {k + 1: list(nmf_terms[np.argsort(-nmf.components_[k])[:8]]) for k in range(6)}
display(pd.DataFrame(nmf_words).rename(columns=lambda k: f"NMF topic {k}"))
nmf_cross = pd.crosstab(pd.Series(doc_topic.argmax(axis=1) + 1, name="NMF topic"), abstracts["topic"])
nmf_purity = 100 * nmf_cross.max(axis=1).sum() / len(abstracts)
nmf_match = nmf_cross.idxmax(axis=1)
print(f"each NMF topic matched to its most common search query: {nmf_purity:.1f} % of abstracts agree")
nmf_cross
'''),
        I("""
Without seeing any labels, NMF found six word groups that line up with the six search queries: **{{nmf_purity}} %** of the
abstracts fall in the NMF topic that matches their query ({{nmf_distinct}} different queries are matched by the 6 topics). For
example the topic led by "{{nmf_t_millet}}" is the millet query. Topic models are a fast first map of a literature;
the names are ours to give, and the number of topics k is a choice, not a discovery. **LDA** (latent Dirichlet allocation) is
the probabilistic alternative: it works on raw counts and treats each abstract as a mixture of topics.
"""),
        X("Exercise 5 · More topics",
          "Fit NMF with **k = 10** topics and print the top 8 words of each. Which of the six queries split into sub-topics? Give "
          "each topic a short name.",
          '''
nmf10 = NMF(n_components=____, init="nndsvda", random_state=0, max_iter=500)
nmf10.fit(X_nmf)
for k, row in enumerate(nmf10.components_):
    print(k + 1, list(nmf_terms[np.argsort(-row)[:8]]))
''', '''
nmf10 = NMF(n_components=10, init="nndsvda", random_state=0, max_iter=500)
nmf10.fit(X_nmf)
for k, row in enumerate(nmf10.components_):
    print(k + 1, list(nmf_terms[np.argsort(-row)[:8]]))
# Typical result here: pest management splits into IPM adoption by farmers vs control methods, a "methods" topic
# (model, accuracy, cnn) and a "field results" topic (ha, kg, yield, mm) cut across the queries, and a food-security /
# climate topic appears. More topics = finer, but also noisier groups; k is your choice.
'''),

        # ------------------------------------------------------------------ 11 trends
        M("## 11 · Keyword trends over the years"),
        M("""
For each period, what share of abstracts (title + abstract) mentions a keyword? Shares, not counts, because the number of
abstracts differs a lot between years.
"""),
        C('''
TREND_WORDS = ["machine learning", "deep learning", "remote sensing", "climate change", "drone", "biochar",
               "transformer", "sustainab", "iot", "nutrition"]
abs_text = (abstracts["title"] + " " + abstracts["abstract"]).str.lower()
period = pd.cut(abstracts["year"], [2009, 2017, 2020, 2023, 2026], labels=["2010-17", "2018-20", "2021-23", "2024-26"])
mentions = pd.DataFrame({w: abs_text.str.contains(r"\\b" + w) for w in TREND_WORDS})
trend = (mentions.groupby(period, observed=False).mean() * 100)
trend["abstracts"] = period.value_counts().reindex(trend.index)
display(trend[["machine learning", "deep learning", "remote sensing", "climate change", "abstracts"]].round(1))

topic_mix = pd.crosstab(period, abstracts["topic"], normalize="index") * 100
cd_share_early, cd_share_late = topic_mix.loc["2010-17", "crop disease"], topic_mix.loc["2024-26", "crop disease"]
dl_cd_late = 100 * mentions.loc[(period == "2024-26") & (abstracts["topic"] == "crop disease"), "deep learning"].mean()
dl_other_late = 100 * mentions.loc[(period == "2024-26") & (abstracts["topic"] != "crop disease"), "deep learning"].mean()
print(f"crop-disease abstracts: {cd_share_early:.1f} % of 2010-17, {cd_share_late:.1f} % of 2024-26")
print(f"2024-26 'deep learning' share: crop-disease query {dl_cd_late:.1f} % | other queries {dl_other_late:.1f} %")

trend[["machine learning", "deep learning", "remote sensing", "climate change"]].plot(marker="o", figsize=(7.5, 3.6))
plt.ylabel("abstracts mentioning it (%)")
plt.xlabel("period")
plt.show()

per_year = abstracts.groupby("year").size()
trend_years = list(range(2015, 2027))
trend_by_year = {w: [round(100 * float(mentions.loc[abstracts["year"] == y, w].mean()), 2) for y in trend_years] for w in TREND_WORDS}
'''),
        I("""
"Deep learning" appears in **{{dl_early}} %** of the 2010-17 abstracts ({{n_early}} abstracts) and **{{dl_late}} %** of the 2024-26
abstracts ({{n_late}}); "machine learning" rises from {{ml_early}} % to {{ml_late}} %. **Read this with care.** The abstracts were
picked by OpenAlex relevance for six queries, not sampled from the literature, and the mix shifts over time: crop-disease
abstracts are {{cd_early}} % of 2010-17 but {{cd_late}} % of 2024-26, and within 2024-26 the crop-disease abstracts mention deep
learning far more often ({{dl_cd_late}} %) than the others ({{dl_other_late}} %). Part of the "trend" is a change in *which* papers
were sampled. A real trend study needs a defined corpus (all papers of a journal set, or a database query by year) and counts
per year with their denominators.
"""),

        # ------------------------------------------------------------------ 12 hashing
        M("## 12 · The hashing trick, and why it collides"),
        M("""
Storing a vocabulary costs memory, and a new word has no column. The **hashing trick** skips the vocabulary: a hash
function maps each word straight to one of N columns (`HashingVectorizer` in scikit-learn uses MurmurHash3). With fewer
columns than words, different words **must** share a column (a *collision*), and nothing can tell them apart afterwards.
"""),
        C('''
from sklearn.utils import murmurhash3_32
farmer_vocab = sorted({t for l in ladders for t in l["3 remove numbers"]})

def bucket_of(word, n_buckets):
    return murmurhash3_32(word, seed=0, positive=True) % n_buckets

def collisions(n_buckets):
    buckets = pd.Series([bucket_of(w, n_buckets) for w in farmer_vocab], index=farmer_vocab)
    sizes = buckets.map(buckets.value_counts())
    return int((sizes > 1).sum()), buckets

coll_small, buckets_small = collisions(2 ** 8)
coll_big, _ = collisions(2 ** 20)
shared = buckets_small[buckets_small == buckets_small[buckets_small.duplicated()].iloc[0]]
print(f"{len(farmer_vocab)} distinct words in the farmer messages")
print(f"  256 columns      : {coll_small} words share a column with another word, e.g. {list(shared.index)}")
print(f"  1,048,576 columns: {coll_big} words share a column")
'''),
        I("""
With 256 columns, {{coll_small}} of the {{farmer_vocab_n}} words share a column with at least one other word; with 2<sup>20</sup> columns
(scikit-learn's default) **{{coll_big}}**. Hashing is not a unique code: it trades a small, usually harmless, chance of collisions for
no vocabulary to store, which matters for streams of millions of messages, not for a few thousand.
"""),

        # ------------------------------------------------------------------ 13 word vectors
        M("## 13 · Meaning from neighbours: word vectors from co-occurrence"),
        M("""
"You shall know a word by the company it keeps" (J. R. Firth, 1957). Count how often each pair of words occurs within 4
words of each other in the abstracts, turn the counts into **positive pointwise mutual information** (PPMI: how much more
often than chance the pair co-occurs), and compress each word's row to 100 numbers with a truncated SVD. Words used in
similar company get similar vectors. This is a count-based cousin of word2vec (Levy, Goldberg and Dagan 2015).
"""),
        FLOW("ppmi_nb", "Word vectors from co-occurrence counts"),
        C('''
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
content_docs = [[w for w in toks if w not in ENGLISH_STOP_WORDS and len(w) > 2] for toks in abstract_tokens]
content_counts = Counter(w for d in content_docs for w in d)
wv_vocab = [w for w, c in content_counts.most_common() if c >= 10]          # words seen at least 10 times
wv_index = {w: i for i, w in enumerate(wv_vocab)}
n_wv = len(wv_vocab)
rows_c, cols_c = [], []
for d in content_docs:
    ids = np.array([wv_index.get(w, -1) for w in d])
    for gap in range(1, 5):                                     # window: up to 4 words apart, both directions
        left, right = ids[:-gap], ids[gap:]
        keep = (left >= 0) & (right >= 0)
        rows_c += [left[keep], right[keep]]
        cols_c += [right[keep], left[keep]]
rows_c, cols_c = np.concatenate(rows_c), np.concatenate(cols_c)
cooc = sparse.coo_matrix((np.ones(len(rows_c)), (rows_c, cols_c)), shape=(n_wv, n_wv)).tocsr().tocoo()
total = cooc.sum()
p_word = np.asarray(cooc.sum(axis=1)).ravel() / total
p_ctx = np.asarray(cooc.sum(axis=0)).ravel() ** 0.75
p_ctx = p_ctx / p_ctx.sum()                                     # context smoothing (power 0.75), as in word2vec
pmi = np.log(cooc.data / total / (p_word[cooc.row] * p_ctx[cooc.col]))
pos = pmi > 0
ppmi = sparse.csr_matrix((pmi[pos], (cooc.row[pos], cooc.col[pos])), shape=(n_wv, n_wv))
word_vecs = TruncatedSVD(n_components=100, random_state=0).fit_transform(ppmi)
word_vecs /= np.linalg.norm(word_vecs, axis=1, keepdims=True)

def neighbours(word, k=6):
    if word not in wv_index:
        return f"(no vector: '{word}' occurs {content_counts[word]} times)"
    sims = word_vecs @ word_vecs[wv_index[word]]
    order = [i for i in np.argsort(-sims) if i != wv_index[word]][:k]
    return ", ".join(f"{wv_vocab[i]} ({sims[i]:.2f})" for i in order)

print(f"{n_wv:,} words with a vector; co-occurrence matrix {n_wv} x {n_wv}")
for w in ["irrigation", "millet", "drought", "nitrogen", "disease", "wheat", "blast"]:
    print(f"  {w:11s} -> {neighbours(w)}")
'''),
        I("""
Nobody told the computer that *finger*, *pearl* and *foxtail* go with **millet** ({{nb_millet}}), that **irrigation** keeps
company with {{nb_irrigation}}, or that **drought** goes with {{nb_drought}}: the neighbours come only from counting who sits
next to whom. Two limits lead straight to Session 2. First, "blast" occurs only {{n_blast_tok}} times, too rare for a vector at
all: rare words and misspellings get nothing (subword models fix this). Second, each word gets **one** vector whatever its
sense: in a mixed corpus "blast" (the rice disease) and "blast" (an explosion) would share it. A Transformer gives every word
a vector that depends on the sentence it is in.
"""),

        # ------------------------------------------------------------------ 14 recommendation
        M("## 14 · What the extension scientist and the researcher can do on Monday"),
        I("""
**For the helpline.** TF-IDF + logistic regression is fast, transparent and the right *baseline*, but on new phrasings it
routes only {{acc_tpl}} % of messages correctly (macro-F1 {{f1_tpl}}), and its confidence does not make it safe. Use it to
**suggest** the top two desks to a human operator (right {{top2_tpl}} % of the time), not to answer farmers automatically. Report
every score on held-out *phrasings* (or held-out farmers, villages, months), never on a random split, which here gave a misleading
{{f1_random}}.

**For the literature.** Counting is enough for a first map: top TF-IDF terms and NMF topics recover the six queries
({{nmf_purity}} % agreement), cosine search works when the query words are in the text, and keyword trends are quick to
compute. But search misses synonyms (ragi / finger millet) and rare terms (blast), and trends from a query-based sample
are not trends of the field.

**Limitations.** The farmer messages are synthetic and template-based: real messages are longer, misspelt, multilingual
(including Kannada script) and unbalanced. The abstracts are a relevance-ranked OpenAlex sample with overlapping topics.
Every model here sees words, not meaning: Session 2 replaces counts with contextual vectors from Transformers.
"""),
        TEACH("""
Close with the decision: "Would you let this model answer farmers on its own?" (No: suggest, do not decide.) Then bridge:
"Every method today counted strings. *ragi* and *finger millet* were different columns; *bandilla* meant nothing. Session 2
gives each word a vector that knows its neighbours in the sentence."
"""),
    ],
)

KEYS["1"] = {
    "n_q": "len(queries)", "n_abs": "len(abstracts)", "n_codemix": "n_codemix",
    "pct_codemix": "round(100 * n_codemix / len(queries), 1)", "abs_words": "int(round(abstract_len.mean()))",
    "voc0": "f'{ladder_table.vocabulary.iloc[0]:,}'", "voc1": "f'{ladder_table.vocabulary.iloc[1]:,}'",
    "voc2": "f'{ladder_table.vocabulary.iloc[2]:,}'", "voc3": "f'{ladder_table.vocabulary.iloc[3]:,}'",
    "voc4": "f'{ladder_table.vocabulary.iloc[4]:,}'", "voc5": "f'{ladder_table.vocabulary.iloc[5]:,}'",
    "voc_drop": "int(round(100 * (1 - ladder_table.vocabulary.iloc[5] / ladder_table.vocabulary.iloc[0])))",
    "abs_neg_pct": "round(abs_negation_pct, 1)", "abs_system_n": "abs_system_n",
    "kn_ascii_n": "len(kn_ascii)", "kn_sklearn_n": "len(kn_sklearn)", "kn_sklearn_tokens": "', '.join(kn_sklearn)",
    "kn_unicode_n": "len(kn_unicode)", "kn_len": "len(kannada_msg)", "kn_len_nfd": "len(kn_nfd)",
    "n_tokens_abs": "f'{n_tokens_abs:,}'", "vocab_abs": "f'{vocab_abs:,}'", "top_word": "top_words.word.iloc[0]",
    "top100_share": "round(top100_share, 1)", "hapax_pct": "round(hapax_pct, 1)", "zipf_slope": "round(zipf_slope, 2)",
    "dtm_cols1": "f'{int(ngram_table.loc[\"1-grams\", \"columns\"]):,}'",
    "dtm_cols2": "f'{int(ngram_table.loc[\"2-grams\", \"columns\"]):,}'",
    "dtm_cols3": "f'{int(ngram_table.loc[\"3-grams\", \"columns\"]):,}'",
    "dtm_dense1": "round(ngram_table.loc['1-grams', 'non-zero cells %'], 2)",
    "tri_once": "round(ngram_table.loc['3-grams', 'seen only once %'], 1)",
    "bi1": "bi_totals.index[0]", "bi2": "bi_totals.index[1]", "bi3": "bi_totals.index[2]",
    "tiny_n_terms": "len(tiny_vocab)", "idf_blast": "round(tiny_idf['blast'], 4)", "idf_variety": "round(tiny_idf['variety'], 4)",
    "d1_norm": "round(tiny_norms['d1'], 3)", "w_d1_blast": "round(tiny_hand.loc['d1', 'blast'], 3)",
    "tiny_max_diff": "f'{tiny_max_diff:.0e}'",
    "abs_tfidf_cols": "f'{X_abs.shape[1]:,}'",
    "tt_disease": "', '.join(t for t, _ in topic_top['crop disease'][:3])",
    "tt_soil": "', '.join(t for t, _ in topic_top['soil health'][:3])",
    "tt_irrigation": "', '.join(t for t, _ in topic_top['irrigation'][:3])",
    "tt_pest": "', '.join(t for t, _ in topic_top['pest management'][:3])",
    "tt_yield": "', '.join(t for t, _ in topic_top['crop yield'][:3])",
    "tt_millets": "', '.join(t for t, _ in topic_top['millets'][:3])",
    "drip_top": "hits_drip.title.iloc[0]", "drip_top_cos": "hits_drip.cosine.iloc[0]",
    "n_blast_abs": "n_blast_abs", "best_blast_rank": "best_blast_rank",
    "blast_top_cos": "hits_blast.cosine.iloc[0]", "blast_second_cos": "hits_blast.cosine.iloc[1]",
    "blast_other_ranks": "' and '.join(str(int(r)) for r in sorted(blast_rank[has_blast])[1:])",
    "n_ragi": "n_ragi", "n_finger": "n_finger", "n_eleusine": "n_eleusine", "n_ragi_only": "n_ragi_only",
    "f1_random": "round(f1_random, 2)", "f1_tpl": "round(f1_tpl, 2)",
    "acc_random": "round(100 * acc_random, 1)", "acc_tpl": "round(100 * acc_tpl, 1)",
    "n_train_tpl": "len(tpl_train)", "n_test_tpl": "len(tpl_test)",
    "n_tpl_test": "int(split['test'].sum())", "n_tpl_all": "len(split)",
    "tpl_seen_pct": "int(round(tpl_seen_pct))", "nn_random_med": "round(float(np.median(nn_random)), 2)",
    "nn_tpl_med": "round(float(np.median(nn_tpl)), 2)",
    "best_class": "recall_tpl.index[-1]", "best_recall": "round(recall_tpl.iloc[-1], 1)",
    "worst_class": "recall_tpl.index[0]", "worst_recall": "round(recall_tpl.iloc[0], 1)",
    "scheme_n": "int(cm_tpl[classes.index('scheme')].sum())",
    "scheme_to": "classes[int(np.argmax(np.where(np.arange(len(classes)) == classes.index('scheme'), -1, cm_tpl[classes.index('scheme')])))]",
    "scheme_to_n": "int(np.max(np.where(np.arange(len(classes)) == classes.index('scheme'), -1, cm_tpl[classes.index('scheme')])))",
    "filler_examples": "', '.join(f'\"{t}\" ({c})' for c in classes for t in top_ngrams[c] if t in ENGLISH_STOP_WORDS)",
    "n_wrong": "len(wrong)", "mixed_err": "int(round(mixed_err))", "english_err": "int(round(english_err))",
    "tau": "TAU", "cov_rnd": "round(cov_rnd.loc[TAU, 'answered automatically %'], 1)",
    "acc_rnd": "round(cov_rnd.loc[TAU, 'accuracy of those %'], 1)",
    "cov_tpl": "round(cov_tpl.loc[TAU, 'answered automatically %'], 1)",
    "acc_tpl_tau": "round(cov_tpl.loc[TAU, 'accuracy of those %'], 1)",
    "acc_all_tpl": "round(cov_tpl.loc[0.0, 'accuracy of those %'], 1)", "top2_tpl": "round(top2_tpl, 1)",
    "nmf_purity": "round(nmf_purity, 1)", "nmf_distinct": "nmf_match.nunique()",
    "nmf_t_millet": "', '.join(nmf_words[int(nmf_cross['millets'].idxmax())][:3])",
    "dl_early": "round(trend.loc['2010-17', 'deep learning'], 1)", "dl_late": "round(trend.loc['2024-26', 'deep learning'], 1)",
    "ml_early": "round(trend.loc['2010-17', 'machine learning'], 1)", "ml_late": "round(trend.loc['2024-26', 'machine learning'], 1)",
    "n_early": "int(trend.loc['2010-17', 'abstracts'])", "n_late": "int(trend.loc['2024-26', 'abstracts'])",
    "cd_early": "round(cd_share_early, 1)", "cd_late": "round(cd_share_late, 1)",
    "dl_cd_late": "round(dl_cd_late, 1)", "dl_other_late": "round(dl_other_late, 1)",
    "farmer_vocab_n": "len(farmer_vocab)", "coll_small": "coll_small", "coll_big": "coll_big",
    "nb_millet": "neighbours('millet', 3)", "nb_irrigation": "neighbours('irrigation', 3)",
    "nb_drought": "neighbours('drought', 3)", "n_blast_tok": "word_counts['blast']", "n_wv": "n_wv",
    # exported for the page (Part C explorers and theory); not shown in the notebook
    "topterms_json": "json.dumps({tp: [[t, round(w, 4)] for t, w in v] for tp, v in topic_top.items()})",
    "trend_json": "json.dumps({'years': trend_years, 'n': [int(per_year.get(y, 0)) for y in trend_years], 'kw': trend_by_year})",
    "ladder_json": "ladder_table.reset_index().to_json(orient='records')",
    "cov_json": "json.dumps({'tpl': cov_tpl.round(2).reset_index().values.tolist(), 'rnd': cov_rnd.round(2).reset_index().values.tolist()})",
    "nmf_json": "json.dumps({str(k): v for k, v in nmf_words.items()})",
    "zipf_json": "json.dumps({'rank': [int(r) for r in zipf_rank[np.unique(np.round(np.logspace(0, np.log10(len(zipf_rank)), 120)).astype(int)) - 1]], 'freq': [int(f) for f in zipf_freq[np.unique(np.round(np.logspace(0, np.log10(len(zipf_rank)), 120)).astype(int)) - 1]]})",
}
CHECKS["1"] = [
    "len(queries) == 704 and len(abstracts) == 960",
    "60 < n_codemix < 160",
    "list(ladder_table.vocabulary) == sorted(ladder_table.vocabulary, reverse=True)",
    "ladder_table.vocabulary.iloc[0] > 1.3 * ladder_table.vocabulary.iloc[5]",
    "ladder(negation_pairs[0])['4 remove stop words'] == ladder(negation_pairs[1])['4 remove stop words']",
    "ladder(negation_pairs[2])['4 remove stop words'] == ladder(negation_pairs[3])['4 remove stop words']",
    "'top' in ENGLISH_STOP_WORDS and 'system' in ENGLISH_STOP_WORDS and 'less' in ENGLISH_STOP_WORDS and 'more' in ENGLISH_STOP_WORDS",
    "'top' not in ladders[queries.index[top_dressing][0]]['4 remove stop words']",
    "'19' not in ladders[ex_grade]['3 remove numbers'] and '19' in ladders[ex_grade]['2 remove punctuation']",
    "abs_negation_pct > 20",
    "stemmer.stem('organic') == stemmer.stem('organization') == 'organ' and stemmer.stem('fisher') == 'fisher'",
    "stemmer.stem('irrigation') == 'irrig' and stemmer.stem('varieties') == 'varieti' and stemmer.stem('disease') == 'diseas'",
    "len(kn_ascii) == 0 and len(kn_unicode) == 4 and 0 < len(kn_sklearn) < 4 and kn_nfd != kannada_msg",
    "-1.2 < zipf_slope < -0.7 and hapax_pct > 30 and top100_share > 40",
    "top_words.word.iloc[0] == 'the'",
    "ngram_table['columns'].is_monotonic_increasing and ngram_table.loc['1-grams', 'non-zero cells %'] < 2",
    "'not resistant' in cv_keep.vocabulary_ and 'not resistant' not in cv_drop.vocabulary_ and bool((rows_drop[0] == rows_drop[1]).all())",
    "tiny_max_diff < 1e-12 and abs(tiny_idf['blast'] - (np.log(5 / 3) + 1)) < 1e-12",
    "topic_top['millets'][0][0].startswith('millet') and topic_top['soil health'][0][0] == 'soil'",
    "n_blast_abs == 3 and best_blast_rank == 1 and hits_blast.cosine.iloc[0] - hits_blast.cosine.iloc[1] < 0.05",
    "'blast-resistant finger millet' in abstracts.abstract[hits_blast.index[0]]",
    "all(t == 'millets' for t in hits_blast.topic)",
    "hits_drip.topic.iloc[0] == 'irrigation' and n_finger > 3 * n_ragi and n_ragi_only >= 1",
    "f1_random > 0.9 and f1_tpl < 0.6 and f1_random - f1_tpl > 0.35",
    "np.median(nn_random) > np.median(nn_tpl) + 0.2 and tpl_seen_pct > 90",
    "recall_tpl.index[0] == 'scheme' and recall_tpl.iloc[0] < 20",
    "cov_rnd.loc[TAU, 'accuracy of those %'] > 95 and cov_rnd.loc[TAU, 'answered automatically %'] > 80",
    "cov_tpl.loc[TAU, 'answered automatically %'] < 50 and cov_tpl.loc[TAU, 'accuracy of those %'] < 75",
    "cov_tpl.loc[TAU, 'accuracy of those %'] > cov_tpl.loc[0.0, 'accuracy of those %']",
    "top2_tpl > 100 * acc_tpl + 10",
    "nmf_purity > 85 and nmf_match.nunique() == 6",
    "trend.loc['2024-26', 'deep learning'] > trend.loc['2010-17', 'deep learning'] + 10",
    "cd_share_late > 3 * cd_share_early and dl_cd_late > 2 * dl_other_late",
    "coll_small > 100 and coll_big <= 2",
    "'finger' in neighbours('millet', 3) and 'drip' in neighbours('irrigation', 3) and 'stress' in neighbours('drought', 3)",
    "'blast' not in wv_index",
    "len([t for c in classes for t in top_ngrams[c] if t in ENGLISH_STOP_WORDS]) >= 2",
    "int(np.max(np.where(np.arange(len(classes)) == classes.index('scheme'), -1, cm_tpl[classes.index('scheme')]))) >= 10",
]
