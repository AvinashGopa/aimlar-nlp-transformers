/* Session 1 · Text mining: interactive flowcharts (theory pipelines and the notebook steps).
   Numbers come from the executed notebook via window.S1_DATA.k (docs/assets/s1_data.js, written by scripts/s1_make_data.py). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const K = name => { const r = (window.S1_DATA || {}).k || {}; return name in r ? r[name] : "…"; };
  const F = {};

  // ------------------------------------------------------------------ A1 the text-mining pipeline
  F.pipeline = {
    title: "The text-mining pipeline: from a pile of text to a decision", w: 960, h: 340,
    nodes: [
      N("raw", 80, 170, "Raw text", "data", "Farmer messages, abstracts, advisories, field notes. Unstructured: no columns, no numbers yet.", "messages · abstracts", 130),
      N("clean", 235, 170, "Clean and tokenise", "process", "Decide what a word is: split, lower-case, handle punctuation, numbers, stop words, Unicode. Every step is a choice that depends on the task (A2).", "task-specific", 140),
      N("count", 395, 170, "Count", "process", "Vocabulary = the list of distinct words. Each document becomes a row of counts: the document-term matrix (A3).", "bag of words · n-grams", 140),
      N("weight", 555, 170, "Weight: TF-IDF", "process", "Frequent in this document and rare elsewhere = important. Rows scaled to length 1 (A4).", "tf × idf, L2", 140),
      N("task", 720, 170, "Which question?", "decision", "The same matrix serves many tasks. Name the question before choosing the method.", "", 150, 78),
      N("search", 890, 50, "Search", "output", "Rank documents by cosine similarity to a query (A5).", "cosine", 120),
      N("classify", 890, 130, "Classify", "model", "Learn to put each message in a class, e.g. the right helpline desk (A6).", "logistic regression", 120),
      N("topics", 890, 210, "Topics", "model", "Find groups of words that occur together, without labels (A7).", "NMF · LDA", 120),
      N("trends", 890, 290, "Trends", "output", "Share of documents mentioning a term, per year (A7).", "per year, with denominators", 120),
      N("eval", 700, 295, "Evaluate honestly", "warn", "Held-out data the model has never seen in any form; macro-F1 and confusion matrix; read the errors (A6).", "no leakage", 150),
      N("act", 470, 295, "Decide and act", "output", "Route a message, shortlist papers, report a trend, with its limitations stated.", "with limitations", 150),
    ],
    edges: [E("raw", "clean"), E("clean", "count"), E("count", "weight"), E("weight", "task"), E("task", "search"), E("task", "classify"),
      E("task", "topics"), E("task", "trends"), E("task", "eval", "test"), E("eval", "act")],
    steps: [S(["raw"], "Start with a pile of text that nobody has time to read: 704 farmer messages, 960 abstracts."),
      S(["raw", "clean"], "Decide what counts as a word. Cleaning is not neutral: it can delete a fertilizer grade, a negation or a whole Kannada message."),
      S(["clean", "count"], "Count every word in every document: the bag of words, a large and very sparse matrix."),
      S(["count", "weight"], "Re-weight the counts with TF-IDF so that words typical of a document stand out."),
      S(["weight", "task"], "Name the question. The same matrix serves search, classification, topics and trends."),
      S(["task", "search", "classify", "topics", "trends"], "Four classical tasks, all built on counted words."),
      S(["task", "classify", "eval"], "Whatever the task, test on data the model has never seen in any form. A random split of near-duplicate messages scores " + K("f1_random") + "; unseen phrasings score " + K("f1_tpl") + "."),
      S(["eval", "act"], "Only then act: route, shortlist, report, and state what the method cannot see.")],
  };

  // ------------------------------------------------------------------ A2 cleaning decisions
  F.cleaning = {
    title: "Cleaning is task-specific: choose steps by the question", w: 960, h: 330,
    nodes: [
      N("text", 80, 165, "Text", "data", "One message or one abstract, in any script.", "", 120),
      N("nfc", 230, 165, "Unicode NFC", "process", "Always first: one visible syllable can be stored in two ways. NFC makes them the same string. Never strip to ASCII: it deletes Kannada.", "never ASCII-only", 140),
      N("tok", 385, 165, "Tokenise", "process", "Split into tokens. For Kannada, split on spaces and remove punctuation only: default regex patterns break words at vowel signs.", "split on spaces", 130),
      N("q", 545, 165, "What is the task?", "decision", "Search and topics tolerate heavy cleaning; meaning, claims and extraction do not.", "", 160, 80),
      N("heavy", 745, 60, "Search, topics", "process", "Lower-case, remove punctuation and stop words; stemming is optional. Smaller vocabulary, more matches.", "lower · stop words · stem?", 170),
      N("light", 745, 165, "Classify meaning, claims", "process", "Keep negations (not, no, without), keep numbers that matter (19:19:19, 2 acre), no stemming. Use n-grams.", "keep not / no / numbers", 170, 62),
      N("multi", 745, 270, "Code-mixed messages", "process", "Kannada in Latin script: English stop lists do not know 'ge', 'alli', 'ide'; spellings vary (eshtu, estu). Use character n-grams or subword models.", "char n-grams", 170),
      N("look", 900, 165, "Look at examples", "warn", "After every step print a few messages. If a step deletes the key fact, drop the step.", "after every step", 110, 62),
    ],
    edges: [E("text", "nfc"), E("nfc", "tok"), E("tok", "q"), E("q", "heavy", "search"), E("q", "light", "meaning"), E("q", "multi", "mixed"),
      E("heavy", "look"), E("light", "look"), E("multi", "look")],
    steps: [S(["text", "nfc"], "Normalise to Unicode NFC first. A string can look the same and differ in storage (" + K("kn_len") + " vs " + K("kn_len_nfd") + " code points in our Kannada example)."),
      S(["nfc", "tok"], "Tokenise without destroying scripts: ASCII-only cleaning leaves " + K("kn_ascii_n") + " tokens of a 4-word Kannada message; scikit-learn's default pattern leaves " + K("kn_sklearn_n") + " fragments."),
      S(["tok", "q"], "Now ask what the text is for. There is no single correct cleaning."),
      S(["q", "heavy"], "For search and topics, heavy cleaning is fine: vocabulary " + K("voc0") + " → " + K("voc5") + " on the farmer messages."),
      S(["q", "light"], "For meaning, keep negations: stop-word removal makes 'not resistant to blast' identical to 'resistant to blast'."),
      S(["q", "multi"], "Code-mixed messages need their own treatment: " + K("pct_codemix") + " % of our messages mix Kannada words into English."),
      S(["heavy", "light", "multi", "look"], "Whatever you choose, read examples after each step.")],
  };

  // ------------------------------------------------------------------ A3 counting: bag of words and the DTM
  F.dtm = {
    title: "From documents to a document-term matrix", w: 960, h: 300,
    nodes: [
      N("docs", 80, 150, "n documents", "data", "Here 960 abstracts or 704 messages.", "", 120),
      N("tok", 235, 150, "Tokens", "process", "The cleaned words of each document, in order.", "", 120),
      N("vocab", 390, 70, "Vocabulary", "process", "All distinct tokens, sorted: column j of the matrix = word j. Words seen only in the test set must not be added (leakage).", "V distinct words", 140),
      N("ngr", 390, 230, "Add n-grams?", "decision", "Bigrams and trigrams = runs of 2 or 3 consecutive words. They bring back some order ('drip irrigation', 'not resistant'), with many more columns.", "", 150, 74),
      N("count", 570, 150, "Count per document", "process", "x[i, j] = how often word j occurs in document i (or 1/0 for binary).", "x_ij", 140),
      N("dtm", 750, 150, "Document-term matrix", "output", "n × V, almost all zeros: stored as a sparse matrix.", "n × V, sparse", 150),
      N("zipf", 905, 60, "Zipf's law", "warn", "A few words are everywhere, most are rare: frequency ∝ 1/rank.", "", 100),
      N("order", 905, 240, "Order lost", "warn", "'rain after sowing' and 'sowing after rain' have the same bag of words.", "", 100),
    ],
    edges: [E("docs", "tok"), E("tok", "vocab"), E("tok", "ngr"), E("vocab", "count"), E("ngr", "count"), E("count", "dtm"), E("dtm", "zipf", "", { dashed: true }), E("dtm", "order", "", { dashed: true })],
    steps: [S(["docs", "tok"], "Clean and tokenise every document."),
      S(["tok", "vocab"], "Collect the vocabulary: " + K("vocab_abs") + " distinct words in the 960 abstracts."),
      S(["tok", "ngr"], "Optionally add n-grams of consecutive words: unigram columns " + K("dtm_cols1") + ", bigram columns " + K("dtm_cols2") + "."),
      S(["vocab", "ngr", "count"], "Count each column in each document."),
      S(["count", "dtm"], "The result is the document-term matrix: only " + K("dtm_dense1") + " % of its cells are non-zero."),
      S(["dtm", "zipf"], "Zipf: the 100 most frequent words are " + K("top100_share") + " % of all tokens; " + K("hapax_pct") + " % of words occur once."),
      S(["dtm", "order"], "The price of counting: word order is gone, except inside n-grams.")],
  };

  // ------------------------------------------------------------------ A4 TF-IDF
  F.tfidf = {
    title: "TF-IDF, step by step (scikit-learn defaults)", w: 960, h: 300,
    nodes: [
      N("counts", 80, 150, "Counts tf(t, d)", "data", "How often term t occurs in document d.", "from the DTM", 130),
      N("df", 240, 70, "Document frequency", "process", "df(t) = number of documents that contain t at least once.", "df(t)", 140),
      N("idf", 410, 70, "Smoothed idf", "process", "idf(t) = ln((1 + n)/(1 + df(t))) + 1. The +1 inside acts as one extra document containing every term; the +1 outside keeps terms found everywhere from getting weight 0.", "ln((1+n)/(1+df)) + 1", 160),
      N("mult", 470, 210, "tf × idf", "process", "Multiply each count by its term's idf. Optional: sublinear tf = 1 + ln(tf).", "", 120),
      N("l2", 650, 150, "Divide by length", "process", "Divide each row by its Euclidean (L2) length so every document vector has length 1: long and short documents become comparable.", "‖row‖ = 1", 140),
      N("vec", 820, 150, "Weighted vector", "output", "Each document is now a unit vector; the dot product of two rows is their cosine similarity.", "unit length", 130),
      N("myth", 820, 260, "Not a frequency", "warn", "TF-IDF is a weighting of counts, not 'word frequency', and its values depend on the whole collection.", "", 130),
    ],
    edges: [E("counts", "df"), E("df", "idf"), E("counts", "mult"), E("idf", "mult"), E("mult", "l2"), E("l2", "vec"), E("vec", "myth", "", { dashed: true })],
    steps: [S(["counts"], "Start from the counts of the document-term matrix."),
      S(["counts", "df"], "Count in how many documents each term appears."),
      S(["df", "idf"], "Turn it into the smoothed idf: in the worked example 'blast' (2 of 4 sentences) gets " + K("idf_blast") + ", 'variety' (1 of 4) gets " + K("idf_variety") + "."),
      S(["counts", "idf", "mult"], "Multiply: words frequent here and rare elsewhere get the largest weights."),
      S(["mult", "l2"], "Divide each row by its length (" + K("d1_norm") + " for sentence d1)."),
      S(["l2", "vec"], "Each document is a unit vector: 'blast' weighs " + K("w_d1_blast") + " in d1. scikit-learn agrees with the hand computation to " + K("tiny_max_diff") + "."),
      S(["vec", "myth"], "Remember: a weighting, not a frequency.")],
  };

  // ------------------------------------------------------------------ A5 search
  F.search = {
    title: "Keyword search with TF-IDF and cosine similarity", w: 960, h: 300,
    nodes: [
      N("corpus", 80, 80, "Abstracts", "data", "960 abstracts, already turned into L2-normalised TF-IDF rows.", "X: 960 × V", 120),
      N("query", 80, 220, "Query", "data", "A few words typed by the researcher, e.g. 'finger millet blast resistance'.", "a very short document", 120),
      N("vq", 260, 220, "Same vectorizer", "process", "Transform the query with the vectorizer fitted on the abstracts: same vocabulary, same idf. Words not in the vocabulary are ignored.", "transform, not fit", 140),
      N("cos", 450, 150, "Cosine similarity", "process", "cos(q, d) = q·d / (‖q‖‖d‖). With unit-length rows this is one sparse matrix product X·q.", "X · q", 140),
      N("rank", 630, 150, "Rank", "output", "Sort documents by score and show the top k.", "top k", 120),
      N("read", 800, 80, "Read the top hits", "output", "A person checks relevance. Scores are relative: there is no 'nothing found' threshold.", "", 140),
      N("miss", 800, 230, "Misses synonyms", "warn", "'ragi' and 'finger millet' are different columns; rare terms carry little evidence. Embeddings (Session 2) search by meaning.", "ragi ≠ finger millet", 140),
    ],
    edges: [E("query", "vq"), E("corpus", "cos"), E("vq", "cos"), E("cos", "rank"), E("rank", "read"), E("rank", "miss", "", { dashed: true })],
    steps: [S(["corpus"], "The abstracts are already TF-IDF vectors of length 1."),
      S(["query", "vq"], "The query goes through the same vectorizer (transform only)."),
      S(["corpus", "vq", "cos"], "Cosine similarity with every abstract in one matrix product."),
      S(["cos", "rank"], "Sort by score: the drip-irrigation query's top hit scores " + K("drip_top_cos") + "."),
      S(["rank", "read"], "Read the hits. For 'finger millet blast resistance' the first hit scores " + K("blast_top_cos") + " and the next " + K("blast_second_cos") + ": almost no separation."),
      S(["rank", "miss"], K("n_finger") + " abstracts say 'finger millet', " + K("n_ragi") + " say 'ragi': keyword search cannot know they are one crop.")],
  };

  // ------------------------------------------------------------------ A6 classification
  F.classify = {
    title: "Text classification with an honest test", w: 960, h: 340,
    nodes: [
      N("msgs", 80, 170, "Labelled messages", "data", "704 synthetic messages, each with its desk (7 classes).", "704 × 7 desks", 130),
      N("split", 250, 170, "How to split?", "decision", "Random rows, or whole phrasing templates (or farmers, villages, months) held out? This choice decides what the score means.", "", 150, 80),
      N("train", 430, 90, "Fit on training only", "process", "Vocabulary, idf and model weights come from the training messages only (a Pipeline does this).", "Pipeline", 150),
      N("model", 610, 90, "TF-IDF + logistic regression", "model", "One weight per n-gram and class; softmax turns scores into probabilities for the 7 desks.", "softmax over 7 desks", 170, 62),
      N("test", 610, 250, "Score on the test set", "process", "Macro-F1 (each class counts equally) and the confusion matrix.", "macro-F1, confusion", 160),
      N("errors", 790, 250, "Read the errors", "warn", "Keep misclassified messages visible; they show what counting cannot do.", "", 130),
      N("decide", 880, 90, "Use or not?", "output", "Automatic routing, suggestions to a person, or not at all.", "", 120),
    ],
    edges: [E("msgs", "split"), E("split", "train", "train part"), E("split", "test", "test part", { via: [[250, 250]] }), E("train", "model"),
      E("model", "test"), E("test", "errors"), E("errors", "decide"), E("model", "decide", "", { dashed: true })],
    steps: [S(["msgs"], "The extension scientist's labelled messages."),
      S(["msgs", "split"], "Decide how to split. A random split puts near-copies of the same phrasing in train and test."),
      S(["split", "train", "model"], "Fit the vectorizer and the logistic regression on the training part only."),
      S(["split", "model", "test"], "Score the held-out part: random split macro-F1 " + K("f1_random") + ", unseen phrasing " + K("f1_tpl") + "."),
      S(["test", "errors"], "Read the confusion matrix and the errors: " + K("worst_class") + " messages reach their desk only " + K("worst_recall") + " % of the time."),
      S(["errors", "decide"], "Decide how to use the model: here, suggest desks to a person; do not answer farmers automatically.")],
  };

  // ------------------------------------------------------------------ A7 topics and trends
  F.topics = {
    title: "Topics with NMF, and keyword trends", w: 960, h: 320,
    nodes: [
      N("X", 80, 110, "TF-IDF matrix X", "data", "960 abstracts × terms, non-negative. Common science words ('study', 'results') removed.", "n × V, ≥ 0", 130),
      N("nmf", 260, 110, "NMF: X ≈ W H", "model", "Find non-negative W (n × k) and H (k × V) that minimise the squared error ‖X − WH‖².", "k topics", 140),
      N("H", 450, 50, "H: topics", "output", "Each row of H is a topic: a weighted list of words. Read its top words.", "k × V", 120),
      N("W", 450, 170, "W: mixtures", "output", "Each row of W says how much of each topic an abstract contains.", "n × k", 120),
      N("name", 630, 110, "Name and check", "process", "People name the topics and check them against known groups; k is a choice.", "k is a choice", 130),
      N("trend", 260, 260, "Mentions per year", "process", "Share of abstracts in each year that mention a term: mentions ÷ abstracts of that year.", "share, not count", 150),
      N("caveat", 630, 260, "Who is in the sample?", "warn", "A query-based sample changes composition over time; a 'trend' can be a sampling effect.", "", 150),
      N("report", 840, 180, "Report", "output", "Topic map and trends, with the sample described.", "", 120),
    ],
    edges: [E("X", "nmf"), E("nmf", "H"), E("nmf", "W"), E("H", "name"), E("W", "name"), E("X", "trend", "", { via: [[80, 260]] }), E("trend", "caveat"), E("name", "report"), E("caveat", "report")],
    steps: [S(["X"], "Start from the TF-IDF matrix of the abstracts."),
      S(["X", "nmf"], "NMF factorises it into k = 6 non-negative parts."),
      S(["nmf", "H", "W"], "H gives word lists (topics), W gives each abstract's topic mixture."),
      S(["H", "W", "name"], "Name the topics. Here " + K("nmf_purity") + " % of abstracts fall in the topic matching their search query."),
      S(["X", "trend"], "For trends, count mentions per year and divide by that year's abstracts: 'deep learning' " + K("dl_early") + " % (2010-17) → " + K("dl_late") + " % (2024-26)."),
      S(["trend", "caveat"], "But crop-disease abstracts are " + K("cd_early") + " % of 2010-17 and " + K("cd_late") + " % of 2024-26: part of the trend is the sample."),
      S(["name", "caveat", "report"], "Report both, with the sample described.")],
  };

  // ------------------------------------------------------------------ A8 word2vec
  F.word2vec = {
    title: "Meaning from neighbours: word2vec in one picture", w: 960, h: 330,
    nodes: [
      N("corpus", 80, 165, "Running text", "data", "Millions of sentences, e.g. 'farmers apply neem cake before sowing'.", "", 120),
      N("win", 240, 165, "Slide a window", "process", "Take each word as the centre and the words up to c positions left and right as its context.", "window c = 2", 130),
      N("pairs", 400, 165, "(centre, context) pairs", "process", "(neem, apply), (neem, cake), (neem, before) ... Training data made from raw text, no labels needed.", "", 150),
      N("sg", 590, 85, "Skip-gram", "model", "Predict each context word from the centre word. Good for rare words.", "centre → context", 140),
      N("cbow", 590, 245, "CBOW", "model", "Predict the centre word from the average of its context words. Faster.", "context → centre", 140),
      N("emb", 770, 165, "Word vectors", "output", "The weights of the single projection layer (a lookup table, one row per word, e.g. 100-300 numbers) are the vectors. Shallow, not deep.", "one row per word", 140),
      N("limit", 905, 70, "One vector per word", "warn", "'blast' (rice disease) and 'blast' (explosion) share one vector; 'lodging' of a crop and of a guest too.", "", 100, 70),
      N("next", 905, 260, "Session 2", "ai", "Transformers give each word a vector that depends on its sentence.", "contextual", 100, 62),
    ],
    edges: [E("corpus", "win"), E("win", "pairs"), E("pairs", "sg"), E("pairs", "cbow"), E("sg", "emb"), E("cbow", "emb"), E("emb", "limit", "", { dashed: true }), E("emb", "next")],
    steps: [S(["corpus"], "Start from plain running text: no labels."),
      S(["corpus", "win"], "Slide a window over every sentence."),
      S(["win", "pairs"], "Each position gives (centre, context) pairs."),
      S(["pairs", "sg", "cbow"], "Train a tiny network either to predict the context from the centre (skip-gram) or the centre from the context (CBOW)."),
      S(["sg", "cbow", "emb"], "Keep the projection weights: words used in similar company get similar vectors. Our count-based version finds millet → " + K("nb_millet") + "."),
      S(["emb", "limit"], "Limit: one vector per word, whatever the sense; words too rare get none ('blast' occurs " + K("n_blast_tok") + " times in our abstracts)."),
      S(["emb", "next"], "Contextual vectors from Transformers remove this limit: Session 2.")],
  };

  // ------------------------------------------------------------------ notebook flows
  F.ladder_nb = {
    title: "The cleaning ladder (Notebook, section 2)", w: 960, h: 290,
    nodes: [
      N("s0", 75, 90, "0 split on spaces", "data", "Raw tokens: 'Ragi', 'ragi,' and 'ragi' are three different words.", "vocab " + K("voc0"), 125),
      N("s1", 215, 90, "1 lower-case", "process", "'Ragi' = 'ragi'. Loses the difference between 'DAP' and 'dap' (rarely matters).", "vocab " + K("voc1"), 120),
      N("s2", 355, 90, "2 punctuation", "process", "Unicode punctuation becomes a space: 'PM-KISAN' → 'pm kisan', '19:19:19' → '19 19 19'.", "vocab " + K("voc2"), 120),
      N("s3", 495, 90, "3 numbers", "process", "Pure digits removed: the fertilizer grade 19:19:19 and the '2' of '2 acre' disappear.", "vocab " + K("voc3"), 120),
      N("s4", 635, 90, "4 stop words", "process", "scikit-learn's list (318 words) also removes not, no, never, without, top, less, more, system.", "vocab " + K("voc4"), 120),
      N("s5", 775, 90, "5 stem (Porter)", "process", "Rule-based suffix stripping: irrigation → irrig, organic and organization → organ.", "vocab " + K("voc5"), 125),
      N("w3", 495, 225, "Lost: 19:19:19", "warn", "A key fact for the fertilizer desk is gone.", "", 130),
      N("w4", 635, 225, "Lost: not, top", "warn", "'not resistant' = 'resistant'; 'top dressing' = 'dressing'.", "", 130),
      N("w5", 900, 160, "Non-words", "warn", "Stems are keys, not words; Kannada passes untouched.", "", 100),
    ],
    edges: [E("s0", "s1"), E("s1", "s2"), E("s2", "s3"), E("s3", "s4"), E("s4", "s5"), E("s3", "w3", "", { dashed: true }), E("s4", "w4", "", { dashed: true }), E("s5", "w5", "", { dashed: true })],
    steps: [S(["s0"], "Split on spaces: " + K("voc0") + " distinct words in 704 messages."),
      S(["s0", "s1"], "Lower-case: " + K("voc1") + "."), S(["s1", "s2"], "Remove punctuation: " + K("voc2") + "."),
      S(["s2", "s3", "w3"], "Remove numbers: " + K("voc3") + ", and the fertilizer grade 19:19:19 is gone."),
      S(["s3", "s4", "w4"], "Remove stop words: " + K("voc4") + ", and so are 'not' and 'top'."),
      S(["s4", "s5", "w5"], "Stem: " + K("voc5") + " (−" + K("voc_drop") + " % in all). Smaller is not always better.")],
  };

  F.search_nb = {
    title: "Searching 960 abstracts for 'finger millet blast resistance'", w: 960, h: 270,
    nodes: [
      N("q", 85, 135, "Query", "data", "'finger millet blast resistance'", "4 words", 120),
      N("v", 240, 135, "TF-IDF vector", "process", "Transformed with the vectorizer fitted on the abstracts (words + bigrams).", "", 130),
      N("dot", 400, 135, "X · q", "process", "Cosine with all 960 abstracts at once.", "960 scores", 120),
      N("top", 560, 135, "Top 5", "output", "Rank 1 is the one millet abstract that mentions blast-resistant finger millet; ranks 2-5 are general millet papers.", "", 120),
      N("few", 740, 65, "Only " + K("n_blast_abs") + " abstracts say blast", "warn", "The collection has almost nothing on the question: the list is filled with near-misses.", "", 160),
      N("syn", 740, 205, "ragi vs finger millet", "warn", K("n_ragi_only") + " abstracts say 'ragi' but never 'finger millet'.", "", 160),
      N("emb", 905, 135, "Meaning search", "ai", "Session 2: embeddings place synonyms close together.", "", 100),
    ],
    edges: [E("q", "v"), E("v", "dot"), E("dot", "top"), E("top", "few", "", { dashed: true }), E("top", "syn", "", { dashed: true }), E("few", "emb"), E("syn", "emb")],
    steps: [S(["q", "v"], "Vectorise the query with the abstracts' vocabulary."), S(["v", "dot"], "One sparse matrix product scores every abstract."),
      S(["dot", "top"], "The first hit (cosine " + K("blast_top_cos") + ") is relevant; the second scores " + K("blast_second_cos") + " and is not."),
      S(["top", "few"], "Only " + K("n_blast_abs") + " of 960 abstracts mention blast."), S(["top", "syn"], "Synonyms split the evidence."),
      S(["few", "syn", "emb"], "Search by meaning is the next step.")],
  };

  F.leakage_nb = {
    title: "Two ways to test the same classifier", w: 960, h: 300,
    nodes: [
      N("all", 80, 150, "704 messages", "data", "Written from 88 phrasing templates.", "88 templates", 120),
      N("rnd", 270, 70, "Random split", "process", "Test rows drawn at random: messages from the same template land on both sides.", "", 130),
      N("tpl", 270, 230, "Hold out templates", "process", "Whole templates go to the test set: every test phrasing is new to the model.", K("n_tpl_test") + " of 88 templates", 140),
      N("near", 470, 70, "Near-copies in test", "warn", K("tpl_seen_pct") + " % of test messages share a template with training; median similarity to the nearest training message " + K("nn_random_med") + ".", "", 150),
      N("new", 470, 230, "New phrasings", "process", "Median similarity to the nearest training message " + K("nn_tpl_med") + ".", "", 140),
      N("f1r", 680, 70, "macro-F1 " + K("f1_random"), "warn", "Optimistic: measures memory of phrasings.", "looks deployable", 140),
      N("f1t", 680, 230, "macro-F1 " + K("f1_tpl"), "output", "Honest: what a helpline would see with new messages.", "report this", 140),
      N("rule", 880, 150, "Rule", "output", "Hold out what will be new in use: phrasings, farmers, villages, seasons, years.", "", 120),
    ],
    edges: [E("all", "rnd"), E("all", "tpl"), E("rnd", "near"), E("tpl", "new"), E("near", "f1r"), E("new", "f1t"), E("f1r", "rule", "", { dashed: true }), E("f1t", "rule")],
    steps: [S(["all"], "The same 704 messages and the same model."), S(["all", "rnd", "near"], "A random split leaks near-copies into the test set."),
      S(["near", "f1r"], "It reports macro-F1 " + K("f1_random") + "."), S(["all", "tpl", "new"], "Holding out whole templates makes every test phrasing new."),
      S(["new", "f1t"], "It reports macro-F1 " + K("f1_tpl") + "."), S(["f1r", "f1t", "rule"], "Hold out whatever will be new when the model is used.")],
  };

  F.routing_nb = {
    title: "Confidence threshold: route automatically, or ask an expert", w: 960, h: 290,
    nodes: [
      N("msg", 80, 145, "New message", "data", "A farmer's message arrives at the helpline.", "", 120),
      N("clf", 240, 145, "Classifier", "model", "TF-IDF + logistic regression gives a probability for each of the 7 desks.", "7 probabilities", 130),
      N("conf", 420, 145, "Top probability ≥ τ?", "decision", "τ is a policy choice: higher τ = fewer automatic answers, hopefully more accurate.", "", 170, 80),
      N("auto", 620, 60, "Route automatically", "output", "Unseen phrasing at τ = " + K("tau") + ": " + K("cov_tpl") + " % of messages, " + K("acc_tpl_tau") + " % of them right.", "", 150),
      N("human", 620, 230, "Human expert", "process", "Uncertain messages go to a person, with the top-two desks as a suggestion.", "top-2 right " + K("top2_tpl") + " %", 150),
      N("check", 840, 145, "Monitor", "warn", "Check a sample of automatic answers every week; confidence learned from familiar phrasings is over-confident on new ones.", "", 150, 62),
    ],
    edges: [E("msg", "clf"), E("clf", "conf"), E("conf", "auto", "yes"), E("conf", "human", "no"), E("auto", "check"), E("human", "check", "", { dashed: true })],
    steps: [S(["msg", "clf"], "The classifier scores every desk."), S(["clf", "conf"], "Compare the top probability with τ."),
      S(["conf", "auto"], "Confident: route automatically. On the random split this covers " + K("cov_rnd") + " % at " + K("acc_rnd") + " % accuracy; on new phrasings " + K("cov_tpl") + " % at " + K("acc_tpl_tau") + " %."),
      S(["conf", "human"], "Uncertain: a person decides, helped by the top-two suggestion."), S(["auto", "human", "check"], "Monitor: confidence is not a guarantee.")],
  };

  F.ppmi_nb = {
    title: "Word vectors from co-occurrence counts (PPMI + SVD)", w: 960, h: 270,
    nodes: [
      N("tok", 80, 135, "Abstract tokens", "data", "Stop words removed; words seen at least 10 times kept.", K("n_wv") + " words", 130),
      N("co", 245, 135, "Co-occurrence counts", "process", "How often word i is within 4 positions of word j.", "± 4 words", 140),
      N("ppmi", 410, 135, "PPMI", "process", "log P(i, j)/(P(i)P(j)): more often together than chance? Negative values set to 0.", "max(0, PMI)", 120),
      N("svd", 565, 135, "Truncated SVD", "process", "Compress each word's row to 100 numbers.", "100 dimensions", 130),
      N("nb", 730, 135, "Nearest neighbours", "output", "Cosine between word vectors: millet → " + K("nb_millet") + ".", "", 140),
      N("rare", 900, 60, "Rare words: no vector", "warn", "'blast' occurs " + K("n_blast_tok") + " times: no vector.", "", 100, 62),
      N("one", 900, 210, "One vector per word", "warn", "Every sense of a word shares one vector.", "", 100, 62),
    ],
    edges: [E("tok", "co"), E("co", "ppmi"), E("ppmi", "svd"), E("svd", "nb"), E("nb", "rare", "", { dashed: true }), E("nb", "one", "", { dashed: true })],
    steps: [S(["tok", "co"], "Count neighbours within 4 words."), S(["co", "ppmi"], "Keep only pairs that co-occur more often than chance."),
      S(["ppmi", "svd"], "Compress to 100 dimensions."), S(["svd", "nb"], "Similar company → similar vectors."),
      S(["nb", "rare", "one"], "Two limits that Transformers address: rare words and one sense per word.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
