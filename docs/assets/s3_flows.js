/* Case studies (s3): interactive flowcharts. Numbers come from the executed notebooks (window.S3_DATA, docs/assets/s3_data.js). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const K = (nb, name) => { const r = (window.S3_DATA || {})["k" + nb] || {}; return name in r ? r[name] : "…"; };
  const F = {};

  // ------------------------------------------------------------------ A1 how to judge an NLP system
  F.judge = {
    title: "Before you trust an NLP system: six checks", w: 980, h: 340,
    nodes: [
      N("data", 90, 90, "Labelled examples", "data", "Messages, abstracts or questions with the correct answer, labelled by people who know the domain. Note where each example came from (template, farmer, district, date, source).", "with their origin", 140),
      N("split", 280, 90, "Split by group", "process", "Hold out <b>whole groups</b>: phrasing templates, farmers, districts or time periods. A random split of rows puts near-copies in both halves and inflates the score (Case 1: macro-F1 " + K(1, "f1_random") + " on a random split vs " + K(1, "f1_honest") + " on unseen phrasing).", "templates · districts · time", 150),
      N("leak", 280, 250, "Leakage?", "warn", "Anything fitted on the test data leaks: the vocabulary, the scaler, the epoch you picked because the test score looked best, a threshold tuned on the test set. Fit and choose everything on the training part only.", "vocabulary · epochs · thresholds", 150),
      N("metric", 480, 90, "Macro-F1 + confusion matrix", "process", "Accuracy hides small classes. Macro-F1 averages the F1 of every class with equal weight; the confusion matrix shows <i>which</i> desks are mixed up. Case 1: TF-IDF had F1 " + K(1, "tfidf_worst_f1") + " on the " + K(1, "tfidf_worst_desk") + " desk.", "every class counts", 170),
      N("cover", 680, 90, "Coverage vs accuracy", "decision", "Most systems give a confidence. Act automatically only above a threshold τ chosen on training data; the rest goes to a person. Report both numbers: the share handled automatically and its accuracy.", "", 160, 74),
      N("faith", 680, 250, "Faithfulness", "ai", "For systems that <i>write</i> (RAG, summaries, translation): does every sentence come from a cited source? Fluent text is not evidence. Screen automatically, then read.", "generators only", 160),
      N("human", 880, 170, "Human review + monitoring", "output", "Name a person who checks a sample every week, logs errors, and re-measures after any change of data, model or season. A model is a first sorter or a first draft, not the decision-maker.", "", 150, 62),
    ],
    edges: [E("data", "split"), E("split", "leak", "check", { dashed: true }), E("split", "metric"), E("metric", "cover"), E("cover", "human"),
      E("metric", "faith", "if it writes text", { via: [[480, 250]] }), E("faith", "human")],
    steps: [S(["data"], "Start from examples whose correct answer is known, and keep track of where each one came from."),
      S(["data", "split"], "Hold out <b>whole groups</b> (templates, farmers, districts, years), never single rows: tomorrow's inputs are new."),
      S(["split", "leak"], "Hunt for leakage: nothing may be fitted or chosen on the test data, not even the number of epochs."),
      S(["split", "metric"], "Score with <b>macro-F1</b> and look at the <b>confusion matrix</b>, not just accuracy."),
      S(["metric", "cover"], "Use the confidence: act automatically above a threshold, send the rest to a person; report coverage <i>and</i> accuracy."),
      S(["metric", "faith"], "For generated text, check <b>faithfulness</b>: each claim must be supported by a cited source."),
      S(["cover", "faith", "human"], "Keep a person responsible: review samples, monitor drift, re-measure after every change.")],
  };

  // ------------------------------------------------------------------ CS1 notebook pipeline
  F.cs1_triage = {
    title: "Helpline triage: from a farmer's message to the right desk", w: 980, h: 360,
    nodes: [
      N("msg", 80, 180, "Farmer's message", "data", "WhatsApp or SMS text: English, Kannada in Latin letters, or both (\"ragi bele eshtu ivattu\"). Case 1 uses 704 synthetic messages; " + K(1, "pct_cm") + " % are code-mixed.", "English · code-mixed", 130),
      N("tfidf", 290, 40, "(a) TF-IDF + LR", "process", "Sparse word and word-pair weights, then logistic regression. Runs in the browser. Held-out macro-F1 " + K(1, "tfidf_f1") + ".", "macro-F1 " + K(1, "tfidf_f1"), 160),
      N("nli", 290, 110, "(b) zero-shot NLI", "model", "\"Does this message entail <i>This example is market prices</i>?\" for every desk; highest entailment wins. No training data. Macro-F1 " + K(1, "nli_f1") + " (only " + K(1, "nli_desc_f1") + " with long descriptions).", "macro-F1 " + K(1, "nli_f1"), 160),
      N("bzs", 290, 180, "(c) zero-shot bge", "model", "Embed the message and a one-line description of each desk; pick the most similar desk. No training data. Macro-F1 " + K(1, "bge_zs_f1") + ".", "macro-F1 " + K(1, "bge_zs_f1"), 160),
      N("blr", 290, 250, "(d) bge + LR", "model", "The 768 embedding numbers of each training message feed a logistic regression. Best system: macro-F1 " + K(1, "bge_lr_f1") + ".", "macro-F1 " + K(1, "bge_lr_f1"), 160),
      N("ft", 290, 320, "(e) fine-tuned DistilBERT", "model", "All 66 M weights updated for 5 epochs on 522 messages. Macro-F1 " + K(1, "ft_min") + "-" + K(1, "ft_max") + " over 3 seeds: too little, too repetitive data.", "macro-F1 " + K(1, "ft_f1"), 160),
      N("prob", 500, 180, "Probabilities per desk", "process", "Every system gives 7 numbers that sum to 1. The largest is the predicted desk; its value is the confidence.", "7 desks", 140),
      N("tau", 680, 180, "Confidence ≥ τ ?", "decision", "τ is chosen on the training templates (out-of-fold), aiming at 90 % accuracy: τ = " + K(1, "tau_best") + " for bge + LR.", "", 140, 74),
      N("route", 880, 100, "Route to the desk", "output", "About " + K(1, "cov_best") + " % of the test messages are routed automatically; " + K(1, "acc_routed") + " % of them reach the right desk.", K(1, "cov_best") + " % of messages", 140),
      N("human", 880, 260, "Human queue", "warn", "The other " + K(1, "to_human") + " % are read by a staff member, including most code-mixed messages, where the best system has macro-F1 " + K(1, "cm_f1") + ".", K(1, "to_human") + " % of messages", 140),
    ],
    edges: [E("msg", "tfidf"), E("msg", "nli"), E("msg", "bzs"), E("msg", "blr"), E("msg", "ft"),
      E("tfidf", "prob"), E("nli", "prob"), E("bzs", "prob"), E("blr", "prob"), E("ft", "prob"),
      E("prob", "tau"), E("tau", "route", "yes"), E("tau", "human", "no")],
    steps: [S(["msg"], "A message arrives at the helpline inbox."),
      S(["msg", "tfidf"], "(a) The classical baseline: TF-IDF features and logistic regression."),
      S(["msg", "nli", "bzs"], "(b), (c) Two zero-shot systems that need no labelled messages at all."),
      S(["msg", "blr", "ft"], "(d), (e) Two systems trained on the 522 training messages: embeddings + LR, and full fine-tuning."),
      S(["blr", "prob"], "Every system outputs a probability for each desk; we compare them on the same 182 held-out messages."),
      S(["prob", "tau"], "The best system's confidence is compared with a threshold τ chosen on training data."),
      S(["tau", "route"], "Confident messages go straight to the desk."),
      S(["tau", "human"], "Uncertain messages go to a person: the model sorts, people decide the hard cases.")],
  };

  // ------------------------------------------------------------------ A2 the deployment decision for CS1
  F.cs1_decision = {
    title: "Choosing a triage system and a threshold", w: 960, h: 320,
    nodes: [
      N("board", 90, 120, "Held-out scoreboard", "data", "Five systems, one template-held-out test set, macro-F1 and accuracy. Best: bge + LR (" + K(1, "bge_lr_f1") + "); then bge zero-shot (" + K(1, "bge_zs_f1") + "), fine-tuned DistilBERT (" + K(1, "ft_f1") + "), NLI (" + K(1, "nli_f1") + "), TF-IDF (" + K(1, "tfidf_f1") + ").", "5 systems", 140),
      N("oof", 265, 120, "Out-of-fold confidences", "process", "Cross-validate the chosen system on the training messages, holding out whole templates in each fold. These confidences are honest and do not touch the test set.", "5 folds of templates", 150),
      N("target", 445, 120, "Target accuracy?", "decision", "The helpline decides the target, not the analyst: here 90 % of automatically routed messages must reach the right desk.", "", 150, 74),
      N("tau", 625, 120, "Smallest τ that meets it", "process", "Scan τ from 0 upwards; keep the first value whose routed messages reach the target. Case 1: τ = " + K(1, "tau_best") + ".", "τ = " + K(1, "tau_best"), 150),
      N("test", 820, 120, "Check once on the test set", "output", "Coverage " + K(1, "cov_best") + " %, routed accuracy " + K(1, "acc_routed") + " % (no threshold: " + K(1, "acc_all") + " %).", K(1, "cov_best") + " % at " + K(1, "acc_routed") + " %", 150),
      N("monitor", 820, 255, "Re-check on real messages", "warn", "Synthetic data, few templates, English model: re-measure on real, Kannada-script messages before and after deployment.", "after deployment", 150),
    ],
    edges: [E("board", "oof"), E("oof", "target"), E("target", "tau"), E("tau", "test"), E("test", "monitor"), E("tau", "monitor", "", { dashed: true, via: [[625, 255]] })],
    steps: [S(["board"], "Pick the system with the best macro-F1 on unseen phrasing."),
      S(["board", "oof"], "Get honest confidences on the training messages by cross-validation over templates."),
      S(["oof", "target"], "Agree the accuracy target with the people who carry the risk."),
      S(["target", "tau"], "Choose the smallest threshold that reaches it, so as many messages as possible are routed."),
      S(["tau", "test"], "Look at the test set once: coverage and routed accuracy."),
      S(["test", "monitor"], "Re-check on real data after deployment; thresholds do not transfer exactly.")],
  };

  // ------------------------------------------------------------------ CS2 notebook pipeline
  F.cs2_mining = {
    title: "Literature mining: from 960 abstracts to a reading list", w: 980, h: 340,
    nodes: [
      N("abs", 80, 170, "960 abstracts", "data", "Real, CC-licensed OpenAlex records: title, year, DOI, journal, licence, abstract. 160 per search query; the query is <i>not</i> an expert label.", "OpenAlex · CC licences", 130),
      N("tfidf", 270, 60, "TF-IDF index", "process", "Each abstract becomes a sparse vector of word weights. Keyword search = sum of the weights of the query's words.", "keyword search", 140),
      N("emb", 270, 285, "bge embeddings", "model", "Each abstract (title + abstract, up to 512 tokens) becomes a 768-number unit vector. Saved as a 1.5 MB float16 matrix, reused in the browser and in Case 3.", "960 × 768", 140),
      N("search", 470, 170, "Search: words vs meaning", "decision", "For \"ragi for diabetic patients\" the two top-10 lists share " + K(2, "ov_ragi") + " paper(s); " + K(2, "nw_ragi") + " meaning hits contain none of the query words.", "", 150, 74),
      N("map", 470, 300, "2-D map (UMAP)", "process", "768 dimensions squeezed into 2 so that neighbours stay neighbours. Only closeness has meaning; the axes have no units.", "", 130),
      N("clus", 660, 170, "K-means clusters + labels", "process", "k = 8 groups of nearby vectors; each labelled by its most distinctive TF-IDF terms. Silhouette " + K(2, "sil") + ", agreement with the search topics ARI " + K(2, "ari") + ".", "k = 8", 150),
      N("trend", 660, 280, "Trends by period", "process", "Share of each period's abstracts per cluster. The disease-detection cluster grows from " + K(2, "dis_old") + " % (2010-19) to " + K(2, "dis_new") + " % (2025-26) of the sample.", "", 140),
      N("read", 870, 120, "Reading list with DOIs", "output", "Top 12 papers for the review questions, with year, licence and cluster label: the week-one decision.", "", 140),
      N("warn", 870, 260, "Read the limits", "warn", "Topic = search query; abstracts only; a sample of open-access papers; English model; labels and trends are hypotheses.", "", 140, 62),
    ],
    edges: [E("abs", "tfidf"), E("abs", "emb"), E("tfidf", "search"), E("emb", "search"), E("emb", "map"),
      E("search", "clus"), E("clus", "trend"), E("clus", "read"), E("trend", "warn"), E("read", "warn", "", { dashed: true })],
    steps: [S(["abs"], "960 openly licensed abstracts about six agricultural topics."),
      S(["abs", "tfidf"], "Index them by words (TF-IDF): transparent, exact, blind to synonyms."),
      S(["abs", "emb"], "Index them by meaning (bge embeddings): close vectors = similar content."),
      S(["tfidf", "emb", "search"], "Compare the two searches on three realistic queries; disagreements are where synonyms matter."),
      S(["emb", "map"], "Draw a 2-D map to see the whole literature at once."),
      S(["search", "clus", "trend"], "Cluster, label each cluster with distinctive words, and follow the clusters over time."),
      S(["clus", "read"], "Decision: a reading list with DOI links for the first week."),
      S(["trend", "read", "warn"], "And the honest caveats that travel with every list and chart.")],
  };

  // ------------------------------------------------------------------ A3 keyword vs meaning search
  F.cs2_search = {
    title: "Two ways to search: words or meaning", w: 960, h: 300,
    nodes: [
      N("q", 90, 150, "Query", "data", "\"ragi for diabetic patients\": a Kannada crop name plus a health condition.", "ragi for diabetic patients", 140),
      N("kw", 300, 70, "Match the words", "process", "TF-IDF: score = Σ over query words of their weight in the abstract. Rare words (ragi) weigh more than common ones (patients).", "TF-IDF", 140),
      N("sem", 300, 230, "Match the meaning", "model", "bge: the query becomes a vector; score = cosine similarity with every abstract vector. <i>ragi</i> lands near <i>finger millet</i>, <i>diabetic</i> near <i>glucose</i>.", "bge cosine", 140),
      N("kwres", 520, 70, "Exact but literal", "output", "Finds papers that contain <i>ragi</i> or <i>diabetic</i>, including an off-topic one on gluten-free food; misses papers that say <i>finger millet</i> and <i>diabetes</i>.", "", 150),
      N("semres", 520, 230, "Broad but fuzzy", "output", K(2, "nw_ragi") + " of its top 10 contain none of the query words, yet are on topic. Risk: confidently returns <i>something</i> even when nothing relevant exists.", "", 150),
      N("both", 740, 150, "Use both, then read", "decision", "Top-10 overlap: " + K(2, "ov_ragi") + " paper(s). A careful review runs both and reads the union; exact terms (pathogen names) still need keyword search.", "", 150, 74),
      N("list", 900, 150, "Reading list", "output", "Ranked, with DOIs, licences and cluster labels.", "", 100),
    ],
    edges: [E("q", "kw"), E("q", "sem"), E("kw", "kwres"), E("sem", "semres"), E("kwres", "both"), E("semres", "both"), E("both", "list")],
    steps: [S(["q"], "A researcher's query, in her own words."),
      S(["q", "kw", "kwres"], "Keyword search finds the words: precise about spelling, blind to synonyms."),
      S(["q", "sem", "semres"], "Meaning search finds related content even with different words, but never says 'nothing found'."),
      S(["kwres", "semres", "both"], "They disagree most where language varies: the union is safer than either."),
      S(["both", "list"], "The output is a reading list, to be read, not a conclusion.")],
  };

  // ------------------------------------------------------------------ CS3 notebook pipeline
  F.cs3_rag = {
    title: "Retrieval-augmented generation: ask the literature", w: 980, h: 360,
    nodes: [
      N("q", 80, 170, "Extension question", "data", "\"How can fall armyworm in maize be managed without relying only on chemical insecticides?\"", "from a farmer, via the desk", 130),
      N("embq", 250, 170, "Embed the question", "model", "bge-base with its search instruction: a 768-number unit vector.", "bge", 130),
      N("index", 250, 300, "Index: 960 abstract vectors", "data", "One chunk per abstract (median about 210 words, under bge's 512-token limit); vectors computed once in Case 2.", "960 × 768", 150),
      N("topk", 420, 170, "Top-4 sources + scores", "process", "Cosine similarity with every abstract; keep the 4 best with their scores. Best scores: " + K(3, "best_q1") + " and " + K(3, "best_q2") + " for the two in-scope questions.", "k = 4", 140),
      N("gate", 590, 170, "Best score ≥ 0.60 ?", "decision", "The refusal rule. The market-price question scored " + K(3, "best_q3") + ": refused before any text is generated.", "", 140, 74),
      N("refuse", 590, 310, "Refuse politely", "warn", "\"I cannot answer this from the research literature\" and pass the question to a desk or an expert.", "", 140),
      N("prompt", 760, 60, "Grounded prompt", "process", "System + user message via the chat template: numbered sources (title, year, first 120 words), the question, and rules: only these facts, 2-4 sentences, a [n] after each.", "numbered sources", 140),
      N("llm", 760, 170, "Qwen2.5-0.5B (greedy)", "ai", "A 0.5-billion-parameter open instruction model on the CPU; greedy decoding so the saved answer is reproducible. Swap LLM_NAME for a larger model on a GPU.", "", 140),
      N("check", 760, 290, "Faithfulness screen", "process", "Per sentence: valid citation? share of its content words found in the cited source? Flags: no citation, missing source, weak support.", "", 140),
      N("out", 920, 170, "Draft + DOIs → person", "output", "Answer with [n] citations and the DOI list, plus flags; a specialist signs off before it reaches a farmer. Optional Kannada translation (NLLB) checked by a Kannada speaker.", "", 110, 80),
    ],
    edges: [E("q", "embq"), E("index", "topk", "", { via: [[420, 300]] }), E("embq", "topk"), E("topk", "gate"), E("gate", "refuse", "no"),
      E("gate", "prompt", "yes", { via: [[590, 60]] }), E("prompt", "llm"), E("llm", "check"), E("check", "out", "", { via: [[920, 290]] })],
    steps: [S(["q"], "An extension question arrives."),
      S(["q", "embq"], "It is embedded with the same model as the abstracts."),
      S(["embq", "index", "topk"], "Cosine similarity ranks all 960 abstracts; the top 4 become numbered sources."),
      S(["topk", "gate"], "If even the best source is weak, stop here."),
      S(["gate", "refuse"], "Out of scope (a market price today): refuse instead of inventing an answer."),
      S(["gate", "prompt"], "In scope: build a prompt that contains only the sources and strict citation rules."),
      S(["prompt", "llm"], "A small open model writes the draft, greedily, citing [n]."),
      S(["llm", "check"], "An automatic screen checks every sentence against the source it cites."),
      S(["check", "out"], "A person reads the draft, the sources and the flags before anything reaches a farmer.")],
  };

  // ------------------------------------------------------------------ A4 guards around a generator
  F.cs3_guard = {
    title: "Three guards around a generator", w: 960, h: 290,
    nodes: [
      N("q", 90, 145, "Question", "data", "Any farmer or extension question, in or out of the scope of the collection.", "", 120),
      N("g1", 290, 145, "Guard 1: retrieval score", "decision", "Refuse when the best source scores below a threshold (0.60 here). Protects against answering from unrelated papers.", "", 160, 74),
      N("g2", 500, 145, "Guard 2: sources in the prompt", "process", "Only the retrieved, numbered sources are allowed as evidence; each sentence must cite [n]. Reduces, but does not remove, invention.", "", 160),
      N("g3", 710, 145, "Guard 3: faithfulness screen", "process", "Automatic per-sentence check: valid citation and word support. In Case 3 it flagged " + K(3, "rag_nocite") + " uncited sentence(s) and " + K(3, "rag_badcite") + " citation(s) of a source that does not exist.", "", 160),
      N("person", 890, 145, "Specialist sign-off", "output", "Doses, chemicals, health and money always need a named person.", "", 120),
      N("nogen", 290, 255, "Refusal", "warn", "Out-of-scope: no text generated.", "", 120, 44),
    ],
    edges: [E("q", "g1"), E("g1", "g2", "pass"), E("g1", "nogen", "fail"), E("g2", "g3"), E("g3", "person")],
    steps: [S(["q", "g1"], "First guard: is there anything relevant to answer from?"),
      S(["g1", "nogen"], "If not, refuse: the most honest answer."),
      S(["g1", "g2"], "Second guard: the model may use only the retrieved sources and must cite them."),
      S(["g2", "g3"], "Third guard: check each sentence against its cited source."),
      S(["g3", "person"], "And a person signs off: the guards make review faster, not unnecessary.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
