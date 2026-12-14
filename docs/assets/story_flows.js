/* Story page: interactive flowcharts (the whole journey, the RAG pipeline, pretrain -> fine-tune -> align). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const F = {};

  F.story_journey = {
    title: "The journey of one sentence through a Transformer", w: 980, h: 400,
    nodes: [
      N("msg", 95, 70, "The farmer's sentence", "data", "Plain text: <i>my ragi leaves show brown spots after rain. what should i spray?</i> A computer sees only characters.", "plain text", 160),
      N("tok", 290, 70, "1 · Tokens", "process", "WordPiece cuts the text into pieces from a fixed list of 30,522 (ragi becomes <i>rag</i> + <i>##i</i>) and adds [CLS] and [SEP]. Each piece has an ID number.", "WordPiece → IDs"),
      N("emb", 480, 70, "2 · Embeddings", "process", "Each ID picks one row of a 30,522 × 768 table: every token becomes a list of 768 numbers.", "lookup E[id]"),
      N("pos", 670, 70, "3 · + positions", "process", "A position vector is added so that the model knows the order of the words (learned in BERT/DistilBERT, rotary in most modern LLMs).", "word + position"),
      N("att", 670, 200, "4–5 · Self-attention", "model", "Every token asks a question (query), compares it with every other token's label (key) and takes a weighted mix of their contents (values). Weights in each row sum to 1.", "softmax(QKᵀ/√d)V", 170),
      N("ffn", 480, 200, "6 · Feed-forward + residual + LayerNorm", "model", "Twelve heads are combined, the input is added back (residual), normalised, and each token passes through a small two-layer network (768 → 3072 → 768).", "≈ 12d² weights per layer", 190, 62),
      N("stack", 290, 200, "7 · Repeat ×6 layers", "model", "The block is stacked six times in DistilBERT (12 in BERT-base, dozens in large LLMs). Each layer mixes more context into every token's vector.", "contextual vectors"),
      N("fam", 95, 200, "8 · Which family?", "decision", "The same stack of vectors feeds different heads: an encoder fills blanks or classifies, a pooled vector is used for search, a decoder predicts the next token.", "", 150, 84),
      N("enc", 95, 335, "Fill the blank / classify", "output", "Encoder (BERT family): predict a masked word, or put a classifier on the [CLS] vector (disease? pest? market?).", "encoder"),
      N("srch", 290, 335, "Search by meaning", "output", "Embedding model (here bge-base): one vector per text, compared by cosine similarity to find similar messages or papers.", "sentence vector"),
      N("dec", 480, 335, "Next word → answer", "output", "Decoder (GPT family): a probability for every token in the vocabulary; temperature and top-p control how the next token is picked.", "decoder"),
      N("train", 670, 335, "9 · How it learned", "ai", "Pretraining on large text (masked word or next token), then fine-tuning, instruction tuning and preference alignment.", "loss = −log p(correct)"),
      N("lim", 880, 335, "10 · Verify", "warn", "Fluent is not the same as correct. Advice must be checked by an expert before it reaches a farmer.", "limits", 150),
    ],
    edges: [E("msg", "tok"), E("tok", "emb"), E("emb", "pos"), E("pos", "att"), E("att", "ffn"), E("ffn", "stack"),
      E("stack", "att", "×6", { dashed: true, via: [[480, 140], [670, 140]] }), E("stack", "fam"), E("fam", "enc"), E("fam", "srch", "", { via: [[290, 270]] }),
      E("fam", "dec", "", { via: [[480, 270]] }), E("dec", "lim"), E("train", "lim", "", { dashed: true })],
    steps: [S(["msg"], "A farmer's message arrives as plain text. The computer has to turn it into numbers before it can do anything."),
      S(["msg", "tok"], "<b>Station 1.</b> The text is cut into tokens from a fixed vocabulary, and each token gets an ID."),
      S(["tok", "emb"], "<b>Station 2.</b> Each ID picks a row of the embedding table: a list of 768 numbers per token."),
      S(["emb", "pos"], "<b>Station 3.</b> A position vector is added, so word order is not lost."),
      S(["pos", "att"], "<b>Stations 4–5.</b> Self-attention: each token gathers information from every other token, weighted by how well its query matches their keys."),
      S(["att", "ffn"], "<b>Station 6.</b> Twelve heads are combined, the input is added back, and a feed-forward network processes each token."),
      S(["ffn", "stack", "att"], "<b>Station 7.</b> The block repeats six times. The output is one context-aware vector per token."),
      S(["stack", "fam", "enc", "srch", "dec"], "<b>Station 8.</b> Three families use those vectors: fill the blank or classify, search by meaning, or predict the next word."),
      S(["train", "stack"], "<b>Station 9.</b> All the weights were learned by predicting hidden or next words in large amounts of text, then tuned."),
      S(["dec", "lim"], "<b>Station 10.</b> Whatever the model writes must be verified before it becomes advice to a farmer.")],
  };

  F.story_rag = {
    title: "Retrieval-augmented generation (RAG): answer from your own library", w: 980, h: 390,
    nodes: [
      N("docs", 95, 70, "Your library", "data", "Extension bulletins, package-of-practices, research abstracts, past answers by experts. The model can only quote what is in here.", "bulletins · papers"),
      N("chunk", 290, 70, "Chunk", "process", "Split long documents into passages of a few hundred tokens so that each passage is about one thing.", "passages"),
      N("embd", 480, 70, "Embed", "model", "An embedding model (for example bge-base) turns every passage into one vector.", "1 vector per passage"),
      N("index", 680, 70, "Index", "data", "Store the vectors in a searchable index (a NumPy array for small libraries; FAISS or a vector database for large ones).", "vector store"),
      N("q", 95, 220, "Farmer's question", "data", "<i>My ragi leaves show brown spots after rain. What should I spray?</i>", "query", 160),
      N("qe", 290, 220, "Embed the question", "model", "The same embedding model turns the question into a vector.", "same model"),
      N("ret", 480, 220, "Retrieve top-k", "process", "Find the k passages with the highest cosine similarity to the question.", "cosine similarity"),
      N("chk", 680, 220, "Relevant enough?", "decision", "If the best passages are not about the question (low similarity, wrong topic), the honest answer is 'I don't know: ask an expert'.", "", 160, 80),
      N("aug", 880, 220, "Augment the prompt", "process", "Put the retrieved passages into the prompt with an instruction: answer only from these sources and cite them.", "question + sources", 150),
      N("gen", 880, 335, "Generate", "ai", "The language model writes the answer conditioned on the retrieved passages.", "LLM", 150),
      N("ans", 680, 335, "Answer with sources", "output", "The answer, with the passages it used, goes to an extension expert for checking before it reaches the farmer.", "cite + verify", 170),
      N("idk", 480, 335, "Say 'not sure'", "warn", "RAG reduces hallucination but does not remove it: the generator is only as reliable as the retrieved context.", "escalate to expert"),
    ],
    edges: [E("docs", "chunk"), E("chunk", "embd"), E("embd", "index"), E("q", "qe"), E("qe", "ret"), E("index", "ret", "search", { via: [[680, 140], [480, 140]] }),
      E("ret", "chk"), E("chk", "aug", "yes"), E("chk", "idk", "no", { via: [[600, 300], [480, 300]] }), E("aug", "gen"), E("gen", "ans")],
    steps: [S(["docs"], "Start with a trusted library. Retrieval can only find what is in it."),
      S(["docs", "chunk", "embd", "index"], "Prepare the library once: chunk, embed and index every passage."),
      S(["q", "qe"], "When a question arrives, embed it with the same model."),
      S(["qe", "ret", "index"], "Retrieve the passages whose vectors are closest to the question's vector."),
      S(["ret", "chk"], "Check: are the retrieved passages really about the question?"),
      S(["chk", "idk"], "If not, say so and pass the question to an expert, rather than letting the model guess."),
      S(["chk", "aug", "gen"], "If yes, give the passages to the language model and ask it to answer from them only."),
      S(["gen", "ans"], "The answer goes out with its sources, and an expert verifies it.")],
  };

  F.story_train = {
    title: "How a language model is made: pretrain → fine-tune → align", w: 980, h: 360,
    nodes: [
      N("raw", 95, 80, "Large text corpus", "data", "Books, web pages, papers, code. Mostly English; Indian languages are a small share, which is one reason for weaker Kannada support.", "billions of tokens", 160),
      N("pre", 290, 80, "Pretraining", "model", "Self-supervised: predict a masked word (BERT) or the next token (GPT). No labels are needed; loss = −log p(correct token).", "masked word / next token"),
      N("base", 480, 80, "Base model", "output", "Knows a lot about language, but simply continues text. It does not follow instructions.", "continues text"),
      N("ft", 480, 220, "Fine-tune for one task", "process", "Add a small head and train on labelled examples, for example farmer messages labelled disease / pest / market.", "e.g. classifier"),
      N("sft", 680, 80, "Instruction tuning (SFT)", "process", "Supervised fine-tuning on example instructions with good answers written by people.", "demonstrations", 170),
      N("rm", 880, 80, "Reward model", "ai", "People rank several answers; a reward model learns to predict which answer people prefer.", "learned preferences", 150),
      N("po", 880, 220, "Policy optimisation", "process", "The model is tuned to get higher reward (PPO in InstructGPT), or directly from preference pairs without a reward model (DPO).", "PPO or DPO", 150),
      N("chat", 680, 220, "Chat model", "output", "Follows instructions and converses. Still predicts tokens: it can be fluent and wrong.", "instruction-following", 170),
      N("eval", 680, 320, "Evaluate and verify", "warn", "Test on held-out data that the model has never seen (macro-F1 for classifiers; expert review for answers).", "held-out test", 170),
    ],
    edges: [E("raw", "pre"), E("pre", "base"), E("base", "ft"), E("base", "sft"), E("sft", "rm"), E("rm", "po"), E("po", "chat"), E("ft", "eval"), E("chat", "eval")],
    steps: [S(["raw", "pre"], "Pretraining: the model reads huge amounts of text and learns to predict hidden or next words."),
      S(["pre", "base"], "The result is a base model: good at continuing text, not at following instructions."),
      S(["base", "ft"], "Path 1: fine-tune it on labelled examples for one task (this is how a BERT classifier is made)."),
      S(["base", "sft"], "Path 2: instruction tuning on demonstrations written by people."),
      S(["sft", "rm", "po"], "Alignment: people rank answers, a reward model learns those preferences, and the model is optimised (PPO), or DPO learns from the preference pairs directly."),
      S(["po", "chat"], "The result is a chat model that follows instructions."),
      S(["ft", "chat", "eval"], "Either way, test on unseen data and have experts verify the answers.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
