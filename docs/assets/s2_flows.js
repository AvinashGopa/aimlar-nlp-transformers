/* Session 2 · Transformers: interactive flowcharts (theory Part A and the notebook).
   Numbers come from the executed notebook (window.S2_RESULTS, written into the page by scripts/s2_page.py). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const K = name => { const r = (window.S2_RESULTS || {}).k1 || {}; return name in r ? r[name] : "…"; };
  const F = {};

  // ------------------------------------------------------------------ A1 bottleneck -> attention
  F.rnn_attention = {
    title: "From a one-vector bottleneck to attention", w: 960, h: 330,
    nodes: [
      N("words", 85, 80, "Farmer's sentence", "data", "The source sentence, for example an English advisory to be translated into Kannada, one word (token) at a time.", "rain delayed paddy sowing …", 140),
      N("rnn", 270, 80, "RNN reads word by word", "process", "A recurrent network updates one hidden state h<sub>t</sub> = f(h<sub>t−1</sub>, x<sub>t</sub>) per word. Step t must wait for step t − 1, so training cannot run in parallel over the words.", "h₁ → h₂ → … → hₙ", 160),
      N("last", 460, 80, "One fixed vector", "warn", "In the encoder-decoder of Sutskever et al. (2014) the whole sentence is squeezed into the last state: one vector of fixed size, whether the sentence has 5 words or 50.", "the bottleneck", 150),
      N("dec", 650, 80, "Decoder writes", "model", "The decoder starts from that single vector and writes the output word by word. Everything it knows about the source must pass through the bottleneck.", "word by word", 140),
      N("lost", 855, 80, "Long sentences suffer", "warn", "Details from early words fade, and gradients flowing back through many steps shrink (vanishing gradients get worse with longer sequences). Quality drops on long sentences.", "early words fade", 150),
      N("keep", 270, 245, "Keep every state", "data", "Attention (Bahdanau, Cho &amp; Bengio 2015) keeps all encoder states h<sub>1</sub> … h<sub>n</sub> instead of only the last one.", "h₁ … hₙ all kept", 160),
      N("score", 460, 245, "Score each state", "process", "For every output word, the decoder's current state is compared with every kept state: one relevance score per source word.", "relevance of each word", 150),
      N("soft", 650, 245, "Softmax → weights α", "process", "The scores become weights α<sub>1</sub> … α<sub>n</sub> that are positive and add up to 1: a soft choice of where to look.", "Σ α = 1", 140),
      N("ctx", 855, 245, "A fresh context per word", "output", "Context c = Σ α<sub>j</sub> h<sub>j</sub>, recomputed for every output word. No single bottleneck: the decoder can reach any source word directly. The Transformer (2017) kept attention and dropped the recurrence altogether.", "c = Σ αⱼ hⱼ", 150),
    ],
    edges: [E("words", "rnn"), E("rnn", "last"), E("last", "dec"), E("dec", "lost", "", { dashed: true }),
      E("rnn", "keep", "attention keeps all"), E("keep", "score"), E("dec", "score", "query", { dashed: true }), E("score", "soft"), E("soft", "ctx")],
    steps: [S(["words", "rnn"], "An RNN reads the sentence one word at a time; each step waits for the previous one."),
      S(["rnn", "last"], "The classic encoder-decoder squeezes the whole sentence into the <b>last state</b>: one vector of fixed size."),
      S(["last", "dec"], "The decoder must write the whole output from that single vector."),
      S(["dec", "lost"], "Long sentences lose detail, and gradients vanish over many steps."),
      S(["rnn", "keep"], "Attention keeps <b>every</b> encoder state, not just the last."),
      S(["dec", "keep", "score"], "For each output word the decoder scores every kept state for relevance."),
      S(["score", "soft"], "A softmax turns the scores into weights that add up to 1."),
      S(["soft", "ctx"], "The weighted sum gives a fresh context for every output word: the bottleneck is gone.")],
  };

  // ------------------------------------------------------------------ A2 tokenisation
  F.tokenization = {
    title: "From a typed sentence to token IDs", w: 960, h: 320,
    nodes: [
      N("text", 85, 90, "Typed text", "data", "What the farmer or the researcher typed, in any script: “Rain delayed paddy sowing in Mandya.”", "any language, any script", 140),
      N("norm", 260, 90, "Normalise", "process", "Unicode normalisation (NFC/NFKC); an <i>uncased</i> model also lower-cases and strips accent marks, which can damage Indic vowel signs.", "Unicode, lower-case", 140),
      N("split", 430, 90, "Pre-split", "process", "Cut at spaces and punctuation (WordPiece, BPE). SentencePiece skips this and treats the space as a character (▁).", "spaces, punctuation", 130),
      N("inv", 610, 90, "Whole word in the vocabulary?", "decision", "The vocabulary is fixed when the model is trained: 30,522 entries for DistilBERT, about 256,000 for NLLB-200.", "", 190, 84),
      N("id", 820, 90, "Token ID", "output", "Known words map straight to their row number in the vocabulary.", "rain → 4542", 140),
      N("pieces", 610, 245, "Split into known pieces", "process", "Longest-match pieces: sowing → so + ##wing; ragi → rag + ##i. Pieces are learnt from character-pair frequencies (BPE) or likelihood (WordPiece, unigram).", "so + ##wing", 170),
      N("unk", 400, 245, "[UNK]", "warn", `No piece fits, for example a script absent from the vocabulary. DistilBERT turns the Kannada test sentence into ${K("kn_bert")} tokens, ${K("kn_unk")} of them [UNK]; NLLB needs ${K("kn_nllb")} real pieces.`, "information lost", 140),
      N("special", 820, 245, "Add special tokens", "process", "BERT-style models wrap the IDs in [CLS] … [SEP] and add [PAD] to equal lengths (with an attention mask that ignores the padding).", "[CLS] … [SEP], [PAD]", 150),
    ],
    edges: [E("text", "norm"), E("norm", "split"), E("split", "inv"), E("inv", "id", "yes"), E("inv", "pieces", "no"),
      E("pieces", "id", "pieces found", { via: [[730, 170]] }), E("pieces", "unk", "nothing fits"), E("id", "special")],
    steps: [S(["text"], "The model never sees letters or words, only numbers. First the raw text arrives."),
      S(["text", "norm"], "Normalise: Unicode form, and for uncased models lower-case and accent stripping."),
      S(["norm", "split"], "Cut at spaces and punctuation (SentencePiece keeps the space as a symbol instead)."),
      S(["split", "inv"], "Look each word up in the fixed vocabulary."),
      S(["inv", "id"], "Common words map straight to one ID."),
      S(["inv", "pieces", "id"], "Rare words are cut into known subword pieces, each with its own ID: no word is ever out of vocabulary…"),
      S(["pieces", "unk"], "…unless the script itself is unknown: then the token becomes [UNK] and the meaning is lost."),
      S(["id", "special"], "Finally the special tokens are added and the ID list goes to the embedding table.")],
  };

  // ------------------------------------------------------------------ A4 self-attention
  F.self_attention = {
    title: "Self-attention: Q, K, V → scores → softmax → weighted values", w: 960, h: 330,
    nodes: [
      N("x", 80, 165, "X (n × d)", "data", "One row per token: embedding + position. n tokens, d numbers each (d = 768 in DistilBERT; d = 4 in our toy example).", "rows = tokens", 120),
      N("q", 250, 65, "Q = X W_Q", "process", "Queries: what each token is looking for. W<sub>Q</sub> is learnt (d × d<sub>k</sub>).", "n × d_k", 140),
      N("k", 250, 165, "K = X W_K", "process", "Keys: the label each token shows to the others.", "n × d_k", 140),
      N("v", 250, 265, "V = X W_V", "process", "Values: the content each token passes on when it is attended to.", "n × d_v", 140),
      N("s", 430, 115, "Scores Q Kᵀ", "process", "Dot product of every query with every key: an n × n table, row = the token asking, column = the token looked at.", "n × n", 140),
      N("scale", 600, 115, "÷ √d_k", "process", `If q and k have unit-variance entries, Var(q·k) = d<sub>k</sub>; dividing by √d<sub>k</sub> brings it back to 1 so the softmax does not saturate. Notebook: at d<sub>k</sub> = 256 the variance was ${K("var256")}.`, "keeps variance ≈ 1", 130),
      N("mask", 600, 245, "Mask (optional)", "warn", "Causal mask: −∞ above the diagonal (no peeking at later tokens). Padding mask: −∞ for [PAD] columns. exp(−∞) = 0.", "−∞ where not allowed", 140),
      N("sm", 770, 115, "Softmax per row", "process", "Each row of scores becomes positive weights that add up to 1: A = softmax(QKᵀ/√d<sub>k</sub>).", "rows sum to 1", 140),
      N("z", 880, 245, "Z = A V", "output", "Each output row is the weighted average of the value rows: a new, context-aware vector per token, same shape as the input (n × d<sub>v</sub>).", "n × d_v", 120),
    ],
    edges: [E("x", "q"), E("x", "k"), E("x", "v"), E("q", "s"), E("k", "s"), E("s", "scale"), E("scale", "mask", "", { dashed: true }),
      E("mask", "sm", "", { dashed: true }), E("scale", "sm"), E("sm", "z"), E("v", "z", "", { via: [[430, 300], [800, 300]] })],
    steps: [S(["x"], "Start from X: one row of d numbers per token."),
      S(["x", "q", "k", "v"], "Three learnt matrices turn every row into a query, a key and a value."),
      S(["q", "k", "s"], "Compare every query with every key by a dot product: an n × n score table."),
      S(["s", "scale"], "Divide by √d<sub>k</sub> so the scores keep unit variance whatever the head size."),
      S(["scale", "mask"], "Where a token may not look (future words, padding), set the score to −∞."),
      S(["scale", "mask", "sm"], "Softmax along each row: weights that are positive and add up to 1."),
      S(["sm", "v", "z"], "Multiply by V: each token's output is a weighted average of all value rows.")],
  };
  F.self_attention_nb = Object.assign({}, F.self_attention, { title: "Self-attention in six steps (sections 1-4 follow it)" });

  // ------------------------------------------------------------------ A5 multi-head
  F.multihead = {
    title: "Multi-head attention: split, attend in parallel, concatenate, mix", w: 960, h: 320,
    nodes: [
      N("x", 80, 160, "X (n × d)", "data", "The same input rows as for one head.", "d = 768", 110),
      N("proj", 230, 160, "Q, K, V (n × d)", "process", "One big projection each, d × d. Their columns are then cut into h slices.", "full width d", 140),
      N("h1", 420, 60, "Head 1 (d/h columns)", "model", "Attention on its own slice of d<sub>k</sub> = d/h columns (64 in DistilBERT: 768 / 12). In the notebook's DistilBERT, one head of layer 1 mostly looks at the previous token.", "e.g. previous word", 160),
      N("h2", 420, 160, "Head 2", "model", "Another slice, another pattern, for example linking a verb to its subject.", "e.g. who did it", 160),
      N("hh", 420, 260, "Head h", "model", "DistilBERT has h = 12 heads in each of its 6 layers. Splitting adds no parameters: the d columns are only cut into slices.", "h = 12 in DistilBERT", 160),
      N("cat", 610, 160, "Concat (n × d)", "process", "Glue the h outputs side by side: back to n × d.", "h × d/h = d", 130),
      N("wo", 765, 160, "× W_O", "process", "One more learnt d × d matrix mixes the heads. Total for the block: 4d² + 4d parameters (1,050,624 at d = 512; 2,362,368 at d = 768).", "4d² + 4d in all", 120),
      N("out", 900, 160, "Output (n × d)", "output", "Same shape as the input, so blocks can be stacked and added to the residual stream.", "", 100),
    ],
    edges: [E("x", "proj"), E("proj", "h1", "split"), E("proj", "h2"), E("proj", "hh"), E("h1", "cat"), E("h2", "cat"), E("hh", "cat"), E("cat", "wo"), E("wo", "out")],
    steps: [S(["x", "proj"], "Project X to Q, K and V at full width d."),
      S(["proj", "h1", "h2", "hh"], "Cut the columns into h slices of d/h: each head attends on its own slice, in parallel."),
      S(["h1", "h2", "hh"], "Each head can learn a different pattern: the previous word, the subject of a verb, a repeated name…"),
      S(["h1", "h2", "hh", "cat"], "Concatenate the head outputs: n × d again."),
      S(["cat", "wo", "out"], "Mix them with W<sub>O</sub>. Output shape = input shape, about 4d² parameters for the whole block.")],
  };

  // ------------------------------------------------------------------ A6 encoder block
  F.encoder_block = {
    title: "One Transformer encoder block (post-norm, as in BERT and DistilBERT)", w: 960, h: 340,
    nodes: [
      N("tok", 80, 90, "Token IDs", "data", "Output of the tokenizer: [CLS] rain delayed paddy so ##wing … [SEP].", "from the tokenizer", 120),
      N("emb", 80, 250, "Embedding + position", "process", "Look up one row of the embedding table per ID (30,522 × 768 in DistilBERT) and add a position vector (learnt in BERT; sinusoidal in the 2017 paper).", "x = E[id] + P[pos]", 140),
      N("mha", 270, 250, "Multi-head self-attention", "model", "Every token gathers information from every other token (section A4-A5). About 4d² parameters.", "4d² params", 160),
      N("an1", 450, 250, "Add & LayerNorm", "process", "Residual: add the block's input to its output (He et al. 2016), then LayerNorm (Ba et al. 2016) rescales each token vector to mean 0, variance 1 (with a learnt scale and shift).", "LN(x + Attn(x))", 140),
      N("ffn", 630, 250, "Feed-forward", "model", "The same small network for every token: d → d<sub>ff</sub> = 4d → d with a GELU in between. About 8d² parameters, two thirds of the layer.", "d → 4d → d, 8d²", 140),
      N("an2", 800, 250, "Add & LayerNorm", "process", "A second residual + LayerNorm. Pre-norm models (GPT-2 and most modern LLMs) instead compute x + Sublayer(LN(x)), which trains more stably in deep stacks.", "LN(x + FFN(x))", 140),
      N("rep", 700, 90, "Repeat N times", "decision", `Stack N identical blocks, each with its own weights: 6 in DistilBERT, 12 in BERT-base. Each block has about 12d² parameters: ${K("db_layer_real")} per DistilBERT layer.`, "", 170, 80),
      N("out", 880, 90, "Contextual vectors", "output", "One vector per token that now depends on the whole sentence. Pool them ([CLS] or the mean) for classification or search.", "n × d", 140),
    ],
    edges: [E("tok", "emb"), E("emb", "mha"), E("mha", "an1"), E("emb", "an1", "residual", { dashed: true, via: [[270, 320], [450, 320]] }),
      E("an1", "ffn"), E("ffn", "an2"), E("an1", "an2", "residual", { dashed: true, via: [[450, 175], [800, 175]] }),
      E("an2", "rep"), E("rep", "out", "after N"), E("rep", "mha", "next block", { dashed: true, via: [[270, 90]] })],
    steps: [S(["tok", "emb"], "Token IDs are looked up in the embedding table; a position vector is added."),
      S(["emb", "mha"], "Multi-head self-attention lets every token read every other token."),
      S(["emb", "mha", "an1"], "Add the input back (residual connection) and normalise (LayerNorm)."),
      S(["an1", "ffn"], "A feed-forward network processes each token on its own: d → 4d → d."),
      S(["an1", "ffn", "an2"], "Again residual + LayerNorm. (Modern pre-norm models normalise before each sublayer instead.)"),
      S(["an2", "rep"], "The block's output has the same shape as its input, so blocks stack: N = 6 in DistilBERT."),
      S(["rep", "out"], "After the last block: one contextual vector per token, ready for a task head.")],
  };

  // ------------------------------------------------------------------ A7 three families
  F.families = {
    title: "Three families of Transformers, their training objectives and typical uses", w: 960, h: 350,
    nodes: [
      N("text", 80, 175, "Text in", "data", "A farmer query, an abstract, an advisory to translate.", "", 110),
      N("tok", 220, 175, "Tokenizer", "process", "Subword pieces → IDs (section A2). Each model comes with its own tokenizer; never mix them.", "", 120),
      N("enc", 410, 60, "Encoder only", "model", "BERT, RoBERTa, DistilBERT, MuRIL, IndicBERT. Full (two-way) attention. Pretrained by <b>masked language modelling</b>: hide 15 % of tokens, predict them.", "BERT · MLM", 170),
      N("dec", 410, 175, "Decoder only", "model", "GPT-2, Llama, Qwen, Gemma, Mistral, DeepSeek. Causal attention. Pretrained on <b>next-token prediction</b>.", "GPT · next token", 170),
      N("ed", 410, 290, "Encoder-decoder", "model", "T5, BART, NLLB-200, IndicTrans2 (and Whisper for speech). The encoder reads the source; the decoder writes the target with causal self-attention plus <b>cross-attention</b> to the encoder.", "T5 / NLLB · seq-to-seq", 170),
      N("enc_out", 640, 60, "One vector per token", "process", "Pool [CLS] or the mean of the token vectors for a sentence; keep token vectors for tagging.", "[CLS] / mean / per token", 160),
      N("dec_out", 640, 175, "Next-token loop", "process", "Writes one token at a time, feeding each output back in (A8).", "", 160),
      N("ed_out", 640, 290, "Target sequence", "process", "Source → target pairs: translation, summarisation, question → answer.", "", 160),
      N("use1", 865, 60, "Classify, tag, search", "output", "Query routing (pest / fertiliser / scheme), named entities (crop, pest, dose), semantic search of abstracts.", "", 150),
      N("use2", 865, 175, "Write, chat, answer", "output", "Draft replies, summaries, extraction to JSON, chat assistants (with retrieval for facts).", "", 150),
      N("use3", 865, 290, "Translate, summarise", "output", "English advisories into Kannada or Hindi; long reports into short ones.", "", 150),
    ],
    edges: [E("text", "tok"), E("tok", "enc"), E("tok", "dec"), E("tok", "ed"), E("enc", "enc_out"), E("dec", "dec_out"), E("ed", "ed_out"),
      E("enc_out", "use1"), E("dec_out", "use2"), E("ed_out", "use3")],
    steps: [S(["text", "tok"], "Every family starts the same way: text → tokens → embeddings."),
      S(["tok", "enc", "enc_out"], "<b>Encoders</b> see the whole sentence in both directions and give one vector per token."),
      S(["enc_out", "use1"], "Best for understanding: classify queries, tag entities, embed texts for search."),
      S(["tok", "dec", "dec_out"], "<b>Decoders</b> see only the past and are trained to predict the next token."),
      S(["dec_out", "use2"], "Best for writing: replies, summaries, chat; any task phrased as text in, text out."),
      S(["tok", "ed", "ed_out"], "<b>Encoder-decoders</b> read a source and write a target, linked by cross-attention."),
      S(["ed_out", "use3"], "Best for translation and other source → target tasks.")],
  };

  // ------------------------------------------------------------------ A8 generation loop
  F.generation_loop = {
    title: "How a decoder writes: the generation loop", w: 960, h: 330,
    nodes: [
      N("prompt", 80, 80, "Prompt", "data", "“The farmer checked the weather forecast and decided to”", "text so far", 120),
      N("ids", 230, 80, "Tokens", "process", "Tokenise the text so far.", "IDs", 110),
      N("stack", 400, 80, "Decoder stack", "model", "N blocks with <b>causal</b> self-attention: each position sees only itself and earlier positions. Earlier keys and values are cached, so each new step is cheap.", "causal mask, KV cache", 160),
      N("logits", 590, 80, "Logits (last position)", "process", "One score per vocabulary entry (50,257 for GPT-2) for the next token.", "|V| scores", 150),
      N("soft", 780, 80, "Softmax with temperature T", "process", "p<sub>i</sub> = exp(z<sub>i</sub>/T) / Σ exp(z<sub>j</sub>/T). T &lt; 1 sharpens, T &gt; 1 flattens.", "p = softmax(z / T)", 160),
      N("choose", 780, 235, "Choose a token", "decision", `Greedy (most probable), beam search (keep the B best partial sequences), or sample from top-k / top-p (nucleus). Notebook: distilgpt2's most likely next token had only ${K("next_top_p")}.`, "", 170, 80),
      N("append", 560, 235, "Append it", "process", "The chosen token is added to the text and becomes part of the next input.", "", 120),
      N("stop", 380, 235, "End token or length limit?", "decision", "Stop at the end-of-sequence token or a maximum number of new tokens.", "", 170, 80),
      N("out", 150, 235, "Generated text", "output", "Fluent is not the same as true: the model predicts likely text, it does not look up facts.", "check before use", 140),
    ],
    edges: [E("prompt", "ids"), E("ids", "stack"), E("stack", "logits"), E("logits", "soft"), E("soft", "choose"), E("choose", "append"),
      E("append", "stop"), E("stop", "out", "yes"), E("stop", "stack", "no: loop", { dashed: true })],
    steps: [S(["prompt", "ids"], "Start with the prompt, tokenised."),
      S(["ids", "stack"], "The decoder stack reads all tokens with a causal mask."),
      S(["stack", "logits"], "Only the last position's output is needed: one score per vocabulary entry."),
      S(["logits", "soft"], "Softmax with a temperature turns the scores into probabilities."),
      S(["soft", "choose"], "Pick the next token: greedy, beam, or sampling with top-k / top-p."),
      S(["choose", "append"], "Append it to the text."),
      S(["append", "stop", "stack"], "Not finished? Go round again: one forward pass per new token."),
      S(["stop", "out"], "Stop at the end token or the length limit. The text is fluent; whether it is true must be checked.")],
  };

  // ------------------------------------------------------------------ A9 adaptation
  F.adaptation = {
    title: "From a pretrained model to an agricultural tool", w: 960, h: 360,
    nodes: [
      N("pre", 85, 180, "Pretraining", "model", "Billions of tokens of general text; masked-word (BERT) or next-token (GPT) objective. Expensive; done once by the model's makers.", "general text", 130),
      N("base", 245, 180, "Base model", "data", "Knows language and many facts, follows no instructions, knows little agronomy.", "", 120),
      N("have", 420, 180, "What do you have?", "decision", "Labelled examples? Instruction data and human preferences? Only documents? Or nothing but a good prompt?", "", 160, 80),
      N("ft", 620, 55, "Fine-tune", "process", "Continue training on labelled task data. <b>Full</b>: update all weights. <b>LoRA / PEFT</b>: freeze them and train small low-rank adapters (often well under 1 % of the parameters).", "full or LoRA", 140),
      N("sft", 620, 145, "Instruction tuning (SFT)", "process", "Supervised fine-tuning on (instruction, good answer) pairs: the model learns to follow requests.", "", 150),
      N("pref", 800, 145, "RLHF or DPO", "process", "RLHF: train a reward model on human rankings of answers, then optimise the model against it with PPO (InstructGPT). DPO learns directly from preference pairs, without a separate reward model.", "SFT → reward → PPO", 140),
      N("prompt", 620, 245, "Prompting", "process", "No training: zero-shot (instruction only), few-shot (a few worked examples in the prompt), chain-of-thought (ask for intermediate steps).", "zero / few-shot, CoT", 150),
      N("rag", 620, 325, "Retrieval (RAG)", "process", "Search your own documents (extension manuals, package of practices) with an encoder, paste the best passages into the prompt, ask the model to answer from them and cite them.", "retrieve → augment → generate", 170),
      N("check", 860, 280, "Evaluate and verify", "warn", "Measure on your own labelled data (macro-F1, faithfulness to sources); an expert checks advice before it reaches farmers. RAG reduces hallucination; it does not remove it.", "human in the loop", 150),
    ],
    edges: [E("pre", "base"), E("base", "have"), E("have", "ft", "labels"), E("have", "sft", "instructions"), E("sft", "pref"),
      E("have", "prompt", "nothing"), E("have", "rag", "documents"), E("ft", "check", "", { via: [[860, 55]] }), E("pref", "check"),
      E("prompt", "check"), E("rag", "check")],
    steps: [S(["pre", "base"], "Someone else has done the expensive part: pretraining on general text gives a base model."),
      S(["base", "have"], "What you do next depends on what you have."),
      S(["have", "ft"], "Labelled examples (say 2,000 tagged farmer queries): fine-tune, fully or with LoRA adapters."),
      S(["have", "sft", "pref"], "To make an assistant: instruction tuning, then preference tuning (RLHF with PPO, or DPO)."),
      S(["have", "prompt"], "Nothing to train on: write a clear prompt, add a few examples, ask for step-by-step reasoning."),
      S(["have", "rag"], "Trusted documents: retrieve the relevant passages and let the model answer from them."),
      S(["ft", "pref", "prompt", "rag", "check"], "Every route ends in the same place: evaluation on your own data and a human check.")],
  };

  // ------------------------------------------------------------------ notebook: inside a Hugging Face call
  F.hf_pipeline = {
    title: "Inside a Hugging Face model call", w: 960, h: 300,
    nodes: [
      N("txt", 80, 80, "Your sentence", "data", "Plain text, e.g. “Drip [MASK] saves water in sugarcane.”", "", 120),
      N("tok", 240, 80, "AutoTokenizer", "process", "Same name as the model: AutoTokenizer.from_pretrained(\"distilbert-base-uncased\"). Returns input_ids and an attention_mask.", "text → IDs", 140),
      N("ids", 410, 80, "input_ids, attention_mask", "data", "PyTorch tensors of shape (batch, n). The mask marks real tokens (1) and padding (0).", "(batch, n)", 160),
      N("model", 600, 80, "AutoModel…", "model", "AutoModel (vectors), AutoModelForMaskedLM (fill-mask), AutoModelForCausalLM (generation), AutoModelForSeq2SeqLM (translation). Use model.eval() and torch.no_grad().", "the network", 150),
      N("out", 800, 80, "Outputs", "output", "last_hidden_state (batch, n, d), logits (batch, n, |V|), and with output_attentions=True the attention arrays (layers, batch, heads, n, n).", "tensors", 130),
      N("post", 600, 220, "Post-process", "process", "softmax → probabilities; argmax or topk → token IDs; tokenizer.decode → text; cosine similarity of vectors.", "softmax, decode", 150),
      N("ans", 340, 220, "Answer", "output", "A word, a probability, a vector, a translation. Check it before you trust it.", "", 130),
    ],
    edges: [E("txt", "tok"), E("tok", "ids"), E("ids", "model"), E("model", "out"), E("out", "post", "", { via: [[800, 220]] }), E("post", "ans")],
    steps: [S(["txt", "tok"], "The tokenizer that belongs to the model turns text into IDs."),
      S(["tok", "ids"], "You get input_ids and an attention_mask as tensors."),
      S(["ids", "model"], "The model class depends on the task: vectors, fill-mask, generation or translation."),
      S(["model", "out"], "It returns tensors: hidden states, logits, optionally attentions."),
      S(["out", "post", "ans"], "Post-processing turns tensors into something a person can read and check.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
