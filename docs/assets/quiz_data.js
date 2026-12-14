window.QUIZ = {
 "sets": {
  "story": {
   "title": "The story: how machines learned to read",
   "page": "story.html",
   "questions": [
    {
     "q": "DistilBERT splits the word <b>ragi</b> into <i>rag</i> + <i>##i</i>. Why?",
     "options": [
      "The tokenizer removes the last letter of every crop name",
      "Kannada words are always split into two pieces",
      "“ragi” is not in its fixed vocabulary, so WordPiece builds it from smaller pieces that are",
      "The model has seen “ragi” too often and compresses it"
     ],
     "answer": 2,
     "explain": "WordPiece keeps a fixed vocabulary; a word that is not in it is spelled from the longest matching pieces, with ## marking a continuation.",
     "level": "concept"
    },
    {
     "q": "In self-attention, what is true of every <b>row</b> of the attention weight matrix?",
     "options": [
      "Its weights are positive and add up to 1",
      "It contains exactly one 1 and zeros elsewhere",
      "It is the same for every token",
      "It sums to the number of tokens"
     ],
     "answer": 0,
     "explain": "Softmax is applied row by row: each token spreads one unit of attention over all tokens (a soft lookup, not a hard choice).",
     "level": "concept"
    },
    {
     "q": "Why are the scores Q K<sup>T</sup> divided by √d<sub>k</sub> before the softmax?",
     "options": [
      "To make the model run faster on a GPU",
      "Dot products grow with the number of dimensions; scaling keeps the softmax from putting almost all weight on one token",
      "To convert the scores into probabilities",
      "To remove the effect of word order"
     ],
     "answer": 1,
     "explain": "For unit-variance vectors, q·k has variance d<sub>k</sub>; dividing by √d<sub>k</sub> keeps the scores in a range where softmax still spreads weight and learning works.",
     "level": "concept"
    },
    {
     "q": "The 2014 encoder–decoder (RNN) translators squeezed a whole sentence into one fixed vector. What removed this bottleneck?",
     "options": [
      "Bag of words",
      "TF-IDF weighting",
      "Word2vec",
      "Attention (Bahdanau, Cho & Bengio, 2015)"
     ],
     "answer": 3,
     "explain": "Attention lets the decoder look back at every input word with learned weights instead of relying on one summary vector.",
     "level": "concept"
    },
    {
     "q": "How do BERT and GPT differ in their pretraining game?",
     "options": [
      "BERT translates; GPT classifies",
      "BERT uses images; GPT uses text",
      "BERT fills in masked words using both sides; GPT predicts the next token from the left only",
      "There is no difference; only the size differs"
     ],
     "answer": 2,
     "explain": "Same Transformer blocks, different objective: masked language modelling (encoder) versus next-token prediction (decoder).",
     "level": "concept"
    },
    {
     "q": "When a GPT-style model samples the next token, what does raising the temperature above 1 do?",
     "options": [
      "Flattens the probabilities, so less likely tokens are picked more often",
      "Always picks the most likely token",
      "Makes the model more accurate",
      "Removes tokens from the vocabulary"
     ],
     "answer": 0,
     "explain": "p<sub>i</sub> ∝ exp(z<sub>i</sub>/T): a large T flattens the distribution (more varied text), a small T sharpens it; greedy decoding is the limit T → 0.",
     "level": "concept"
    },
    {
     "q": "Which statement about retrieval-augmented generation (RAG) is correct?",
     "options": [
      "RAG guarantees that the answer is correct",
      "RAG reduces hallucination, but the answer is only as reliable as the documents retrieved",
      "RAG retrains the model on every question",
      "RAG works without any document collection"
     ],
     "answer": 1,
     "explain": "RAG grounds the answer in retrieved passages; if the library lacks the right document (as our 960 abstracts lacked a ragi-blast paper), the answer can still be wrong.",
     "level": "concept"
    },
    {
     "q": "The farmer's sentence “My ragi leaves show brown spots after rain. What should I spray?” has 12 words. How many DistilBERT tokens does it become, counting [CLS] and [SEP]?",
     "options": [
      "12",
      "15",
      "30,522",
      "17"
     ],
     "answer": 3,
     "explain": "17 tokens: “ragi” becomes two pieces, the full stop and question mark are tokens, and [CLS] and [SEP] are added.",
     "level": "practical"
    },
    {
     "q": "One DistilBERT layer (d = 768) has 7,087,872 parameters. Which rule of thumb is it close to?",
     "options": [
      "d² = 589,824",
      "4d² = 2,359,296",
      "12d² = 7,077,888",
      "100d = 76,800"
     ],
     "answer": 2,
     "explain": "Attention ≈ 4d² (2,362,368) + feed-forward ≈ 8d² (4,722,432); the 0.14 % excess is biases and LayerNorm.",
     "level": "practical"
    },
    {
     "q": "What did DistilBERT's English tokenizer produce for the Kannada sentence “ಮಳೆಯ ನಂತರ ರಾಗಿ ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಚುಕ್ಕೆಗಳು”?",
     "options": [
      "15 meaningful Kannada pieces",
      "7 × [UNK] (unknown)",
      "An English translation",
      "One token per Kannada letter"
     ],
     "answer": 1,
     "explain": "Its vocabulary holds only 6 Kannada pieces, so every word became [UNK]; NLLB's multilingual tokenizer gave 15 pieces.",
     "level": "practical"
    }
   ]
  },
  "s1": {
   "title": "Session 1 · Text mining",
   "page": "textmining.html",
   "questions": [
    {
     "q": "In a bag-of-words document–term matrix, what does one <b>row</b> stand for?",
     "options": [
      "One word of the vocabulary",
      "One document, as counts of each vocabulary word",
      "One sentence, with the words kept in order",
      "One topic found by the model"
     ],
     "answer": 1,
     "explain": "Rows are documents and columns are vocabulary terms; word order is thrown away, which is why it is called a bag.",
     "level": "concept"
    },
    {
     "q": "Removing stop words turns “variety is <b>not</b> resistant to blast” into “variety resistant blast”. What has gone wrong?",
     "options": [
      "Nothing; stop words never carry meaning",
      "The stemmer cut “resistant” too short",
      "The tokeniser split “blast” into two parts",
      "The negation “not” was on the stop list, so the meaning flipped"
     ],
     "answer": 3,
     "explain": "Standard stop lists include not, no and nor. Keep negations, or use bigrams such as “not resistant”, for text where they matter.",
     "level": "concept"
    },
    {
     "q": "A word appears in every document of a collection. What is its inverse document frequency in the plain form idf = log(N / df)?",
     "options": [
      "0, so it adds nothing to the TF-IDF weight",
      "1",
      "log N",
      "It cannot be computed"
     ],
     "answer": 0,
     "explain": "log(N/N) = log 1 = 0. scikit-learn adds 1 to every idf so that such words keep a small weight instead of zero.",
     "level": "concept"
    },
    {
     "q": "What does a stemmer such as Porter's do with “irrigated”, “irrigating” and “irrigation”?",
     "options": [
      "Translates them into Kannada",
      "Replaces them with a synonym from a dictionary",
      "Cuts suffixes by rules so they share one stem such as “irrig”",
      "Removes them because they are stop words"
     ],
     "answer": 2,
     "explain": "A stemmer chops endings by rule; the stem need not be a real word. A lemmatiser instead looks up the dictionary form.",
     "level": "concept"
    },
    {
     "q": "Why is cosine similarity, not the raw count of shared words, used to compare a short query with long abstracts?",
     "options": [
      "Cosine ignores document length, so long abstracts are not favoured just for having more words",
      "Cosine works only on Kannada text",
      "Cosine counts how many stop words the two texts share",
      "Cosine needs no vocabulary"
     ],
     "answer": 0,
     "explain": "Cosine compares the direction of the two vectors after dividing by their lengths.",
     "level": "concept"
    },
    {
     "q": "Zipf's law says that in a large text collection…",
     "options": [
      "every word appears about equally often",
      "a few words are very frequent and most words are rare",
      "longer words are always more frequent",
      "the vocabulary stops growing after 1,000 documents"
     ],
     "answer": 1,
     "explain": "Frequency falls roughly as 1/rank. A long tail of words seen once (hapax) is normal, which makes the matrix very sparse.",
     "level": "concept"
    },
    {
     "q": "A message classifier scores macro-F1 near 1.0 on a random train/test split but much lower when whole phrasing templates are held out. What is the most likely reason?",
     "options": [
      "The model is under-fitted",
      "The test set is too large",
      "TF-IDF cannot handle more than two classes",
      "Near-duplicate phrasings leaked from training into the random test set"
     ],
     "answer": 3,
     "explain": "With a random split the test messages are paraphrases the model has already seen. Holding out whole templates measures reading of new phrasing.",
     "level": "concept"
    },
    {
     "q": "Why do adjacent n-grams (bigrams such as “soil health”) help a bag-of-words model?",
     "options": [
      "They keep a little word order, so phrases and negations survive",
      "They make the vocabulary smaller",
      "They remove the need for a test set",
      "They translate code-mixed text"
     ],
     "answer": 0,
     "explain": "Bigrams like “not resistant” keep local order. The cost is a much larger and sparser vocabulary.",
     "level": "concept"
    },
    {
     "q": "Non-negative matrix factorisation (NMF) of a TF-IDF matrix gives each topic as…",
     "options": [
      "a single document chosen at random",
      "a label typed in by an expert",
      "a set of non-negative word weights; the top words describe the topic",
      "a sentence written by a language model"
     ],
     "answer": 2,
     "explain": "NMF writes the matrix as documents × topics times topics × words. Naming the topic from its top words is still the analyst's job.",
     "level": "concept"
    },
    {
     "q": "A classifier is told to answer only when its top probability is at least τ and to pass the rest to an expert. Raising τ usually…",
     "options": [
      "raises both coverage and accuracy",
      "lowers coverage (fewer messages answered) but raises accuracy on those answered",
      "has no effect on coverage",
      "lowers accuracy on the answered messages"
     ],
     "answer": 1,
     "explain": "This is the coverage–accuracy trade-off: the uncertain messages go to a person, so the answered ones are more often right.",
     "level": "concept"
    },
    {
     "q": "In the notebook's cleaning ladder on the 704 farmer messages, the vocabulary goes from 447 words (split on spaces) to 284 words after lower-casing and removing punctuation, numbers and stop words, then stemming. About how large is the drop?",
     "options": [
      "About 12 %",
      "About 36 %",
      "About 72 %",
      "About 90 %"
     ],
     "answer": 1,
     "explain": "(1 − 284/447) ≈ 36 %. Each step merges word forms that the computer saw as different.",
     "level": "practical"
    },
    {
     "q": "With the same TF-IDF + logistic-regression classifier, macro-F1 was 0.97 on a random split. What was it when whole phrasing templates were held out?",
     "options": [
      "0.97",
      "0.99",
      "0.43",
      "0.05"
     ],
     "answer": 2,
     "explain": "It fell to 0.43; the median similarity to the nearest training message fell from 0.76 to 0.34, showing the random test set was mostly paraphrases.",
     "level": "practical"
    },
    {
     "q": "In the tiny four-document example, “blast” appears in 2 documents and “variety” in 1. scikit-learn gives idf(blast) = 1.5108. Which value is idf(variety)?",
     "options": [
      "0.7554",
      "1.0000",
      "1.5108",
      "1.9163"
     ],
     "answer": 3,
     "explain": "idf = ln((1 + 4)/(1 + df)) + 1, so ln(5/2) + 1 = 1.9163. Rarer words get larger idf.",
     "level": "practical"
    },
    {
     "q": "With the confidence threshold τ = 0.4 on the held-out-template test set, what share of messages did the model answer, and how accurate was it on those?",
     "options": [
      "32.4 % answered, 61.0 % correct",
      "97.8 % answered, 99.4 % correct",
      "100 % answered, 44.0 % correct",
      "32.4 % answered, 99.4 % correct"
     ],
     "answer": 0,
     "explain": "Answering everything gives 44.0 % accuracy; at τ = 0.4 it answers only 32.4 % but gets 61.0 % of those right. The rest go to an expert.",
     "level": "practical"
    },
    {
     "q": "How many of the 960 abstracts mention “ragi”, compared with “finger millet”?",
     "options": [
      "ragi 78, finger millet 15",
      "ragi 15, finger millet 15",
      "ragi 0, finger millet 78",
      "ragi 15, finger millet 78"
     ],
     "answer": 3,
     "explain": "Only 15 say ragi against 78 for finger millet, so a keyword search for one name misses most papers on the same crop.",
     "level": "practical"
    }
   ]
  },
  "s2": {
   "title": "Session 2 · Transformers",
   "page": "transformers.html",
   "questions": [
    {
     "q": "What was the <b>bottleneck</b> of the 2014 RNN encoder-decoder translators that attention removed?",
     "options": [
      "The whole source sentence had to pass through one fixed-size vector",
      "The vocabulary was limited to 512 words",
      "The decoder could not use a softmax",
      "The encoder could only read sentences backwards"
     ],
     "answer": 0,
     "explain": "The encoder's last state had to carry the entire sentence. Attention (Bahdanau et al. 2015) lets the decoder take a fresh weighted average of all encoder states for every output word.",
     "level": "concept"
    },
    {
     "q": "In self-attention with Q, K and V of shape n × d<sub>k</sub>, what is the shape of the attention-weight matrix A = softmax(QKᵀ/√d<sub>k</sub>)?",
     "options": [
      "d<sub>k</sub> × d<sub>k</sub>",
      "n × d<sub>k</sub>",
      "n × n",
      "1 × n"
     ],
     "answer": 2,
     "explain": "QKᵀ compares every token's query with every token's key, giving one score per pair of tokens: n × n.",
     "level": "concept"
    },
    {
     "q": "In the notebook's hand example, the word <i>sowing</i> has scores 9, 6.5, 2.5 and 8 with rain, delayed, paddy and sowing (d<sub>k</sub> = 4). Which word gets the largest attention weight, and about how large is it?",
     "options": [
      "paddy, about 0.25",
      "sowing, about 0.90",
      "rain, about 0.518",
      "all four get exactly 0.25"
     ],
     "answer": 2,
     "explain": "Halve the scores (÷ √4): 4.5, 3.25, 1.25, 4; the softmax gives rain 0.518 and sowing itself the next largest share.",
     "level": "practical"
    },
    {
     "q": "Why are the scores divided by √d<sub>k</sub>?",
     "options": [
      "To make every row of the attention matrix sum to 1",
      "Because the variance of q·k grows like d<sub>k</sub>; without scaling the softmax saturates and its gradients vanish",
      "To reduce the number of parameters in W<sub>Q</sub> and W<sub>K</sub>",
      "To turn the dot product into a cosine similarity"
     ],
     "answer": 1,
     "explain": "For unit-variance entries Var(q·k) = d<sub>k</sub>. Dividing by √d<sub>k</sub> restores variance 1, so the softmax does not put almost all the weight on one token.",
     "level": "concept"
    },
    {
     "q": "Along which direction is the softmax applied in self-attention?",
     "options": [
      "Over each row: one query against all keys, so each row sums to 1",
      "Over each column: one key against all queries",
      "Over the whole n × n matrix at once",
      "Over each single score on its own"
     ],
     "answer": 0,
     "explain": "Each row (one query) gets a set of positive weights over all keys that add up to 1; the output for that token is the weighted average of the value rows.",
     "level": "concept"
    },
    {
     "q": "The notebook counted the parameters of one DistilBERT layer (d = 768). Which result did it find?",
     "options": [
      "7,087,872, close to 12d² = 7,077,888",
      "768 exactly",
      "30,522",
      "66,362,880 in a single layer"
     ],
     "answer": 0,
     "explain": "Attention 4d² + 4d, feed-forward 8d² + 5d and two LayerNorms 4d add up to 7,087,872; the whole model has 66,362,880.",
     "level": "practical"
    },
    {
     "q": "In the sinusoidal positional encoding, what alternates between sine and cosine?",
     "options": [
      "Even and odd positions in the sentence",
      "Even and odd embedding dimensions (pairs 2i and 2i + 1)",
      "Even and odd layers of the model",
      "Even and odd attention heads"
     ],
     "answer": 1,
     "explain": "Dimension 2i holds sin(pos·ω<sub>i</sub>) and dimension 2i + 1 holds cos(pos·ω<sub>i</sub>); every position gets both.",
     "level": "concept"
    },
    {
     "q": "A causal mask in a GPT-style decoder sets which attention scores to −∞ before the softmax?",
     "options": [
      "All scores of a token with itself",
      "Scores with padding tokens only",
      "Scores of each token with every <b>later</b> token (the upper triangle)",
      "Scores of each token with every <b>earlier</b> token (the lower triangle)"
     ],
     "answer": 2,
     "explain": "A token may look at itself and all earlier tokens but never at later ones; exp(−∞) = 0 removes those weights.",
     "level": "concept"
    },
    {
     "q": "How did DistilBERT's tokenizer handle the Kannada sentence ಮಳೆಯಿಂದ ಭತ್ತದ ಬಿತ್ತನೆ ತಡವಾಯಿತು. (rain delayed paddy sowing)?",
     "options": [
      "13 meaningful Kannada pieces, like NLLB",
      "5 tokens, 4 of them [UNK]: it cannot read the Kannada script",
      "One token per letter",
      "It translated the sentence into English first"
     ],
     "answer": 1,
     "explain": "Every Kannada word became the same unknown token. NLLB-200's SentencePiece vocabulary cut the sentence into 13 real pieces.",
     "level": "practical"
    },
    {
     "q": "In an encoder-decoder translation model such as NLLB-200, where do the queries and the keys/values of <b>cross-attention</b> come from?",
     "options": [
      "Queries and keys/values both from the encoder",
      "Queries from the decoder; keys and values from the encoder's output",
      "Queries from the encoder; keys and values from the decoder",
      "Queries and keys/values both from the decoder"
     ],
     "answer": 1,
     "explain": "The decoder asks (queries) while it writes the target; the source sentence, encoded once, supplies the keys and values.",
     "level": "concept"
    },
    {
     "q": "Which pairing of model family and pretraining objective is correct?",
     "options": [
      "BERT (encoder): next-token prediction",
      "GPT (decoder): masked language modelling",
      "Both are trained only by translation pairs",
      "BERT (encoder): masked language modelling; GPT (decoder): next-token prediction"
     ],
     "answer": 3,
     "explain": "BERT hides about 15 % of the tokens and predicts them from both sides; GPT predicts each token from the tokens before it.",
     "level": "concept"
    },
    {
     "q": "The contextual vectors of <i>blast</i> had cosine 0.837 between two rice-disease sentences and 0.686 on average between disease and explosion sentences. What does this show?",
     "options": [
      "The Transformer layers move each occurrence of a word towards the meaning given by its context",
      "The input embedding of blast differs between sentences",
      "Cosine similarity cannot be used for Transformer vectors",
      "The model failed: all four vectors should be identical"
     ],
     "answer": 0,
     "explain": "At the input every <i>blast</i> is the same table row; after the layers, the same-sense uses stay close and the two senses move apart.",
     "level": "practical"
    },
    {
     "q": "What does <b>top-p</b> (nucleus) sampling with p = 0.9 do?",
     "options": [
      "Always picks the single most probable token",
      "Samples from exactly 9 tokens",
      "Multiplies all probabilities by 0.9",
      "Samples from the smallest set of most probable tokens whose probabilities add up to at least 0.9"
     ],
     "answer": 3,
     "explain": "The candidate set adapts: few tokens when the model is sure, many when it is unsure. The kept probabilities are rescaled to sum to 1.",
     "level": "concept"
    },
    {
     "q": "DistilBERT filled <i>&ldquo;Farmers in Karnataka grow [MASK] in the kharif season&rdquo;</i> with <b>wheat</b> (0.238). What is the right conclusion?",
     "options": [
      "The model has learnt Karnataka's cropping calendar",
      "The masked word was tokenised wrongly",
      "Fill-mask always returns the most common crop in the world",
      "A general-text model knows that crops are grown but not local agronomy; it needs domain data or retrieval, and checking"
     ],
     "answer": 3,
     "explain": "Wheat is mainly a rabi crop. Models trained on general English must be adapted and evaluated before they advise on agronomy.",
     "level": "practical"
    },
    {
     "q": "An extension team has 2,000 farmer queries labelled by topic and a small GPU. Which approach fits best for automatic routing?",
     "options": [
      "Fine-tune a small encoder (e.g. DistilBERT or MuRIL), fully or with LoRA, and test it on unseen phrasings",
      "Pretrain a new Transformer from scratch",
      "Use a decoder at temperature 1.5 without any examples",
      "Use NLLB-200 to translate the queries and count words"
     ],
     "answer": 0,
     "explain": "Classification is an encoder task; with labelled examples, fine-tuning (or LoRA) is cheap and measurable. Evaluate on phrasings the model has not seen.",
     "level": "concept"
    }
   ]
  },
  "s3": {
   "title": "Case studies",
   "page": "cases.html",
   "questions": [
    {
     "q": "A helpline classifier scores very high on a random split of its messages but much lower on messages written with phrasing it has never seen. What is the most likely reason?",
     "options": [
      "The model is too small",
      "The test set is too large",
      "Macro-F1 is the wrong metric",
      "Near-duplicate phrasings ended up in both the training and the test set (leakage)"
     ],
     "answer": 3,
     "explain": "A random split puts different wordings of the same template on both sides, so the model is tested on near-copies. Holding out whole templates gives the honest score.",
     "level": "concept"
    },
    {
     "q": "In Case 1, the same TF-IDF model scored macro-F1 0.97 on a random split. What did it score on the template-held-out split?",
     "options": [
      "0.43",
      "0.97",
      "0.14",
      "1.00"
     ],
     "answer": 0,
     "explain": "0.43 on unseen phrasing: 97 % of the random test messages shared a template with training.",
     "level": "practical"
    },
    {
     "q": "Why do the case studies report macro-F1 rather than accuracy alone?",
     "options": [
      "Macro-F1 is always higher",
      "Accuracy cannot be computed for 7 classes",
      "Macro-F1 gives every class equal weight, so a neglected desk pulls the score down",
      "Macro-F1 does not need a test set"
     ],
     "answer": 2,
     "explain": "Macro-F1 averages the F1 of each class. A desk the model ignores (TF-IDF's F1 on the scheme desk was very low) is visible in macro-F1 but can hide in accuracy.",
     "level": "concept"
    },
    {
     "q": "Which system was best for helpline triage on unseen phrasing in Case 1?",
     "options": [
      "Fine-tuned DistilBERT",
      "bge sentence embeddings + logistic regression",
      "TF-IDF + logistic regression",
      "Zero-shot NLI"
     ],
     "answer": 1,
     "explain": "bge + logistic regression reached macro-F1 0.73; fine-tuning DistilBERT on only 522 repetitive messages reached 0.49.",
     "level": "practical"
    },
    {
     "q": "A confidence threshold τ is raised from 0.2 to 0.6. What usually happens?",
     "options": [
      "More messages are routed automatically, with higher accuracy",
      "Nothing changes",
      "Fewer messages are routed automatically, and those routed are more often correct",
      "All messages go to a person"
     ],
     "answer": 2,
     "explain": "Coverage falls and the accuracy of the routed messages rises; the rest are read by a person. The threshold should be chosen on training data, not on the test set.",
     "level": "concept"
    },
    {
     "q": "Where should the threshold τ be chosen?",
     "options": [
      "On out-of-fold predictions for the training data, then checked once on the test set",
      "On the test set, to get the best test score",
      "At 0.5, always",
      "By the model itself"
     ],
     "answer": 0,
     "explain": "Choosing τ on the test set is leakage. Case 1 used cross-validation over templates on the training messages.",
     "level": "concept"
    },
    {
     "q": "A researcher searches 960 abstracts for 'ragi for diabetic patients'. Why can meaning-based (embedding) search find relevant papers that keyword search misses?",
     "options": [
      "It reads the full papers",
      "It only returns recent papers",
      "It ignores the abstracts' titles",
      "It matches meaning, so papers saying 'finger millet' and 'diabetes' rank high without the query's exact words"
     ],
     "answer": 3,
     "explain": "In Case 2, 5 of the top 10 meaning hits contained none of the query words; the two top-10 lists shared only 1 paper(s).",
     "level": "concept"
    },
    {
     "q": "In Case 2, what does the topic column of the abstracts file mean?",
     "options": [
      "An expert's label of the paper's subject",
      "The search query that found the paper",
      "The journal's subject category",
      "A cluster found by k-means"
     ],
     "answer": 1,
     "explain": "The topic is the search query, not an expert label; queries overlap, so a millet pest paper may sit under 'millets'.",
     "level": "concept"
    },
    {
     "q": "In a RAG system, what is the purpose of refusing when the best retrieval score is below a threshold?",
     "options": [
      "To avoid answering from unrelated sources when the collection has nothing relevant",
      "To save electricity",
      "To make answers shorter",
      "To translate the answer"
     ],
     "answer": 0,
     "explain": "The market-price question in Case 3 scored only 0.55 (< 0.60) and was refused; with the rule switched off, the model answered from unrelated pest-management papers.",
     "level": "practical"
    },
    {
     "q": "Which statement about retrieval-augmented generation is correct?",
     "options": [
      "RAG removes hallucination completely",
      "RAG makes citations unnecessary",
      "RAG reduces hallucination when the sources contain the answer, but answers still need checking",
      "RAG works only with very large models"
     ],
     "answer": 2,
     "explain": "The generator is only as reliable as the retrieved context; even with sources, the small model in Case 3 cited sources that did not exist and summarised off-topic papers.",
     "level": "concept"
    }
   ]
  }
 }
};
