"""Quiz for the story page -> results/story_quiz.json (10 questions; practical ones read results/story_keys.json)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = json.loads((ROOT / "results" / "story_keys.json").read_text(encoding="utf-8"))
d = K["d_model"]

Q = [
    {"q": "DistilBERT splits the word <b>ragi</b> into <i>rag</i> + <i>##i</i>. Why?",
     "options": ["The tokenizer removes the last letter of every crop name",
                 "Kannada words are always split into two pieces",
                 "“ragi” is not in its fixed vocabulary, so WordPiece builds it from smaller pieces that are",
                 "The model has seen “ragi” too often and compresses it"],
     "answer": 2, "explain": "WordPiece keeps a fixed vocabulary; a word that is not in it is spelled from the longest matching pieces, with ## marking a continuation.", "level": "concept"},
    {"q": "In self-attention, what is true of every <b>row</b> of the attention weight matrix?",
     "options": ["Its weights are positive and add up to 1", "It contains exactly one 1 and zeros elsewhere",
                 "It is the same for every token", "It sums to the number of tokens"],
     "answer": 0, "explain": "Softmax is applied row by row: each token spreads one unit of attention over all tokens (a soft lookup, not a hard choice).", "level": "concept"},
    {"q": "Why are the scores Q K<sup>T</sup> divided by √d<sub>k</sub> before the softmax?",
     "options": ["To make the model run faster on a GPU",
                 "Dot products grow with the number of dimensions; scaling keeps the softmax from putting almost all weight on one token",
                 "To convert the scores into probabilities", "To remove the effect of word order"],
     "answer": 1, "explain": "For unit-variance vectors, q·k has variance d<sub>k</sub>; dividing by √d<sub>k</sub> keeps the scores in a range where softmax still spreads weight and learning works.", "level": "concept"},
    {"q": "The 2014 encoder–decoder (RNN) translators squeezed a whole sentence into one fixed vector. What removed this bottleneck?",
     "options": ["Bag of words", "TF-IDF weighting", "Word2vec", "Attention (Bahdanau, Cho & Bengio, 2015)"],
     "answer": 3, "explain": "Attention lets the decoder look back at every input word with learned weights instead of relying on one summary vector.", "level": "concept"},
    {"q": "How do BERT and GPT differ in their pretraining game?",
     "options": ["BERT translates; GPT classifies", "BERT uses images; GPT uses text",
                 "BERT fills in masked words using both sides; GPT predicts the next token from the left only",
                 "There is no difference; only the size differs"],
     "answer": 2, "explain": "Same Transformer blocks, different objective: masked language modelling (encoder) versus next-token prediction (decoder).", "level": "concept"},
    {"q": "When a GPT-style model samples the next token, what does raising the temperature above 1 do?",
     "options": ["Flattens the probabilities, so less likely tokens are picked more often",
                 "Always picks the most likely token", "Makes the model more accurate", "Removes tokens from the vocabulary"],
     "answer": 0, "explain": "p<sub>i</sub> ∝ exp(z<sub>i</sub>/T): a large T flattens the distribution (more varied text), a small T sharpens it; greedy decoding is the limit T → 0.", "level": "concept"},
    {"q": "Which statement about retrieval-augmented generation (RAG) is correct?",
     "options": ["RAG guarantees that the answer is correct",
                 "RAG reduces hallucination, but the answer is only as reliable as the documents retrieved",
                 "RAG retrains the model on every question", "RAG works without any document collection"],
     "answer": 1, "explain": f"RAG grounds the answer in retrieved passages; if the library lacks the right document (as our {K['n_abstracts']} abstracts lacked a ragi-blast paper), the answer can still be wrong.", "level": "concept"},
    {"q": f"The farmer's sentence “{K['sentence']}” has {K['n_words']} words. How many DistilBERT tokens does it become, counting [CLS] and [SEP]?",
     "options": [str(K["n_words"]), str(K["db_n_tokens"] - 2), f"{K['db_vocab']:,}", str(K["db_n_tokens"])],
     "answer": 3, "explain": f"{K['db_n_tokens']} tokens: “ragi” becomes two pieces, the full stop and question mark are tokens, and [CLS] and [SEP] are added.", "level": "practical"},
    {"q": f"One DistilBERT layer (d = {d}) has {K['params_layer']:,} parameters. Which rule of thumb is it close to?",
     "options": [f"d² = {d * d:,}", f"4d² = {4 * d * d:,}", f"12d² = {12 * d * d:,}", f"100d = {100 * d:,}"],
     "answer": 2, "explain": f"Attention ≈ 4d² ({K['params_layer_attn']:,}) + feed-forward ≈ 8d² ({K['params_layer_ffn']:,}); the {K['params_layer_vs_12d2_pct']} % excess is biases and LayerNorm.", "level": "practical"},
    {"q": f"What did DistilBERT's English tokenizer produce for the Kannada sentence “{K['kan_sentence']}”?",
     "options": [f"{K['kan_nllb_n']} meaningful Kannada pieces", f"{K['kan_db_n_unk']} × [UNK] (unknown)",
                 "An English translation", "One token per Kannada letter"],
     "answer": 1, "explain": f"Its vocabulary holds only {len(K['db_kn_vocab'])} Kannada pieces, so every word became [UNK]; NLLB's multilingual tokenizer gave {K['kan_nllb_n']} pieces.", "level": "practical"},
]

assert len(Q) == 10 and all(0 <= q["answer"] < 4 for q in Q)
(ROOT / "results" / "story_quiz.json").write_text(json.dumps(Q, indent=1, ensure_ascii=False), encoding="utf-8")
print("results/story_quiz.json:", len(Q), "questions; answers at", [q["answer"] for q in Q])
