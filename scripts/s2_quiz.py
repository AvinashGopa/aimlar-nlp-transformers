"""Write results/s2_quiz.json: 15 multiple-choice questions for Session 2 (10 concept, 5 practical).

Practical questions take their numbers from results/s2_nb1_keys.json (run common/nbbuild.py s2 first), so they always
match the executed notebook.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = json.loads((ROOT / "results" / "s2_nb1_keys.json").read_text())


def Q(q, options, answer, explain, level="concept", at=None):
    assert len(options) == 4 and len(set(options)) == 4 and 0 <= answer < 4, q
    if at is not None:                       # move the correct option to position `at` (varies the answer positions)
        options = list(options)
        right = options.pop(answer)
        options.insert(at, right)
        answer = at
    return {"q": q, "options": options, "answer": answer, "explain": explain, "level": level}


concept = [
    Q("What was the <b>bottleneck</b> of the 2014 RNN encoder-decoder translators that attention removed?",
      ["The whole source sentence had to pass through one fixed-size vector",
       "The vocabulary was limited to 512 words",
       "The decoder could not use a softmax",
       "The encoder could only read sentences backwards"], 0,
      "The encoder's last state had to carry the entire sentence. Attention (Bahdanau et al. 2015) lets the decoder take a fresh weighted average of all encoder states for every output word."),
    Q("In self-attention with Q, K and V of shape n × d<sub>k</sub>, what is the shape of the attention-weight matrix A = softmax(QKᵀ/√d<sub>k</sub>)?",
      ["d<sub>k</sub> × d<sub>k</sub>", "n × d<sub>k</sub>", "n × n", "1 × n"], 2,
      "QKᵀ compares every token's query with every token's key, giving one score per pair of tokens: n × n."),
    Q("Why are the scores divided by √d<sub>k</sub>?",
      ["To make every row of the attention matrix sum to 1",
       "Because the variance of q·k grows like d<sub>k</sub>; without scaling the softmax saturates and its gradients vanish",
       "To reduce the number of parameters in W<sub>Q</sub> and W<sub>K</sub>",
       "To turn the dot product into a cosine similarity"], 1,
      "For unit-variance entries Var(q·k) = d<sub>k</sub>. Dividing by √d<sub>k</sub> restores variance 1, so the softmax does not put almost all the weight on one token."),
    Q("Along which direction is the softmax applied in self-attention?",
      ["Over each row: one query against all keys, so each row sums to 1",
       "Over each column: one key against all queries",
       "Over the whole n × n matrix at once",
       "Over each single score on its own"], 0,
      "Each row (one query) gets a set of positive weights over all keys that add up to 1; the output for that token is the weighted average of the value rows."),
    Q("In the sinusoidal positional encoding, what alternates between sine and cosine?",
      ["Even and odd positions in the sentence",
       "Even and odd embedding dimensions (pairs 2i and 2i + 1)",
       "Even and odd layers of the model",
       "Even and odd attention heads"], 1,
      "Dimension 2i holds sin(pos·ω<sub>i</sub>) and dimension 2i + 1 holds cos(pos·ω<sub>i</sub>); every position gets both."),
    Q("A causal mask in a GPT-style decoder sets which attention scores to −∞ before the softmax?",
      ["All scores of a token with itself",
       "Scores with padding tokens only",
       "Scores of each token with every <b>later</b> token (the upper triangle)",
       "Scores of each token with every <b>earlier</b> token (the lower triangle)"], 2,
      "A token may look at itself and all earlier tokens but never at later ones; exp(−∞) = 0 removes those weights."),
    Q("In an encoder-decoder translation model such as NLLB-200, where do the queries and the keys/values of <b>cross-attention</b> come from?",
      ["Queries and keys/values both from the encoder",
       "Queries from the decoder; keys and values from the encoder's output",
       "Queries from the encoder; keys and values from the decoder",
       "Queries and keys/values both from the decoder"], 1,
      "The decoder asks (queries) while it writes the target; the source sentence, encoded once, supplies the keys and values."),
    Q("Which pairing of model family and pretraining objective is correct?",
      ["BERT (encoder): next-token prediction",
       "GPT (decoder): masked language modelling",
       "BERT (encoder): masked language modelling; GPT (decoder): next-token prediction",
       "Both are trained only by translation pairs"], 2,
      "BERT hides about 15 % of the tokens and predicts them from both sides; GPT predicts each token from the tokens before it.", at=3),
    Q("What does <b>top-p</b> (nucleus) sampling with p = 0.9 do?",
      ["Always picks the single most probable token",
       "Samples from the smallest set of most probable tokens whose probabilities add up to at least 0.9",
       "Samples from exactly 9 tokens",
       "Multiplies all probabilities by 0.9"], 1,
      "The candidate set adapts: few tokens when the model is sure, many when it is unsure. The kept probabilities are rescaled to sum to 1.", at=3),
    Q("An extension team has 2,000 farmer queries labelled by topic and a small GPU. Which approach fits best for automatic routing?",
      ["Pretrain a new Transformer from scratch",
       "Fine-tune a small encoder (e.g. DistilBERT or MuRIL), fully or with LoRA, and test it on unseen phrasings",
       "Use a decoder at temperature 1.5 without any examples",
       "Use NLLB-200 to translate the queries and count words"], 1,
      "Classification is an encoder task; with labelled examples, fine-tuning (or LoRA) is cheap and measurable. Evaluate on phrasings the model has not seen.", at=0),
]

practical = [
    Q(f"In the notebook's hand example, the word <i>sowing</i> has scores 9, 6.5, 2.5 and 8 with rain, delayed, paddy and sowing (d<sub>k</sub> = 4). "
      f"Which word gets the largest attention weight, and about how large is it?",
      [f"paddy, about 0.25", f"sowing, about 0.90", f"rain, about {K['sow_top_w']}", "all four get exactly 0.25"], 2,
      f"Halve the scores (÷ √4): 4.5, 3.25, 1.25, 4; the softmax gives rain {K['sow_top_w']} and sowing itself the next largest share.",
      "practical"),
    Q(f"The notebook counted the parameters of one DistilBERT layer (d = 768). Which result did it find?",
      [f"{K['db_layer_real']}, close to 12d² = {K['twelve_d2']}", "768 exactly", "30,522", f"{K['db_total_real']} in a single layer"], 0,
      f"Attention 4d² + 4d, feed-forward 8d² + 5d and two LayerNorms 4d add up to {K['db_layer_real']}; the whole model has {K['db_total_real']}.",
      "practical"),
    Q(f"How did DistilBERT's tokenizer handle the Kannada sentence ಮಳೆಯಿಂದ ಭತ್ತದ ಬಿತ್ತನೆ ತಡವಾಯಿತು. (rain delayed paddy sowing)?",
      [f"{K['kn_nllb']} meaningful Kannada pieces, like NLLB",
       f"{K['kn_bert']} tokens, {K['kn_unk']} of them [UNK]: it cannot read the Kannada script",
       "One token per letter",
       "It translated the sentence into English first"], 1,
      f"Every Kannada word became the same unknown token. NLLB-200's SentencePiece vocabulary cut the sentence into {K['kn_nllb']} real pieces.",
      "practical"),
    Q(f"The contextual vectors of <i>blast</i> had cosine {K['cos_dd']} between two rice-disease sentences and {K['cos_cross']} on average "
      f"between disease and explosion sentences. What does this show?",
      ["The input embedding of blast differs between sentences",
       "The Transformer layers move each occurrence of a word towards the meaning given by its context",
       "Cosine similarity cannot be used for Transformer vectors",
       "The model failed: all four vectors should be identical"], 1,
      "At the input every <i>blast</i> is the same table row; after the layers, the same-sense uses stay close and the two senses move apart.",
      "practical", at=0),
    Q(f"DistilBERT filled <i>&ldquo;Farmers in Karnataka grow [MASK] in the kharif season&rdquo;</i> with <b>{K['fm_kharif_word']}</b> "
      f"({K['fm_kharif_p']}). What is the right conclusion?",
      ["The model has learnt Karnataka's cropping calendar",
       "A general-text model knows that crops are grown but not local agronomy; it needs domain data or retrieval, and checking",
       "The masked word was tokenised wrongly",
       "Fill-mask always returns the most common crop in the world"], 1,
      "Wheat is mainly a rabi crop. Models trained on general English must be adapted and evaluated before they advise on agronomy.",
      "practical", at=3),
]

order = [0, 1, 10, 2, 3, 11, 4, 5, 12, 6, 7, 13, 8, 14, 9]
allq = concept + practical
quiz = [allq[i] for i in order]
assert len(quiz) == 15 and sum(q["level"] == "practical" for q in quiz) == 5
(ROOT / "results" / "s2_quiz.json").write_text(json.dumps(quiz, indent=1, ensure_ascii=False))
print("results/s2_quiz.json:", len(quiz), "questions; answer positions", [q["answer"] for q in quiz])
