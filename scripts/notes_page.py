"""Reading guide docs/notes.html (built by: python common/sitebuild.py notes).

A critical reading of the two course books: what they explain well, what is wrong or out of date, what they leave out,
and where this course covers it. Our own words; page numbers are the books' printed page numbers.
"""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import DOCS, PARTNER_LOGOS, page_shell  # noqa: E402

BOOK_T = "Cristina, S. &amp; Saeed, M. (2022). <i>Building Transformer Models with Attention: Implementing a Neural Machine Translator from Scratch in Keras</i>. Machine Learning Mastery, v1.00, 227 pp."
BOOK_B = "Brownlee, J. (2017). <i>Deep Learning for Natural Language Processing: Develop Deep Learning Models for Natural Language in Python</i>. Machine Learning Mastery, v1.91, 413 pp."

# (topic, what the book says or does, the correct / current version, where we teach it)
FIX_T = [
    ("Positional encoding", "Describes sine and cosine as alternating over even and odd <i>positions</i> (p. 89).",
     "They alternate over even and odd <b>embedding dimensions</b>; every position gets both. The useful property is that the encoding of position <i>pos + k</i> is a fixed linear function of the encoding at <i>pos</i>. BERT learns its position vectors, and most current LLMs use rotary positions (RoPE).",
     "story.html#journey · transformers.html#theory"),
    ("Softmax", "Writes softmax as if applied to a single score (pp. 26, 29, 50).",
     "Softmax turns a whole <b>row of scores</b> into weights that are positive and sum to 1; one score alone has no softmax.",
     "transformers.html#theory"),
    ("Decoder sublayers", "Calls the decoder's second attention sublayer self-attention (pp. 76, 143).",
     "It is <b>cross-attention</b>: queries come from the decoder, keys and values from the encoder's output.",
     "transformers.html#theory"),
    ("Why Transformers are fast", "Says self-attention is faster than recurrence for shorter sequences (p. 77).",
     "Per layer, self-attention costs about n²·d and a recurrent layer about n·d², so attention is cheaper when the sequence length n is below the vector size d. The bigger gains are that all positions are computed <b>in parallel</b> during training and any two words are <b>one step apart</b>. Because cost grows with n², context length is limited.",
     "transformers.html#theory"),
    ("What the decoder sees", "Says the decoder receives only its own previous predicted word (p. 77).",
     "It attends to <b>all previous tokens</b>; during training it is given the true previous tokens (teacher forcing), with a causal mask hiding the future.",
     "transformers.html#theory"),
    ("Normalisation", "Presents the 2017 post-norm layout only (pp. 74, 122).",
     "Correct for the original paper, but current models put LayerNorm (or RMSNorm) <b>before</b> each sublayer (pre-norm), which trains more stably.",
     "transformers.html#theory"),
    ("Multi-head code", "Projects to a total size of d<sub>k</sub> = 64 and splits it over 8 heads, so each head has only 8 dimensions while scores are still divided by √64 (pp. 114–117).",
     "Each head should have d<sub>model</sub>/h dimensions (64 when d<sub>model</sub> = 512 and h = 8). One full multi-head block then has about 4·d² parameters (1,050,624 at d = 512, biases included).",
     "transformers.html#theory"),
    ("Word embeddings in the from-scratch model", "Uses fixed sinusoids as the <i>word</i> embeddings as well as the positions (pp. 99–102).",
     "Word embeddings are <b>learned</b>. Frozen sinusoidal word vectors cannot carry meaning, so conclusions drawn from them about word similarity do not hold.",
     "story.html#journey"),
    ("Data leakage", "Fits the scaler (p. 43) and the tokenizers (pp. 167–168) on the full data, test part included.",
     "Fit every preprocessing step on the <b>training part only</b>; otherwise the test score is optimistic.",
     "textmining.html#theory · cases.html"),
    ("BERT details", "Says BERT adds positional encodings, can be extended to sequences of any length, and needs both PyTorch and TensorFlow (pp. 186–190).",
     "BERT <b>learns</b> its position embeddings, has a hard limit of <b>512 tokens</b>, and needs only one framework. Its next-sentence objective was later shown to be unnecessary (RoBERTa).",
     "transformers.html#theory"),
    ("Small slips", "Sunspot cycle given as 12 months (p. 44); Sutskever et al. (2014) presented as solving the bottleneck (p. 9).",
     "The sunspot cycle is about <b>11 years</b>. Sutskever et al.'s model <b>has</b> the fixed-vector bottleneck; attention (Bahdanau et al. 2015) removed it.",
     "story.html#story"),
]

FIX_B = [
    ("Stop words", "Treats stop words as carrying no meaning (p. 43).",
     "Standard stop-word lists include <b>not, no, nor</b>. Removing them turns <i>not resistant</i> into <i>resistant</i> and <i>no infestation</i> into <i>infestation</i>. Cleaning must suit the task.",
     "textmining.html#theory"),
    ("Stemming", "Says fishing, fished and fisher all stem to fish (p. 45).",
     "The Porter stemmer leaves <i>fisher</i> unchanged, and stems are often not words. Lemmatisation gives dictionary forms.",
     "textmining.html#theory"),
    ("TF-IDF", "Calls TF-IDF word frequencies scaled to between 0 and 1 (pp. 50–51).",
     "TF-IDF is a <b>weighting</b>: term frequency times inverse document frequency, idf = ln((1+n)/(1+df)) + 1 in scikit-learn, after which each document vector is scaled to <b>unit length</b>.",
     "textmining.html#theory"),
    ("Hashing", "Describes hashed words as unique integers (pp. 48, 53).",
     "Hashing maps words into a fixed number of buckets, so different words can <b>collide</b>; the book's own later example shows this.",
     "textmining.html#theory"),
    ("GloVe", "Calls GloVe an extension of word2vec (p. 118).",
     "GloVe is a separate method: a weighted least-squares fit to the logarithm of word co-occurrence counts.",
     "textmining.html#theory"),
    ("Spelling variants", "Suggests embeddings make spelling variants similar automatically (p. 142).",
     "A word2vec model has no vector for a misspelling it never saw. Subword methods (fastText, WordPiece, BPE) can build one from pieces.",
     "story.html#journey · transformers.html#theory"),
    ("Attention history", "Says Cho et al.'s 2014 model used attention (p. 338).",
     "It did not. Attention for translation came from Bahdanau, Cho and Bengio (2015).",
     "story.html#story"),
    ("Evaluation", "Builds the vocabulary on all reviews including the test set, selects the translation model on the test set, and reports accuracy on training data in one chapter.",
     "Keep a test set untouched until the end, report <b>macro-F1</b> and a confusion matrix, and check for near-duplicate leakage between train and test.",
     "textmining.html · cases.html"),
    ("Non-English text", "Cleans text down to plain ASCII (pp. 40, 356).",
     "That deletes Kannada and Devanagari entirely. Normalise to Unicode NFC and keep the script; use multilingual tokenizers.",
     "textmining.html#theory · transformers.html#theory"),
]

OUTDATED = [
    ("Keras text utilities", "<code>keras.preprocessing.text</code> (Tokenizer, one_hot, hashing_trick) and <code>predict_classes</code>, <code>fit_generator</code>",
     "Removed in Keras 3 / TensorFlow 2.6+. Use <code>keras.layers.TextVectorization</code> or Hugging Face tokenizers."),
    ("Gensim 3 API", "<code>size=</code>, <code>model.wv.vocab</code>, <code>model['word']</code>",
     "Gensim 4: <code>vector_size=</code>, <code>wv.key_to_index</code>, <code>model.wv['word']</code>; download vectors with <code>gensim.downloader</code>."),
    ("Keras low-level ops", "<code>keras.backend</code> K.dot, K.tanh; <code>Embedding(weights=[…])</code>; checkpoints saved as <code>.ckpt</code>",
     "Keras 3 uses <code>keras.ops</code>, initialisers, and <code>.weights.h5</code> files. Keras also has a built-in <code>MultiHeadAttention</code> layer."),
    ("Framework", "TensorFlow 2.9 pinned; Anaconda and AWS EC2 set-up appendices",
     "Hugging Face Transformers is now PyTorch-first; Google Colab gives a free GPU with everything preinstalled."),
    ("Practice", "Training translation models from scratch on 10,000 sentence pairs; LSTM and CNN text classifiers; VGG16 captioning",
     "Start from pretrained models: TF-IDF + logistic regression as the baseline, sentence embeddings + a simple classifier, fine-tuned small encoders (DistilBERT; MuRIL or IndicBERT for Indian languages), NLLB or IndicTrans2 for translation, decoder LLMs with retrieval for question answering."),
]

KEEP = [
    ("The fixed-length bottleneck", "Both books", "a whole sentence squeezed into one vector, the reason attention was invented", "story.html#story"),
    ("Query, keys and values as a lookup", "Transformer book, p. 50", "our version: a farmer's question against the card file of a helpline desk, where every card answers a little", "story.html#journey"),
    ("A small attention example you can check by hand", "Transformer book, pp. 51–53", "our version uses rain, delayed, paddy, sowing, with every intermediate matrix shown", "transformers.html"),
    ("Causal mask as a triangle", "Transformer book, p. 76", "revealed token by token in our generation-loop explorer", "transformers.html"),
    ("Positional encoding table", "Transformer book, p. 89", "turned into clock hands that turn at different speeds", "transformers.html · story.html"),
    ("Cleaning step by step", "DL for NLP book, ch. 5", "our cleaning ladder shows what each step does to farmer messages, including the negation trap", "textmining.html"),
    ("Bag-of-words matrix", "DL for NLP book, ch. 8", "an editable matrix builder that switches between counts and TF-IDF", "textmining.html"),
    ("Next-word prediction with different context lengths", "DL for NLP book, ch. 19", "extended with temperature and top-p sampling on real model probabilities", "story.html#journey"),
]

GAPS = [
    ("Subword tokenisation and token counts, especially for Kannada and Hindi", "story.html#journey · transformers.html"),
    ("Encoder (BERT), decoder (GPT) and encoder–decoder (NLLB, T5) families and their training objectives", "transformers.html"),
    ("Sentence embeddings, semantic search and retrieval-augmented generation (RAG)", "cases.html"),
    ("Decoding: greedy, temperature, top-k, top-p", "story.html · transformers.html"),
    ("Fine-tuning, LoRA, instruction tuning and preference tuning (RLHF, DPO)", "transformers.html"),
    ("Honest evaluation: macro-F1, confusion matrices, leakage, coverage vs accuracy, faithfulness", "textmining.html · cases.html"),
    ("Limits and responsible use: hallucination, bias, privacy of farmer data, checking advice before it reaches farmers", "story.html · cases.html"),
    ("Agricultural examples of any kind", "every page"),
]


def links(s):
    return " · ".join(f'<a href="{x.strip()}">{html.escape(x.strip().split("#")[0])}</a>' for x in s.split("·"))


def fix_table(rows):
    body = "".join(f"<tr><td><b>{t}</b></td><td>{a}</td><td>{b}</td><td class='small'>{links(w)}</td></tr>" for t, a, b, w in rows)
    return ('<table class="plain wide notes"><thead><tr><th>Topic</th><th>What the book says or does</th><th>Correct or current version</th>'
            f'<th>Where we teach it</th></tr></thead><tbody>{body}</tbody></table>')


def build():
    keep = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td class='small'>{links(d)}</td></tr>" for a, b, c, d in KEEP)
    gaps = "".join(f"<li>{a} <span class='small'>({links(b) if '.html' in b else b})</span></li>" for a, b in GAPS)
    old = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td></tr>" for a, b, c in OUTDATED)
    side = (f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha">'
            f'<b>Reading guide<br><span>The course books</span></b></a>'
            '<a class="nbh" href="#top">Overview</a><a href="#keep">Ideas worth keeping</a><a href="#fix-t">Corrections: Transformer book</a>'
            '<a href="#fix-b">Corrections: DL for NLP book</a><a href="#old">Out-of-date code</a><a href="#gaps">What both books leave out</a>'
            '<div class="grp">Pages</div><a href="index.html">Course home</a><a href="story.html">The story</a>'
            '<a href="textmining.html">Session 1 · Text mining</a><a href="transformers.html">Session 2 · Transformers</a>'
            '<a href="cases.html">Case studies</a><a href="quiz.html">📝 Quiz</a>'
            f'<div class="grp">More</div><a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></nav>')
    body = f'''<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div><h1>Reading guide: the course books, read critically</h1></div>{PARTNER_LOGOS}</div>
 <p class="lead">Two practical books came with this course. Both are useful, and both were written before the field changed. This page
 lists the ideas worth keeping, the statements that are wrong or have been overtaken, and the topics neither book covers, with a link to
 where this course teaches each one. It is a reader's companion, not a review: page numbers refer to the printed pages.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
</div></header>
<div class="wrap"><style>table.notes td{{vertical-align:top;font-size:14.5px}}table.notes td:first-child{{width:15%}}table.notes td:last-child{{width:15%}}</style>
<section class="part" id="books"><div class="part-head"><span class="tag">Books</span><h1>The two books</h1></div>
<ul class="refs"><li>{BOOK_T} Attention from psychology to Bahdanau and Luong, RNN basics, a Keras Transformer built layer by layer, an English–German translator, and a short BERT chapter.</li>
<li>{BOOK_B} Text cleaning, bag of words, word embeddings (word2vec, GloVe), CNN text classifiers, LSTM language models, image captioning and LSTM translation, all in Keras.</li></ul>
<div class="box key"><div class="box-title">How to use them with this course</div>Read the Transformer book's chapters on attention (4, 5, 8, 10, 11) and
positional encoding (13) for the ideas, with the corrections below beside you. Use the DL for NLP book's chapters on cleaning (5), bag of words (8)
and embeddings (11) for Session 1. Treat both books' code as history: it targets Keras/TensorFlow versions that no longer run unchanged,
and this course's notebooks use scikit-learn and Hugging Face instead.</div></section>
<section class="part" id="keep"><div class="part-head"><span class="tag">Keep</span><h1>Ideas worth keeping</h1></div>
<p>These explanations work well. The course re-creates them in its own words, with agricultural examples and interactive visuals.</p>
<table class="plain wide notes"><thead><tr><th>Idea</th><th>Source</th><th>How this course uses it</th><th>Where</th></tr></thead><tbody>{keep}</tbody></table></section>
<section class="part" id="fix-t"><div class="part-head"><span class="tag">Corrections</span><h1>Building Transformer Models with Attention</h1></div>
{fix_table(FIX_T)}</section>
<section class="part" id="fix-b"><div class="part-head"><span class="tag">Corrections</span><h1>Deep Learning for Natural Language Processing</h1></div>
{fix_table(FIX_B)}</section>
<section class="part" id="old"><div class="part-head"><span class="tag">Code</span><h1>Out-of-date code and practice</h1></div>
<table class="plain wide notes"><thead><tr><th>Area</th><th>In the books</th><th>In 2026</th></tr></thead><tbody>{old}</tbody></table></section>
<section class="part" id="gaps"><div class="part-head"><span class="tag">Gaps</span><h1>What both books leave out</h1></div>
<ul>{gaps}</ul>
<div class="box warn"><div class="box-title">A general caution</div>Any printed book on this subject dates quickly. When a book, a slide deck or
an AI assistant states how a model works, check it against the original paper or the library's current documentation, and check advice
against agronomic evidence before it reaches a farmer.</div></section>
</div>'''
    out = page_shell("Reading guide · NLP and Transformers course books · AIMLAR · Avyagraha",
                     "A critical companion to two NLP and Transformer books: ideas worth keeping, corrections, out-of-date code and gaps.",
                     side, body)
    (DOCS / "notes.html").write_text(out, encoding="utf-8")
    print("docs/notes.html written")
