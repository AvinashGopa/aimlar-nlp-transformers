"""Session 2 page configuration: theory (Part A), session plan, Part C explorers, references.

Numbers quoted on the page come from results/s2_nb1_keys.json (written by common/nbbuild.py s2). The explorers read
docs/assets/s2_data.js, written by scripts/s2_make_data.py. Order: nbbuild s2 -> s2_make_data.py -> sitebuild s2.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

META = {"ho": "s2", "label": "Session 2", "id": "s2", "title": "Transformers: how attention lets a model read in context",
        "short": "Transformers in depth", "page": "transformers.html",
        "lead": "Why recurrent networks struggled and how attention fixed it; tokens, embeddings and positions; self-attention with "
                "its shapes and the √d<sub>k</sub> scaling; multi-head attention and masks; the Transformer block; encoder, decoder "
                "and encoder-decoder families; text generation; fine-tuning, LoRA, RLHF, prompting and retrieval; and the limits. "
                "Every step is rebuilt with NumPy in your browser, then checked on real models (DistilBERT, distilgpt2, NLLB-200)."}


def _keys():
    f = ROOT / "results" / "s2_nb1_keys.json"
    return json.loads(f.read_text()) if f.exists() else {}


K1 = _keys()


def k(name):
    return K1.get(name, "…")


def F(name, caption):
    return f'<div class="flow-widget" data-flow="{name}" data-caption="{caption}"></div>'


def miscon(wrong, right):
    return f'<div class="box warn"><div class="box-title">Common misconception</div><b>&ldquo;{wrong}&rdquo;</b> {right}</div>'


_PADDY = ("" if not K1 else ": in notebook section 14 NLLB rendered <i>paddy</i> with a more general word" if K1.get("paddy_note", "").startswith("Note")
          else ": in notebook section 14 NLLB kept the specific word for <i>paddy</i>, but a speaker must still read the whole message")

THEORY_TOC = [
    ("t-rnn", "A1 · Why RNNs struggled"), ("t-tok", "A2 · Tokens and subwords"), ("t-emb", "A3 · Embeddings and positions"),
    ("t-att", "A4 · Self-attention"), ("t-mha", "A5 · Multi-head, masks, cross-attention"), ("t-block", "A6 · The Transformer block"),
    ("t-fam", "A7 · Three families"), ("t-gen", "A8 · Generating text"), ("t-adapt", "A9 · Adapting models"),
    ("t-limits", "A10 · Limits and Indian languages"),
]

STYLE = '''<style>
.s2 .formula small{display:block;color:#5D6D75;font-size:12.5px;margin-top:3px;font-family:"Segoe UI",system-ui,sans-serif}
.s2 table.plain td,.s2 table.plain th{vertical-align:top}
.s2 .lens td:first-child{font-weight:600;white-space:nowrap;color:var(--navy)}
.s2 .num td,.s2 .num th{text-align:right}.s2 .num td:first-child,.s2 .num th:first-child{text-align:left}
.s2 .kn{font-family:"Noto Sans Kannada","Kannada Sangam MN","Tunga",system-ui,sans-serif}
.s2 .mats{display:grid;grid-template-columns:1fr 1fr;gap:10px 22px;margin:10px 0}
.s2 .mat-ed .mat-title{font-size:13px;font-weight:700;color:var(--navy);margin-bottom:2px}
.s2 .mat-ed table{margin:2px 0;font-size:12.5px}.s2 .mat-ed th,.s2 .mat-ed td{padding:2px 4px;border-bottom:0}
.s2 .mat-ed thead th{background:none;border-bottom:1px solid var(--line);font-weight:600;color:var(--grey)}
.s2 .mat-ed tbody th{text-align:right;color:var(--navy);font-weight:600;padding-right:8px}
.s2 .mat-ed input{width:64px;padding:3px 4px;border:1px solid #c8cfbb;border-radius:3px;font:13px Menlo,monospace;text-align:right}
.s2 pre.arith{background:var(--code);border:1px solid var(--line);border-radius:6px;padding:8px 12px;font-size:12.5px;white-space:pre-wrap;margin:6px 0}
.s2 .clocks{width:100%;max-width:960px;height:auto;display:block;margin:6px 0}
.s2 .clocks .ck1{font:600 11.5px "Segoe UI",system-ui,sans-serif;fill:#0F1D26}.s2 .clocks .ck2{font:11px "Segoe UI",system-ui,sans-serif;fill:#5D6D75}
.s2 .gen-text{font:15px/1.9 Menlo,"SF Mono",monospace;background:var(--code);border:1px solid var(--line);border-radius:6px;padding:8px 12px;margin:8px 0}
.s2 .gen-text span{padding:1px 0;border-bottom:2px solid transparent}
.s2 .gen-text .tk-p{color:var(--navy)}.s2 .gen-text .tk-g{color:var(--teal);font-weight:700}
.s2 .gen-text .tk-new{color:#fff;background:var(--teal);font-weight:700}.s2 .gen-text .tk-cursor{color:var(--rust)}
.s2 #c4-count{font-size:13.5px;color:var(--grey)}
@media (max-width:900px){.s2 .mats{grid-template-columns:1fr}.s2 .mat-ed input{width:54px}}
</style>'''

THEORY = STYLE + f'''
<div class="s2">
<p>Each section opens with a scene, then gives the idea <b>in plain words</b>, the <b>maths with shapes</b>, and a <b>picture</b>
(an interactive flowchart, or a Part C explorer). The <a href="story.html">story page</a> follows one sentence through a real
model with live attention heatmaps, fill-in-the-blank, semantic search and a temperature widget; this page gives the full theory.</p>

<section id="t-rnn">
<h2>A1 · Why recurrent networks struggled, and how attention fixed it</h2>
<p>An extension scientist wants every English advisory of the season translated into Kannada. Before 2015 the best machine
translators were <b>recurrent neural networks</b> (RNNs): they read the English sentence one word at a time, updated a memory vector
after each word, and handed the last memory to a second RNN that wrote the Kannada sentence.</p>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>Three problems. (1) <b>One word at a time</b>: step 20 waits for step 19,
so training cannot use the thousands of parallel cores of a GPU. (2) <b>Fading memory</b>: what was learnt from word 1 must survive
many updates; during training the error signal is multiplied by one factor per step and shrinks (or explodes), more so the longer
the sentence (vanishing gradients). LSTM gates (1997) soften this but do not remove it. (3) <b>The bottleneck</b>: the whole source
sentence is squeezed into one vector of fixed size, whether it has five words or fifty.</div>
<div class="box stat"><div class="box-title">The fix (Bahdanau, Cho &amp; Bengio 2015)</div>Keep <b>all</b> the encoder's states and let the
decoder, for every word it writes, take a weighted average of them, with weights computed from how relevant each source word is right
now. In 2017 the Transformer (Vaswani et al.) kept the attention and dropped the recurrence.</div>
</div>
<div>
<div class="formula">RNN: h<sub>t</sub> = tanh(W<sub>h</sub> h<sub>t−1</sub> + W<sub>x</sub> x<sub>t</sub> + b)
<small>one hidden state per word; step t needs step t − 1</small></div>
<div class="formula">∂h<sub>t</sub>/∂h<sub>1</sub> = ∏<sub>k=2..t</sub> ∂h<sub>k</sub>/∂h<sub>k−1</sub>
<small>a product of t − 1 factors: if they are typically smaller than 1 the gradient vanishes geometrically with sentence length</small></div>
<div class="formula">attention: c<sub>i</sub> = Σ<sub>j</sub> α<sub>ij</sub> h<sub>j</sub>, &nbsp; α<sub>ij</sub> = softmax<sub>j</sub>(score(s<sub>i−1</sub>, h<sub>j</sub>))
<small>a fresh context c<sub>i</sub> for every output word i; the weights α<sub>i1</sub> … α<sub>in</sub> add up to 1</small></div>
</div></div>
{miscon("Transformers invented attention.", "Attention was added to RNN translators in 2015 (Bahdanau et al.). The 2014 sequence-to-sequence models (Sutskever et al.; Cho et al.) still squeezed the sentence into one vector. The Transformer's step was to use attention <i>only</i>, with no recurrence.")}
{F("rnn_attention", "From a one-vector bottleneck to attention")}
</section>

<section id="t-tok">
<h2>A2 · Tokens and subwords: what the model actually reads</h2>
<p>A farmer types <i>&ldquo;Rain delayed paddy sowing in Mandya.&rdquo;</i> The model cannot read letters; it reads numbers from a fixed
list, its <b>vocabulary</b>. A word-level list would miss every new or misspelt word (<i>Mandya</i>, <i>ragi</i>, <i>urea</i>, <i>DAP</i>);
a letter-level list makes sequences very long. Modern models use <b>subwords</b>: frequent words stay whole, rare words are cut into
frequent pieces.</p>
<div class="grid2">
<div>
<table class="plain"><thead><tr><th>Method</th><th>How the pieces are learnt</th><th>Used by</th></tr></thead><tbody>
<tr><td><b>WordPiece</b></td><td>start from characters, merge the pairs that most improve the likelihood of the training text; continuation pieces carry <code>##</code></td><td>BERT, DistilBERT, MuRIL</td></tr>
<tr><td><b>BPE</b> (byte-pair encoding)</td><td>repeatedly merge the most frequent adjacent pair (Sennrich et al. 2016); GPT-2 does it on bytes, so nothing is ever unknown</td><td>GPT-2, RoBERTa, many LLMs</td></tr>
<tr><td><b>SentencePiece</b></td><td>works on raw text, the space is a symbol <code>▁</code>; BPE or unigram model (Kudo &amp; Richardson 2018)</td><td>T5, NLLB-200, Llama, IndicTrans2</td></tr>
</tbody></table>
<div class="box key"><div class="box-title">Tokens cost money and context</div>Paid models charge per token and every model has a
maximum number of tokens it can read at once. A tokenizer trained mostly on English needs many more tokens for the same
sentence in Kannada or Hindi (Petrov et al. 2023): the same advisory is dearer, slower and fills the context sooner.</div>
</div>
<div>
<div class="box stat"><div class="box-title">Real numbers, notebook section 8</div>
<table class="plain num"><thead><tr><th>Sentence</th><th>words</th><th>DistilBERT</th><th>NLLB-200</th></tr></thead><tbody>
<tr><td>Rain delayed paddy sowing in Mandya.</td><td>{k("en_words")}</td><td>{k("en_bert")}</td><td>{k("en_nllb")}</td></tr>
<tr><td class="kn">ಮಳೆಯಿಂದ ಭತ್ತದ ಬಿತ್ತನೆ ತಡವಾಯಿತು.</td><td>{k("kn_words")}</td><td>{k("kn_bert")} ({k("kn_unk")} [UNK])</td><td>{k("kn_nllb")}</td></tr>
<tr><td>बारिश के कारण धान की बुवाई में देरी हुई।</td><td>{k("hi_words")}</td><td>{k("hi_bert")} ({k("hi_unk")} [UNK])</td><td>{k("hi_nllb")}</td></tr>
</tbody></table>
<i>sowing</i> → so + ##wing, <i>ragi</i> → rag + ##i, <i>urea</i> → ur + ##ea. DistilBERT ({k("bert_vocab")} entries) cannot read Kannada
at all: four different words become the same [UNK]. NLLB ({k("nllb_vocab")} entries, 200 languages) can.</div>
</div></div>
{miscon("One token is one word.", "Common English words are one token each, but rare words, numbers, names and most Indian-language words take several. Count tokens with the model's own tokenizer before you estimate cost or length.")}
{F("tokenization", "From a typed sentence to token IDs")}
</section>

<section id="t-emb">
<h2>A3 · Embeddings and positions</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>Each token ID picks one row of a large table, the <b>embedding matrix</b>:
a list of d numbers that the model has learnt to place similar tokens near each other. Attention on its own ignores order
(&ldquo;rain delayed sowing&rdquo; and &ldquo;sowing delayed rain&rdquo; would look the same), so a <b>position vector</b> is added to every
token's embedding. Word embedding + position vector = the input of the first layer.</div>
<div class="formula">x<sub>t</sub> = E[id<sub>t</sub>] + p<sub>t</sub>, &nbsp; E ∈ ℝ<sup>V×d</sup>
<small>DistilBERT: V = 30,522 tokens × d = 768 = 23,440,896 numbers, about a third of the model ({k("emb_share")} % with positions and LayerNorm)</small></div>
<table class="plain"><thead><tr><th>Position scheme</th><th>Idea</th><th>Used by</th></tr></thead><tbody>
<tr><td><b>sinusoidal</b> (fixed)</td><td>formula on the right; no parameters; any length in principle</td><td>the 2017 Transformer</td></tr>
<tr><td><b>learnt</b> (absolute)</td><td>one trainable vector per slot: 512 slots, hence BERT's 512-token limit</td><td>BERT, DistilBERT, GPT-2 (1,024)</td></tr>
<tr><td><b>rotary</b> (RoPE)</td><td>rotate each (query, key) dimension pair by an angle proportional to the position, so q·k depends on the <i>distance</i> between tokens (Su et al. 2024)</td><td>Llama, Qwen, most open LLMs</td></tr>
</tbody></table>
</div>
<div>
<div class="formula">PE(pos, 2i) = sin(pos · ω<sub>i</sub>), &nbsp; PE(pos, 2i+1) = cos(pos · ω<sub>i</sub>)<br>ω<sub>i</sub> = 1 / 10000<sup>2i/d</sup>, &nbsp; i = 0, 1, …, d/2 − 1
<small>sine and cosine alternate over the <b>embedding dimensions</b> (pairs 2i, 2i+1); pos runs over the tokens</small></div>
<div class="box bio"><div class="box-title">Clock hands</div>Think of d/2 clocks, one per dimension pair. Moving one word along turns every
hand: the first hand by 1 radian (a full turn every 6.3 positions), the last one so slowly it needs tens of thousands of positions for a
turn. The set of hand angles identifies the position, the way hours, minutes and seconds identify a time.</div>
<div class="formula">PE(pos + k) = M<sub>k</sub> · PE(pos), &nbsp; M<sub>k</sub> = blockdiag( [[cos ω<sub>i</sub>k, sin ω<sub>i</sub>k], [−sin ω<sub>i</sub>k, cos ω<sub>i</sub>k]] )
<small>moving k positions on is the same rotation for every pos, a linear map: relative offsets are easy to learn. Notebook section 5:
largest error {k("shift_err")} (rounding) over all positions for k = 5.</small></div>
<div class="box try"><div class="box-title">Try it</div>The <a href="#c-pe">C3 explorer</a> shows the clock hands for any position and the full
PE heatmap; change d and watch the slow hands.</div>
</div></div>
{miscon("Sine is used for even positions and cosine for odd positions.", "Sine and cosine alternate over the even and odd <b>embedding dimensions</b>; every position gets both. And the frozen sinusoids are added to learnt word embeddings; they are not word embeddings themselves.")}
</section>

<section id="t-att">
<h2>A4 · Self-attention: every word looks at every other word</h2>
<p>A farmer rings the KVK helpdesk: &ldquo;rain delayed my paddy sowing, what now?&rdquo; The officer has a card file. Each card has a
<b>title</b> on its tab and <b>advice</b> inside. The officer compares the question with every title, and instead of pulling out one card,
reads out a blend of all of them, the closest matches loudest. In attention, the question is the <b>query</b>, the titles are the
<b>keys</b> and the advice is the <b>values</b>, and every word of the sentence is at the same time a caller and a card.</p>
<div class="grid2">
<div>
<div class="formula">Q = XW<sub>Q</sub>, &nbsp; K = XW<sub>K</sub>, &nbsp; V = XW<sub>V</sub>
<small>X: n × d (n tokens) · W<sub>Q</sub>, W<sub>K</sub>: d × d<sub>k</sub> · W<sub>V</sub>: d × d<sub>v</sub> · Q, K: n × d<sub>k</sub>, V: n × d<sub>v</sub></small></div>
<div class="formula">A = softmax( QKᵀ / √d<sub>k</sub> ) &nbsp;(row by row), &nbsp; Z = AV
<small>QKᵀ: n × n scores · A: n × n, every row positive and summing to 1 · Z: n × d<sub>v</sub>, one new vector per token</small></div>
<div class="formula">Var(q·k) = Σ<sub>i=1..d<sub>k</sub></sub> Var(q<sub>i</sub>k<sub>i</sub>) = Σ E[q<sub>i</sub>²] E[k<sub>i</sub>²] = d<sub>k</sub>
<small>for independent entries with mean 0 and variance 1; dividing by √d<sub>k</sub> restores variance 1</small></div>
<div class="box stat"><div class="box-title">Real numbers, notebook section 2</div>20,000 random dot products: variance {k("var4")} at
d<sub>k</sub> = 4, {k("var64")} at 64, {k("var256")} at 256; after scaling, {k("var256_scaled")}. Without scaling, at d<sub>k</sub> = 256 the
largest of ten softmax weights averages {k("sat256_raw")} and {k("sat256_raw99")} % of rows give more than 0.99 to one word: the softmax
saturates, its gradients vanish, and learning stalls. With scaling: {k("sat256_scaled")}.</div>
</div>
<div>
<div class="box key"><div class="box-title">The hand-checkable example (notebook section 1)</div>Four words <i>rain, delayed, paddy,
sowing</i>, four made-up features each (weather, timing, crop, field work), d<sub>k</sub> = 4. The query of <i>sowing</i> asks for weather and
timing.
<table class="plain num"><thead><tr><th>sowing → </th><th>rain</th><th>delayed</th><th>paddy</th><th>sowing</th></tr></thead><tbody>
<tr><td>score q·k</td><td>9</td><td>6.5</td><td>2.5</td><td>8</td></tr>
<tr><td>÷ √4 = 2</td><td>4.5</td><td>3.25</td><td>1.25</td><td>4</td></tr>
<tr><td>weight (softmax)</td><td><b>{k("sow_top_w")}</b></td><td colspan="3">the rest, adding up to 1</td></tr>
</tbody></table>
<i>Sowing</i> takes about half of its new meaning from <i>rain</i>. Recompute it with a calculator, or edit the numbers in the
<a href="#c-qkv">C1 QKV calculator</a>.</div>
<div class="box try"><div class="box-title">Why &ldquo;soft&rdquo;?</div>A database lookup returns exactly one record. Attention returns a
<b>weighted blend of all values</b>; because the weights come from a softmax, the whole operation is differentiable, so the model can
learn W<sub>Q</sub>, W<sub>K</sub> and W<sub>V</sub> by gradient descent. The <a href="#c-scale">C2 explorer</a> shows what √d<sub>k</sub> does.</div>
</div></div>
{miscon("The softmax turns each score into a probability on its own.", "The softmax normalises a whole <b>row</b> of scores (one query against all keys): each weight depends on all the other scores in the row. And an attention weight shows where a head looks, not why the model decides.")}
{F("self_attention", "Self-attention: Q, K, V → scores → softmax → weighted values")}
</section>

<section id="t-mha">
<h2>A5 · Multi-head attention, masks and cross-attention</h2>
<p>Take the sentence <i>&ldquo;The farmer left the field and turned left at the canal.&rdquo;</i> To understand the first <i>left</i>, a word
must know who left (<i>farmer</i>) and what was left (<i>field</i>); the second <i>left</i> belongs with <i>turned</i>, a direction. One
attention pattern per word cannot hold all of these at once, so the model runs several <b>heads</b> side by side, each free to learn
its own pattern. (This sentence is an illustration; the notebook finds a real DistilBERT head, layer {k("L_prev")} head {k("H_prev")},
that puts {k("prev_w")} of each token's attention on the previous token.)</p>
<div class="grid2">
<div>
<div class="formula">head<sub>i</sub> = Attention(XW<sub>Q</sub><sup>(i)</sup>, XW<sub>K</sub><sup>(i)</sup>, XW<sub>V</sub><sup>(i)</sup>), &nbsp; d<sub>k</sub> = d/h<br>
MultiHead(X) = Concat(head<sub>1</sub>, …, head<sub>h</sub>) W<sub>O</sub>
<small>shapes: (n, d) → h × (n, d/h) → (n, d) → × W<sub>O</sub> (d × d) → (n, d). Parameters: 4d² + 4d with biases,
{k("mha512")} at d = 512 and {k("mha768")} at d = 768 (12 heads of 64 in DistilBERT)</small></div>
<div class="box key"><div class="box-title">Masks: who may look at whom</div><b>Causal mask</b> (decoders): before the softmax, every score of
a token with a <i>later</i> token is set to −∞; exp(−∞) = 0, so those weights vanish. The masked cells form the upper triangle. A token
still sees <b>all</b> earlier tokens, not only the previous one. <b>Padding mask</b>: sentences in a batch are padded to equal length with
[PAD]; its columns get −∞ too, so no real word attends to padding.</div>
</div>
<div>
<div class="box stat"><div class="box-title">Cross-attention (encoder-decoder)</div>In translation the decoder has a second attention layer
whose <b>queries come from the decoder</b> (the Kannada written so far) and whose <b>keys and values come from the encoder</b> (the English
sentence). This is how NLLB-200, in notebook section 14, looks back at the English advisory while it writes Kannada.</div>
<table class="plain"><thead><tr><th>Attention layer</th><th>Q from</th><th>K, V from</th><th>Mask</th></tr></thead><tbody>
<tr><td>encoder self-attention</td><td>source tokens</td><td>source tokens</td><td>padding only</td></tr>
<tr><td>decoder self-attention</td><td>target so far</td><td>target so far</td><td>causal + padding</td></tr>
<tr><td>decoder cross-attention</td><td>target so far</td><td>encoder output</td><td>padding of the source</td></tr>
</tbody></table>
</div></div>
{miscon("The decoder's second attention layer is another self-attention.", "It is <b>cross-attention</b>: queries from the decoder, keys and values from the encoder. And during training a decoder is fed the <b>true</b> previous tokens (teacher forcing), so all positions are learnt in parallel.")}
{F("multihead", "Multi-head attention: split, attend in parallel, concatenate, mix")}
</section>

<section id="t-block">
<h2>A6 · The Transformer block: attention + feed-forward, with residuals and normalisation</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>A block has two parts. <b>Attention</b> lets tokens exchange information. A
<b>feed-forward network</b> then processes each token on its own: it widens the vector to d<sub>ff</sub> = 4d, applies a non-linearity
(ReLU in 2017, GELU in BERT, SwiGLU in many LLMs) and narrows it back. Around each part, a <b>residual connection</b> adds the input to the
output (He et al. 2016), so information and gradients can pass straight through, and <b>LayerNorm</b> (Ba et al. 2016) rescales each token
vector. The output has the same shape as the input, so blocks are stacked: 6 in DistilBERT, 12 in BERT-base, dozens in LLMs.</div>
<div class="formula">post-norm (2017, BERT, DistilBERT): &nbsp; x ← LN(x + Sublayer(x))<br>pre-norm (GPT-2, modern LLMs): &nbsp; x ← x + Sublayer(LN(x))
<small>pre-norm trains more stably in deep stacks (Xiong et al. 2020); many LLMs also replace LayerNorm by RMSNorm</small></div>
<div class="formula">FFN(x) = W<sub>2</sub> GELU(W<sub>1</sub>x + b<sub>1</sub>) + b<sub>2</sub>, &nbsp; W<sub>1</sub>: 4d × d, W<sub>2</sub>: d × 4d</div>
</div>
<div>
<div class="box stat"><div class="box-title">≈ 12d² parameters per layer: checked on DistilBERT (notebook 7, 9)</div>
<table class="plain num"><thead><tr><th>Part</th><th>formula</th><th>d = 768</th></tr></thead><tbody>
<tr><td>attention W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub>, W<sub>O</sub></td><td>4d² + 4d</td><td>2,362,368</td></tr>
<tr><td>feed-forward d → 4d → d</td><td>8d² + 5d</td><td>4,722,432</td></tr>
<tr><td>two LayerNorms</td><td>4d</td><td>3,072</td></tr>
<tr><td><b>one layer</b> (12d² = {k("twelve_d2")})</td><td>12d² + 13d</td><td><b>{k("db_layer_real")}</b></td></tr>
</tbody></table>
The real model matches the formula exactly; with 6 layers and the embeddings, DistilBERT has <b>{k("db_total_real")}</b> parameters.
The feed-forward part is {k("ffn_share")} % of each layer.</div>
<table class="plain wide"><thead><tr><th>per layer</th><th>work</th><th>steps that must wait</th><th>path between two words</th></tr></thead><tbody>
<tr><td>self-attention</td><td style="white-space:nowrap">O(n² · d)</td><td>O(1)</td><td>1</td></tr>
<tr><td>recurrent layer</td><td style="white-space:nowrap">O(n · d²)</td><td>O(n)</td><td>up to n</td></tr>
</tbody></table>
</div></div>
<div class="grid2">
<div class="box try"><div class="box-title">The real advantages</div>Attention is cheaper than a recurrent layer only while n &lt; d (here 768
tokens); at 32,768 tokens it does {k("cost_ratio_32k")} times more work. Its advantages are <b>parallel training</b> (every position at
once) and a <b>path of length 1</b> between any two words, so long-range links are easy to learn.</div>
{miscon("Transformers can read text of any length.", "Every layer compares every pair of tokens, so memory and time grow with n². Each model has a fixed context window (512 tokens for BERT, 1,024 for GPT-2, hundreds of thousands of tokens or more for 2025-26 LLMs); longer text must be cut or retrieved.")}
</div>
{F("encoder_block", "One Transformer encoder block (post-norm, as in BERT and DistilBERT)")}
</section>

<section id="t-fam">
<h2>A7 · Three families and their training objectives</h2>
<table class="plain wide"><thead><tr><th>Family</th><th>Attention</th><th>Pretraining objective</th><th>Examples</th><th>Agricultural uses</th></tr></thead><tbody>
<tr><td><b>Encoder only</b></td><td>full, both directions</td><td><b>masked language modelling</b>: hide about 15 % of the tokens, predict them from both sides</td><td>BERT, RoBERTa, DistilBERT, MuRIL, IndicBERT, bge (embeddings)</td><td>route farmer queries to the right expert; tag crop, pest and dose in reports; semantic search of abstracts</td></tr>
<tr><td><b>Decoder only</b></td><td>causal</td><td><b>next-token prediction</b>: L = −Σ<sub>t</sub> log p(x<sub>t</sub> | x<sub>&lt;t</sub>)</td><td>GPT-2, GPT-3, Llama, Qwen, Gemma, Mistral, DeepSeek</td><td>draft replies and summaries, extract fields into tables, chat assistants with retrieval</td></tr>
<tr><td><b>Encoder-decoder</b></td><td>encoder full; decoder causal + cross</td><td>source → target: L = −Σ<sub>t</sub> log p(y<sub>t</sub> | y<sub>&lt;t</sub>, x); T5 also fills masked spans</td><td>T5, BART, NLLB-200, IndicTrans2, Whisper (speech)</td><td>translate advisories into Kannada and Hindi; summarise reports; speech to text for voice queries</td></tr>
</tbody></table>
<div class="grid2">
<div class="box stat"><div class="box-title">What an encoder learnt (notebook 11-12)</div>DistilBERT fills <i>&ldquo;Drip [MASK] saves water in
sugarcane&rdquo;</i> with <b>{k("fm_drip_word")}</b> ({k("fm_drip_p")}), but for <i>&ldquo;Farmers in Karnataka grow [MASK] in the kharif
season&rdquo;</i> it says <b>{k("fm_kharif_word")}</b> ({k("fm_kharif_p")}). Its contextual vectors separate the two senses of <i>blast</i>:
cosine {k("cos_dd")} between two rice-disease uses, {k("cos_cross")} across disease and explosion, while the static input vector is identical.</div>
<div class="box key"><div class="box-title">Every task as text in, text out</div>GPT-2 (2019) showed that a decoder trained only on next-token
prediction can do some tasks zero-shot when the prompt describes them; GPT-3 (2020) showed few-shot learning from examples placed in the
prompt (in-context learning). The prompt specifies the task: the model computes p(output | input, task description). BERT's second
objective, next-sentence prediction, was later shown to be unnecessary (RoBERTa, Liu et al. 2019).</div>
</div>
{F("families", "Three families of Transformers, their training objectives and typical uses")}
</section>

<section id="t-gen">
<h2>A8 · Generating text: logits, temperature, decoding, loss and perplexity</h2>
<div class="grid2">
<div>
<div class="formula">p<sub>i</sub> = exp(z<sub>i</sub> / T) / Σ<sub>j</sub> exp(z<sub>j</sub> / T)
<small>z: one logit per vocabulary entry (50,257 for GPT-2); T &lt; 1 sharpens, T &gt; 1 flattens, T → 0 becomes greedy</small></div>
<table class="plain"><thead><tr><th>Decoding</th><th>What it does</th><th>Good for</th></tr></thead><tbody>
<tr><td><b>greedy</b></td><td>always the most probable token</td><td>exact, repeatable outputs (extraction); tends to repeat itself</td></tr>
<tr><td><b>beam search</b></td><td>keeps the B best partial sequences by total log-probability</td><td>translation and summarisation</td></tr>
<tr><td><b>top-k</b></td><td>sample among the k most probable tokens (Fan et al. 2018)</td><td>varied text with a safety cut-off</td></tr>
<tr><td><b>top-p</b> (nucleus)</td><td>sample among the smallest set whose probabilities reach p (Holtzman et al. 2020)</td><td>chat; adapts to how sure the model is</td></tr>
</tbody></table>
<div class="formula">loss = −log p(correct token), &nbsp; perplexity = exp(mean loss)
<small>perplexity 10 ≈ as unsure as choosing among 10 equally likely tokens</small></div>
</div>
<div>
<div class="box stat"><div class="box-title">Real numbers, notebook 6 and 13</div>Made-up logits for <i>&ldquo;Apply urea after …&rdquo;</i>:
<i>{k("greedy_word")}</i> gets {k("p_irr_t05")} at T = 0.5, {k("p_irr_t1")} at T = 1 and {k("p_irr_t2")} at T = 2; top-p = 0.9 keeps
{k("n_nucleus")} of 8 words. distilgpt2, given <i>&ldquo;The farmer checked the weather forecast and decided to&rdquo;</i>, gives its most likely
next token only {k("next_top_p")} and greedily writes <i>&ldquo;…{k("greedy_line")}&rdquo;</i>. Perplexity of a sensible farm sentence {k("ppl_good")},
of the same words scrambled {k("ppl_bad")}.</div>
<div class="box warn"><div class="box-title">Fluent is not true</div>A decoder writes the most likely continuation of the text, not a fact
it has looked up: distilgpt2 confidently invents a trip to the market from a forecast it never saw. Sampled outputs also change from run
to run unless the random seed is fixed; use greedy decoding (or T = 0) where an exact, repeatable answer matters.</div>
<div class="box try"><div class="box-title">Try it</div>The <a href="#c-gen">C4 explorer</a> steps through distilgpt2's real greedy
generation token by token, with the causal mask growing. The temperature widget is on the <a href="story.html">story page</a>.</div>
</div></div>
{F("generation_loop", "How a decoder writes: the generation loop")}
</section>

<section id="t-adapt">
<h2>A9 · Adapting a pretrained model: fine-tuning, LoRA, instruction tuning, RLHF, prompting and retrieval</h2>
<div class="grid2">
<div>
<div class="box key"><div class="box-title">In plain words</div>Nobody in a university trains a large model from scratch. Someone else
<b>pretrains</b> it on general text; we <b>adapt</b> it. With a few thousand labelled examples (farmer queries tagged by topic) we
<b>fine-tune</b> it: train a little more on our task. <b>LoRA</b> freezes the big weight matrices and trains two thin matrices beside each
one, so a laptop or a free GPU is enough. Chat assistants are made by <b>instruction tuning</b> (examples of good answers to requests) and
<b>preference tuning</b> (RLHF or DPO). Without any training we can still <b>prompt</b> well, or give the model our own documents to answer
from (<b>RAG</b>).</div>
<div class="formula">LoRA: W' = W + (α/r) · B A, &nbsp; B: d × r, &nbsp; A: r × k, &nbsp; r ≪ d
<small>for one 768 × 768 matrix with r = 8: 8 × (768 + 768) = 12,288 trainable numbers instead of 589,824 (2.1 %)</small></div>
<div class="formula">RLHF (InstructGPT): SFT → reward model from human rankings → PPO against the reward (with a KL penalty)<br>
DPO: learn directly from (preferred, rejected) answer pairs, no separate reward model</div>
</div>
<div>
<table class="plain"><thead><tr><th>Prompting style</th><th>Example for an extension officer</th></tr></thead><tbody>
<tr><td><b>zero-shot</b></td><td>&ldquo;Classify this farmer query as pest, disease, fertiliser, irrigation, market, scheme or weather: …&rdquo;</td></tr>
<tr><td><b>few-shot</b></td><td>the same, with three labelled example queries first (in-context learning)</td></tr>
<tr><td><b>chain-of-thought</b></td><td>&ldquo;… work out the crop, the stage and the symptom first, then give the label&rdquo; (Wei et al. 2022)</td></tr>
</tbody></table>
<div class="box stat"><div class="box-title">RAG: retrieval-augmented generation</div>Collect trusted documents (package of practices,
extension bulletins) → cut them into chunks → embed each chunk with an encoder → index the vectors → for a question, retrieve the closest
chunks → paste them into the prompt → generate an answer that cites them (Lewis et al. 2020). Even with long context windows, retrieval is
worth it for cost, freshness, citations and very large collections.</div>
{miscon("RAG removes hallucination.", "It reduces it. The answer is only as reliable as the retrieved passages, and the model can still misread or ignore them: check that every statement is supported by a cited passage.")}
</div></div>
{F("adaptation", "From a pretrained model to an agricultural tool")}
</section>

<section id="t-limits">
<h2>A10 · Limits, risks and Indian languages</h2>
<div class="grid2">
<div class="box warn"><div class="box-title">What can go wrong</div><ul>
<li><b>Hallucination</b>: fluent, confident, wrong text (wrong dose, non-existent scheme, invented citation) (Ji et al. 2023).</li>
<li><b>Context limits and n² cost</b>: long documents must be cut or retrieved; what is not in the context does not exist for the model.</li>
<li><b>Bias</b>: models repeat the patterns of their training text, which is mostly English, urban and from rich countries (Bender et al. 2021); local crops, practices and languages are under-represented (DistilBERT's <i>{k("fm_kharif_word")}</i> for kharif).</li>
<li><b>Privacy</b>: farmer names, phone numbers, land records and photos must not be pasted into a public chatbot; use local open models or anonymise.</li>
<li><b>Evaluation</b>: test on <b>your</b> data, with unseen phrasings, macro-F1 and a confusion matrix for classifiers, and faithfulness to sources for generated answers; a person signs off advice before it reaches farmers.</li></ul></div>
<div>
<div class="box bio"><div class="box-title">Indian languages</div>English-centric tokenizers waste tokens on (or cannot read) Indian scripts:
DistilBERT turns the Kannada test sentence into {k("kn_unk")} [UNK] of {k("kn_bert")} tokens. Models trained for Indian languages include
<b>IndicBERT</b> (AI4Bharat; Kakwani et al. 2020), <b>MuRIL</b> (Google; Khanuja et al. 2021), the translation models <b>IndicTrans2</b>
(AI4Bharat; Gala et al. 2023, all 22 scheduled languages) and <b>NLLB-200</b> (Meta; 200 languages including Kannada and Hindi), and the
Government of India's <b>Bhashini</b> platform for translation and speech services. Check every machine translation with a speaker,
especially crop names, doses and negations{_PADDY}.</div>
<div class="box teach"><div class="box-title">🎓 For the trainer</div>Close the theory by asking: &ldquo;Which family would you use to
(1) sort 10,000 helpline messages by topic, (2) translate an advisory into Kannada, (3) answer questions from the package of practices?&rdquo;
(encoder fine-tuned; encoder-decoder; decoder with retrieval). Then open the decision table at the end of the notebook.</div>
</div></div>
</section>
</div>
'''

PLAN = '''
<div class="grid2">
<table class="plain plan"><thead><tr><th>Minutes</th><th>Activity</th></tr></thead><tbody>
<tr><td colspan="2"><b>Theory (Part A), 30 minutes</b></td></tr>
<tr><td>3</td><td>A1 the RNN bottleneck and attention (flowchart, Play)</td></tr>
<tr><td>3</td><td>A2 tokens and subwords: the Kannada [UNK] table</td></tr>
<tr><td>3</td><td>A3 embeddings and positions; Part C · C3 clock-hand explorer</td></tr>
<tr><td>6</td><td>A4 self-attention with shapes; C1 QKV calculator on the <i>sowing</i> row; C2 √d<sub>k</sub> explorer</td></tr>
<tr><td>3</td><td>A5 multi-head attention, masks, cross-attention</td></tr>
<tr><td>3</td><td>A6 the block, 12d² parameters, n² cost</td></tr>
<tr><td>3</td><td>A7 three families and their objectives</td></tr>
<tr><td>3</td><td>A8 generation; C4 generation-loop explorer</td></tr>
<tr><td>2</td><td>A9 fine-tuning, LoRA, RLHF/DPO, prompting, RAG</td></tr>
<tr><td>1</td><td>A10 limits and Indian languages</td></tr>
<tr><td colspan="2"><b>Practical (Part B), 30 minutes</b></td></tr>
<tr><td>2</td><td>Start Python in the browser (or open the notebook in Colab)</td></tr>
<tr><td>11</td><td>Sections 1-4: attention by hand, √d<sub>k</sub>, heads, causal mask (Exercises 1-2)</td></tr>
<tr><td>7</td><td>Sections 5-7: positions, decoding, parameter counts (Exercises 3-4)</td></tr>
<tr><td>8</td><td>Sections 8-14 (real models, saved outputs or live in Colab): Kannada tokens, DistilBERT parameters, one attention head, fill-mask, <i>blast</i>, distilgpt2, NLLB</td></tr>
<tr><td>2</td><td>Decision table: which family for which task; quiz</td></tr>
</tbody></table>
<div>
<div class="box key"><div class="box-title">Learning outcomes</div><ol class="outcomes">
<li>Explain why RNN translators struggled (sequential steps, vanishing gradients, the one-vector bottleneck) and how attention removed the bottleneck.</li>
<li>Describe subword tokenisation and predict its consequences for cost and for Kannada or Hindi text.</li>
<li>Compute self-attention by hand: Q, K, V, QKᵀ, the √d<sub>k</sub> scaling, the row-wise softmax and Z = AV, with the shape of every matrix.</li>
<li>Explain multi-head attention, causal and padding masks, cross-attention, residuals, LayerNorm and the feed-forward network, and count the parameters of a layer (≈ 12d²).</li>
<li>Choose between encoder, decoder and encoder-decoder models for an agricultural task, and between fine-tuning, LoRA, prompting and retrieval.</li>
<li>Control generation (temperature, greedy, beam, top-k, top-p) and read loss and perplexity.</li>
<li>Name the main limits (hallucination, context, bias, privacy, evaluation) and the open models for Indian languages.</li></ol></div>
<div class="box teach"><div class="box-title">🎓 How to run this session</div>
Project the page. In the theory half, press <b>Play</b> on each flowchart while you talk, and open the Part C explorers at the points
marked in the plan: they need no Python. Do the <i>sowing</i> row of A4 on the board with a calculator before showing C1. At the start of
the practical ask everyone to press <b>Start Python now</b> (the first start takes up to a minute); Part 1 of the notebook runs in the
browser in a few seconds. Part 2 needs PyTorch: walk through its saved outputs on the page, and let participants with a laptop run it in
Colab (the first run downloads about 3 GB of models). If time is short, skip sections 3 and 7 and Exercise 4.</div>
</div></div>
'''


def _results():
    if not K1:
        return "{}"
    return json.dumps({"k1": K1}, ensure_ascii=False).replace("</", "<\\/")


EXTRA_TITLE = "Interactive explorers"
EXTRA_TOC = [("c-qkv", "C1 · QKV step-through calculator"), ("c-scale", "C2 · Why divide by √d_k"),
             ("c-pe", "C3 · Positional-encoding clocks"), ("c-gen", "C4 · Causal mask and generation loop")]
EXTRA = f'''
<section class="part s2" id="explorer"><div class="part-head"><span class="tag">Part C</span><h1>Interactive explorers</h1></div>
<p class="part-sub">These run in your browser without Python. Their data were computed in Python when the page was built
(scripts/s2_make_data.py); the C1 arithmetic is checked against NumPy every time the page is tested.</p>
<script>window.S2_RESULTS = {_results()};</script>

<h2 id="c-qkv">C1 · QKV step-through calculator</h2>
<p>The four words and the weights of notebook section 1. Edit any number, or pick a preset, and follow the four steps: scores, scaling
(and an optional causal mask), the row-wise softmax, and the weighted values. The box below the charts writes out the arithmetic for
the word you choose.</p>
<div class="controls"><label>preset <select id="c1-preset"></select></label>
<label><input type="checkbox" id="c1-scale" checked> divide by √d<sub>k</sub></label>
<label><input type="checkbox" id="c1-causal"> causal mask</label>
<label>explain the row of <select id="c1-row"></select></label></div>
<div class="mats" id="c1-mats"></div>
<div class="grid2"><div id="c1a" class="plot" style="height:302px"></div><div id="c1b" class="plot" style="height:302px"></div></div>
<div class="grid2"><div id="c1c" class="plot" style="height:302px"></div><div id="c1d" class="plot" style="height:302px"></div></div>
<pre class="arith" id="c1-arith"></pre><p class="stats" id="c1-stats"></p>

<h2 id="c-scale">C2 · Why divide by √d<sub>k</sub>: scores and softmax sharpness</h2>
<p>Random queries and keys with unit-variance entries (NumPy, seed 42). Move d<sub>k</sub>: the unscaled dot products spread out as
√d<sub>k</sub>, and a softmax over such scores gives nearly all the weight to one key. The scaled scores keep the same spread for every
d<sub>k</sub>.</p>
<div class="controls"><label class="grow">d<sub>k</sub> <input id="c2-dk" type="range" min="0" max="9" step="1" value="6"> <span id="c2-dk-val">64</span></label></div>
<div class="grid2"><div id="c2a" class="plot" style="height:322px"></div><div id="c2b" class="plot" style="height:322px"></div></div>
<div id="c2c" class="plot" style="height:282px;margin-top:14px"></div><p class="stats" id="c2-stats"></p>

<h2 id="c-pe">C3 · Positional encoding: clock hands and the PE matrix</h2>
<p>Each pair of embedding dimensions (2i, 2i + 1) is a clock hand at angle pos · ω<sub>i</sub>: its sine goes into dimension 2i and its
cosine into 2i + 1. Up to eight pairs are drawn, from the fastest to the slowest. Right: how similar the position vector is to that of
every other position.</p>
<div class="controls"><label class="grow">model width d <input id="c3-d" type="range" min="8" max="128" step="8" value="64"> <span id="c3-d-val">64</span></label>
<label class="grow">position <input id="c3-pos" type="range" min="0" max="99" step="1" value="7"> <span id="c3-pos-val">7</span></label></div>
<div id="c3-clocks"></div>
<div class="grid2"><div id="c3a" class="plot" style="height:342px"></div><div id="c3b" class="plot" style="height:342px"></div></div><p class="stats" id="c3-stats"></p>

<h2 id="c-gen">C4 · The causal mask and the generation loop, token by token</h2>
<p>A real run of distilgpt2 (greedy decoding, CPU) on the notebook's prompt. Each press of <b>Next token</b> appends the most probable
token. Left: the model's real attention (mean of its 12 heads) for the text so far; grey cells are masked (−∞): no token may look at a
later one. Right: the five most probable next tokens at this step.</p>
<div class="controls"><button class="btn ghost" id="c4-back" type="button">◀ Back</button><button class="btn ghost" id="c4-next" type="button">Next token ▶</button>
<button class="btn" id="c4-play" type="button">⏵ Play</button><button class="btn ghost" id="c4-reset" type="button">Reset</button>
<label>attention of the <select id="c4-layer"><option value="first">first</option><option value="last">last</option></select> layer</label>
<span id="c4-count"></span></div>
<div class="gen-text" id="c4-text"></div>
<div class="grid2"><div id="c4a" class="plot" style="height:482px"></div><div id="c4b" class="plot" style="height:482px"></div></div><p class="stats" id="c4-stats"></p>
<div class="box warn"><div class="box-title">Read with care</div>Attention maps are averages over heads of one small, old model on one
sentence. They show where the model looks, not why it chooses a word; and the generated sentence is invented.</div>
</section>
'''

DATA_FILES = []
PACKAGES = ["numpy", "pandas", "matplotlib"]
MICROPIP = []
SCRIPTS = ["s2_data.js", "s2_flows.js", "s2_explorer.js"]
GA = ("GA_Session2_Transformers.png", "Graphical abstract, Session 2: attention by hand, why divide by the square root of d_k, the block, and the three model families on real outputs. Click for the full-size PNG.")
FILES_TABLE = [
    ("s2_agri_sentences.csv", "Six short agricultural sentences typed for this course (English, Kannada, Hindi) used in notebook "
                              "section 8 to compare the tokenizers of DistilBERT and NLLB-200. Columns: id, language, sentence."),
]
REFERENCES = '''
<li>Bengio Y., Simard P., Frasconi P. (1994) Learning long-term dependencies with gradient descent is difficult. <em>IEEE Trans Neural Netw</em> 5: 157-166.</li>
<li>Hochreiter S., Schmidhuber J. (1997) Long short-term memory. <em>Neural Computation</em> 9: 1735-1780.</li>
<li>Sutskever I., Vinyals O., Le Q.V. (2014) Sequence to sequence learning with neural networks. <em>NeurIPS</em> 27. Cho K. et al. (2014) Learning phrase representations using RNN encoder-decoder for statistical machine translation. <em>EMNLP 2014</em>.</li>
<li>Bahdanau D., Cho K., Bengio Y. (2015) Neural machine translation by jointly learning to align and translate. <em>ICLR 2015</em>.</li>
<li>Vaswani A. et al. (2017) Attention is all you need. <em>NeurIPS</em> 30.</li>
<li>He K., Zhang X., Ren S., Sun J. (2016) Deep residual learning for image recognition. <em>CVPR 2016</em>. Ba J.L., Kiros J.R., Hinton G.E. (2016) Layer normalization. arXiv:1607.06450.</li>
<li>Xiong R. et al. (2020) On layer normalization in the Transformer architecture. <em>ICML 2020</em>.</li>
<li>Schuster M., Nakajima K. (2012) Japanese and Korean voice search. <em>ICASSP 2012</em> (WordPiece). Sennrich R., Haddow B., Birch A. (2016) Neural machine translation of rare words with subword units. <em>ACL 2016</em> (BPE). Kudo T., Richardson J. (2018) SentencePiece. <em>EMNLP 2018, system demonstrations</em>.</li>
<li>Petrov A., La Malfa E., Torr P.H.S., Bibi A. (2023) Language model tokenizers introduce unfairness between languages. <em>NeurIPS</em> 36.</li>
<li>Su J. et al. (2024) RoFormer: enhanced Transformer with rotary position embedding. <em>Neurocomputing</em> 568: 127063.</li>
<li>Devlin J., Chang M.-W., Lee K., Toutanova K. (2019) BERT: pre-training of deep bidirectional Transformers for language understanding. <em>NAACL 2019</em>. Liu Y. et al. (2019) RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692.</li>
<li>Sanh V., Debut L., Chaumond J., Wolf T. (2019) DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.</li>
<li>Radford A. et al. (2019) Language models are unsupervised multitask learners. OpenAI technical report (GPT-2). Brown T. et al. (2020) Language models are few-shot learners. <em>NeurIPS</em> 33 (GPT-3).</li>
<li>Raffel C. et al. (2020) Exploring the limits of transfer learning with a unified text-to-text Transformer. <em>JMLR</em> 21(140): 1-67 (T5).</li>
<li>NLLB Team (2022) No Language Left Behind: scaling human-centered machine translation. arXiv:2207.04672.</li>
<li>Fan A., Lewis M., Dauphin Y. (2018) Hierarchical neural story generation. <em>ACL 2018</em> (top-k sampling). Holtzman A. et al. (2020) The curious case of neural text degeneration. <em>ICLR 2020</em> (nucleus sampling).</li>
<li>Clark K., Khandelwal U., Levy O., Manning C.D. (2019) What does BERT look at? An analysis of BERT's attention. <em>BlackboxNLP 2019</em>.</li>
<li>Hu E.J. et al. (2022) LoRA: low-rank adaptation of large language models. <em>ICLR 2022</em>.</li>
<li>Christiano P. et al. (2017) Deep reinforcement learning from human preferences. <em>NeurIPS</em> 30. Schulman J. et al. (2017) Proximal policy optimization algorithms. arXiv:1707.06347. Ouyang L. et al. (2022) Training language models to follow instructions with human feedback. <em>NeurIPS</em> 35. Rafailov R. et al. (2023) Direct preference optimization. <em>NeurIPS</em> 36.</li>
<li>Wei J. et al. (2022) Chain-of-thought prompting elicits reasoning in large language models. <em>NeurIPS</em> 35.</li>
<li>Lewis P. et al. (2020) Retrieval-augmented generation for knowledge-intensive NLP tasks. <em>NeurIPS</em> 33.</li>
<li>Ji Z. et al. (2023) Survey of hallucination in natural language generation. <em>ACM Computing Surveys</em> 55(12): 248. Bender E.M., Gebru T., McMillan-Major A., Shmitchell S. (2021) On the dangers of stochastic parrots. <em>FAccT 2021</em>.</li>
<li>Kakwani D. et al. (2020) IndicNLPSuite: monolingual corpora, evaluation benchmarks and pre-trained multilingual language models for Indian languages. <em>Findings of EMNLP 2020</em>. Khanuja S. et al. (2021) MuRIL: multilingual representations for Indian languages. arXiv:2103.10730. Gala J. et al. (2023) IndicTrans2. <em>Transactions on Machine Learning Research</em>.</li>
<li>Wolf T. et al. (2020) Transformers: state-of-the-art natural language processing. <em>EMNLP 2020, system demonstrations</em>. Open-source tools: PyTorch, Hugging Face Transformers, NumPy, pandas, matplotlib; Pyodide (in-browser Python); Plotly.js.</li>
'''


def glance(keys):
    a = keys.get("1", {})
    if not a:
        return ""
    return f'''<div class="glance">
 <div class="stat-tile"><div class="num">{a["db_total_m"]} M</div><div class="lbl">parameters in DistilBERT, checked against the formula: {a["db_layer_real"]} per layer ≈ 12d² = {a["twelve_d2"]} (d = 768), plus the embeddings</div></div>
 <div class="stat-tile"><div class="num">{a["kn_bert"]} vs {a["kn_nllb"]} tokens</div><div class="lbl">the same Kannada sentence in DistilBERT ({a["kn_unk"]} of them [UNK], unreadable) and NLLB-200</div></div>
 <div class="stat-tile"><div class="num">{a["var256"]} → {a["var256_scaled"]}</div><div class="lbl">variance of q·k at d<sub>k</sub> = 256 before and after dividing by √d<sub>k</sub>; unscaled, the softmax gives {a["sat256_raw"]} to its top word on average</div></div>
 <div class="stat-tile"><div class="num">cos {a["cos_dd"]} vs {a["cos_cross"]}</div><div class="lbl">contextual vectors of <i>blast</i>: two rice-disease uses vs disease against explosion (the static vector is identical)</div></div>
 <div class="stat-tile"><div class="num">&ldquo;{a["fm_kharif_word"]}&rdquo;</div><div class="lbl">DistilBERT's top answer ({a["fm_kharif_p"]}) for the crop grown in the kharif season in Karnataka: a general model is not an agronomist</div></div>
 <div class="stat-tile"><div class="num">{a["ppl_good"]} vs {a["ppl_bad"]}</div><div class="lbl">distilgpt2 perplexity of a sensible farm sentence vs the same words scrambled</div></div>
</div>'''
