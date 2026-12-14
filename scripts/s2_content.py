"""Session 2 · Transformers: practical notebook (Part B).

NB1  Transformers hands-on (≈ 30 min): attention, scaling, heads, masks, positions and decoding with NumPy (runs in the
     browser), then the real models DistilBERT, distilgpt2 and NLLB-200 (HEAVY cells, run in Colab or Jupyter).

The toy matrices of section 1 are defined once here (TOY) and reused by scripts/s2_make_data.py, so the Part C QKV
explorer and the notebook use exactly the same numbers.
"""
from shared import C, FLOW, HEAVY, I, M, PAGES, SETUP, TEACH, X

META = {"ho": "s2", "label": "Session 2", "title": "Transformers: how attention lets a model read in context",
        "page": "transformers.html",
        "data_note": "No data set: the NumPy part uses small numbers you can check by hand; the real-model part uses a few "
                     "agricultural sentences typed for this course (`s2_agri_sentences.csv`, English, Kannada and Hindi) and the "
                     "open models DistilBERT (distilbert-base-uncased), distilgpt2 and NLLB-200 (facebook/nllb-200-distilled-600M) "
                     "from the Hugging Face Hub."}

# Toy example of section 1: four words, four made-up features each (hand-checkable numbers)
TOY = {
    "tokens": ["rain", "delayed", "paddy", "sowing"],
    "features": ["weather", "timing", "crop", "field work"],
    "X": [[2, 1, 0, 0], [0, 2, 0, 1], [0, 0, 2, 1], [1, 1, 1, 2]],
    "W_Q": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 0]],
    "W_K": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.5, 1]],
    "W_V": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
}


def _np(name):
    rows = ",\n              ".join("[" + ", ".join(f"{v:g}" for v in r) + "]" for r in TOY[name])
    return f"np.array([{rows}], dtype=float)"


NOTEBOOKS = {}
KEYS = {}
CHECKS = {}

TOY_CELL = '''
# The four words of our sentence and a made-up 4-number embedding for each (features: weather, timing, crop, field work)
toy_tokens = ["rain", "delayed", "paddy", "sowing"]
toy_features = ["weather", "timing", "crop", "field work"]
X = __X__
# Three weight matrices (a real model LEARNS these; here they are chosen so you can follow the arithmetic)
W_Q = __WQ__     # last row: 'field work' makes a word look for weather and timing
W_K = __WK__
W_V = __WV__     # identity: each word passes on its own features
print("X is", X.shape, "= n tokens x d features;  W_Q, W_K, W_V are", W_Q.shape)
pd.DataFrame(X, index=toy_tokens, columns=toy_features)
'''.replace("__X__", _np("X")).replace("__WQ__", _np("W_Q")).replace("__WK__", _np("W_K")).replace("__WV__", _np("W_V"))

# ==================================================================================================== NB1
NOTEBOOKS["1"] = dict(
    file="S2_NB1_Transformers_Hands_On", title="Transformers hands-on: attention by hand, then real models",
    parts="≈ 30 min · attention, √d_k, heads, masks, positions, decoding, DistilBERT, distilgpt2, NLLB",
    intro="""
A farmer types *"rain delayed paddy sowing"* into a helpline chat. How does a Transformer decide that *sowing* should
listen to *rain* and *delayed*? **Part 1** (sections 1-7) rebuilds every step with NumPy on numbers small enough to check
with a calculator: it runs **here in your browser**. **Part 2** (sections 8-14) opens real models (DistilBERT, distilgpt2 and
NLLB-200): these cells need PyTorch, so they run in Colab or Jupyter, and their saved outputs are shown on the page.
The live attention heatmaps, fill-in-the-blank, search and temperature widgets are on the [story page](story.html).
""",
    cells=[
        SETUP(),
        M("# Part 1 · The maths, step by step (runs in your browser)"),
        M("## 1 · Attention by hand: four words, four numbers each"),
        M("""
Every word (token) enters as a row of numbers, its **embedding**. Real models use 768 or more numbers per token; we use
**d = 4** made-up features so every step can be checked by hand. The rows are stacked into a matrix **X** of shape
n × d = 4 × 4. Three weight matrices turn X into **queries** (what each word is looking for), **keys** (the label each word
shows to others) and **values** (what each word passes on): Q = XW<sub>Q</sub>, K = XW<sub>K</sub>, V = XW<sub>V</sub>.
"""),
        FLOW("self_attention_nb", "Self-attention in six steps (the cells below follow it)"),
        C(TOY_CELL),
        C('''
# Step 1: project X into queries, keys and values (each n x d_k = 4 x 4)
Q, K, V = X @ W_Q, X @ W_K, X @ W_V
d_k = K.shape[1]
dims = [f"dim {j + 1}" for j in range(d_k)]
for label, mat in [("Q = X W_Q   (what each word is looking for)", Q),
                   ("K = X W_K   (the label each word shows)", K),
                   ("V = X W_V   (what each word passes on)", V)]:
    print(label)
    print(pd.DataFrame(mat, index=toy_tokens, columns=dims).to_string(), "\\n")
'''),
        M("""
Next, every query is compared with every key by a **dot product**: one number per pair, collected in the n × n score
matrix QKᵀ. The scores are divided by √d<sub>k</sub> = 2 and turned into weights by a **softmax along each row**, so every row
is a set of positive weights that add up to 1. Finally each word's output is the weighted average of the value rows: Z = AV.
"""),
        C('''
def softmax_rows(S):
    """Softmax along each row: positive weights that add up to 1 in every row."""
    S = S - S.max(axis=1, keepdims=True)        # subtracting the row maximum changes nothing but avoids overflow
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)

scores = Q @ K.T                 # step 2: n x n, row = the word asking, column = the word looked at
scaled = scores / np.sqrt(d_k)   # step 3: divide by sqrt(d_k) = 2
A = softmax_rows(scaled)         # step 4: attention weights
Z = A @ V                        # step 5: new representation of every word (n x d_k)
table = lambda mat, cols=toy_tokens: pd.DataFrame(mat, index=toy_tokens, columns=cols).round(3)
print("scores = Q K^T");            print(table(scores), "\\n")
print("scaled = scores / sqrt(4)"); print(table(scaled), "\\n")
print("A = softmax of each row");   print(table(A))
print("row sums of A:", A.sum(axis=1).round(6), "\\n")
print("Z = A V   (one new 4-number vector per word)"); print(table(Z, dims))
'''),
        M("""
Check one row by hand: the row of **sowing**. Each weight is exp(scaled score) divided by the sum of the four exp values;
the output vector is the weighted sum of the four value rows.
"""),
        C('''
i_sow = toy_tokens.index("sowing")
row_scaled = scaled[i_sow]
w_hand = np.exp(row_scaled) / np.exp(row_scaled).sum()
z_hand = sum(w_hand[j] * V[j] for j in range(len(toy_tokens)))
for j, t in enumerate(toy_tokens):
    print(f"sowing -> {t:8s} score {scores[i_sow, j]:5.2f} / 2 = {row_scaled[j]:5.3f}   exp = {np.exp(row_scaled[j]):7.3f}   weight = {w_hand[j]:.3f}")
print("sum of exp =", round(np.exp(row_scaled).sum(), 3), "| weights add up to", round(w_hand.sum(), 6))
print("z_sowing by hand:", z_hand.round(3), "| from Z = A V:", Z[i_sow].round(3))
sow_top = toy_tokens[int(np.argmax(A[i_sow]))]
sow_top_w = float(A[i_sow].max())
sow_second = toy_tokens[int(np.argsort(A[i_sow])[-2])]

fig, ax = plt.subplots(figsize=(5.2, 4.2))
im = ax.imshow(A, cmap="Greens", vmin=0, vmax=1)
for r in range(4):
    for c in range(4):
        ax.text(c, r, f"{A[r, c]:.2f}", ha="center", va="center", color="white" if A[r, c] > 0.5 else "black")
ax.set_xticks(range(4), toy_tokens); ax.set_yticks(range(4), toy_tokens)
ax.set_xlabel("word looked at (key)"); ax.set_ylabel("word asking (query)"); ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.046)
plt.show()
'''),
        I("""
The word **sowing** puts **{{sow_top_w}}** of its attention on **{{sow_top}}** and the next largest share on
**{{sow_second}}** itself: its query (field work → look for weather and timing) matches the key of *rain* best. The by-hand
row and the matrix result agree to every digit. Every row of A sums to 1, so each output row of Z is a **weighted average**
of the value rows: a soft lookup in which every word answers, some louder than others.
"""),
        TEACH("""
Do the *sowing* row on the board with a calculator before running the cell: scores 9, 6.5, 2.5, 8 → halve → exp → divide by
the sum. Then point to the KVK helpdesk analogy: the farmer's question is the query, the titles on the card file are the
keys, the card contents are the values, and *everyone answers, weighted by relevance*.
"""),
        X("Exercise 1 · What if we skip the √d_k?",
          "Recompute the attention weights **without** dividing by √d<sub>k</sub> (use `scores` instead of `scaled`). "
          "How large is the biggest weight in the *sowing* row now? Is the attention sharper or flatter?",
          '''
A_noscale = softmax_rows(____)
print("sowing row, no scaling:", A_noscale[i_sow].round(3))
print("sowing row, scaled    :", A[i_sow].round(3))
''', '''
A_noscale = softmax_rows(scores)
print("sowing row, no scaling:", A_noscale[i_sow].round(3))
print("sowing row, scaled    :", A[i_sow].round(3))
print(f"largest weight: {A_noscale[i_sow].max():.3f} without scaling vs {A[i_sow].max():.3f} with scaling")
# Without scaling the scores are twice as far apart, so the softmax is sharper: 'rain' takes more of the weight.
'''),
        M("## 2 · Why divide by √d<sub>k</sub>?"),
        M("""
If the entries of a query and a key are independent with mean 0 and variance 1, their dot product
q·k = q<sub>1</sub>k<sub>1</sub> + … + q<sub>d<sub>k</sub></sub>k<sub>d<sub>k</sub></sub> is a sum of d<sub>k</sub> terms, each of variance 1, so
**Var(q·k) = d<sub>k</sub>**. With d<sub>k</sub> = 64 the scores spread over roughly ±16, and the softmax of such scores puts almost all
weight on one word (it **saturates**), which also makes its gradients tiny during training. Dividing by √d<sub>k</sub> brings
the variance back to 1. We check both claims with random numbers.
"""),
        C('''
rng = np.random.default_rng(42)
var_rows = []
for dk in [4, 16, 64, 256]:
    q = rng.standard_normal((20000, dk))
    k = rng.standard_normal((20000, dk))
    dots = (q * k).sum(axis=1)                       # 20,000 random dot products q.k
    var_rows.append({"d_k": dk, "variance of q.k": dots.var(), "sd of q.k": dots.std(),
                     "variance of q.k / sqrt(d_k)": (dots / np.sqrt(dk)).var()})
var_table = pd.DataFrame(var_rows).set_index("d_k")
var_table.round(2)
'''),
        C('''
# What the softmax does with unscaled and scaled scores: one query against 10 keys, 2,000 times for each d_k
n_keys = 10
sat_rows = []
for dk in [4, 16, 64, 256]:
    q = rng.standard_normal((2000, 1, dk))
    k = rng.standard_normal((2000, n_keys, dk))
    raw = (q * k).sum(axis=2)                        # 2,000 rows of 10 scores
    top_raw = softmax_rows(raw).max(axis=1)
    top_scaled = softmax_rows(raw / np.sqrt(dk)).max(axis=1)
    sat_rows.append({"d_k": dk, "largest weight, unscaled": top_raw.mean(), "largest weight, scaled": top_scaled.mean(),
                     "rows with one weight > 0.99, unscaled (%)": 100 * (top_raw > 0.99).mean(),
                     "rows with one weight > 0.99, scaled (%)": 100 * (top_scaled > 0.99).mean()})
sat_table = pd.DataFrame(sat_rows).set_index("d_k")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(sat_table.index, sat_table["largest weight, unscaled"], "o-", color="#B03A2E", label="softmax(q.k): unscaled")
ax.plot(sat_table.index, sat_table["largest weight, scaled"], "o-", color="#1F7A6E", label="softmax(q.k / sqrt(d_k)): scaled")
ax.axhline(1 / n_keys, ls=":", color="grey", label="uniform (1/10)")
ax.set_xscale("log", base=2); ax.set_xlabel("d_k (log scale)"); ax.set_ylabel("average largest weight in a row")
ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
plt.show()
sat_table.round(3)
'''),
        I("""
The variance of q·k grows with d<sub>k</sub>: {{var4}} at d<sub>k</sub> = 4, {{var64}} at 64 and {{var256}} at 256, as the formula
Var = d<sub>k</sub> predicts; after dividing by √d<sub>k</sub> it is about 1 for every d<sub>k</sub> (here {{var256_scaled}} at 256).
Without scaling, at d<sub>k</sub> = 256 the largest of 10 weights averages **{{sat256_raw}}** and **{{sat256_raw99}} %** of rows give
more than 0.99 to a single word: the softmax has saturated. With scaling the largest weight stays at {{sat256_scaled}}, whatever d<sub>k</sub>.
"""),
        X("Exercise 2 · A wider head",
          "Repeat the variance check for d<sub>k</sub> = 1024. What variance do you expect before and after scaling?",
          '''
dk = ____
q, k = rng.standard_normal((20000, dk)), rng.standard_normal((20000, dk))
dots = (q * k).sum(axis=1)
print(round(dots.var(), 1), round((dots / np.sqrt(dk)).var(), 3))
''', '''
dk = 1024
q, k = rng.standard_normal((20000, dk)), rng.standard_normal((20000, dk))
dots = (q * k).sum(axis=1)
print(f"variance of q.k = {dots.var():.1f} (expected 1024); after dividing by sqrt(1024) = 32: {(dots / np.sqrt(dk)).var():.3f} (expected 1)")
'''),
        M("## 3 · Multi-head attention: split, attend, concatenate"),
        M("""
One attention pattern per word is limiting: *sowing* may need to look at the weather word and, separately, at the crop
word. **Multi-head attention** runs h attention patterns side by side. The d columns of Q, K and V are cut into h slices of
d<sub>k</sub> = d / h columns; each head attends on its own slice; the h outputs are glued back together (concatenated) and
mixed by one more matrix W<sub>O</sub>. Watch the shapes: what goes in as n × d comes out as n × d.
"""),
        C('''
rng_mh = np.random.default_rng(0)
n_tok, d_model, n_heads = 6, 8, 2
d_head = d_model // n_heads                          # each head works on d / h = 4 columns
X_mh = rng_mh.standard_normal((n_tok, d_model))
Wq, Wk, Wv, Wo = (rng_mh.standard_normal((d_model, d_model)) / np.sqrt(d_model) for _ in range(4))

def split_heads(mat):
    """(n, d) -> (h, n, d/h): cut the columns into h slices, one per head."""
    return mat.reshape(n_tok, n_heads, d_head).transpose(1, 0, 2)

Qh, Kh, Vh = split_heads(X_mh @ Wq), split_heads(X_mh @ Wk), split_heads(X_mh @ Wv)
A_heads = np.stack([softmax_rows(Qh[h] @ Kh[h].T / np.sqrt(d_head)) for h in range(n_heads)])
Z_heads = A_heads @ Vh                                           # (h, n, d/h)
Z_concat = Z_heads.transpose(1, 0, 2).reshape(n_tok, d_model)    # glue the heads back: (n, d)
mh_out = Z_concat @ Wo                                           # mix the heads: (n, d)
for name, arr in [("X", X_mh), ("Q = X W_Q", X_mh @ Wq), ("Q split into heads", Qh), ("attention weights per head", A_heads),
                  ("Z per head", Z_heads), ("Concat(heads)", Z_concat), ("output = Concat W_O", mh_out)]:
    print(f"{name:28s} shape {arr.shape}")
heads_differ = float(np.abs(A_heads[0] - A_heads[1]).max())
print(f"largest difference between the two heads' weights for the same pair of words: {heads_differ:.2f}")

def mha_params(d, bias=True):
    """W_Q, W_K, W_V, W_O (d x d each) plus their biases: 4 d^2 + 4 d."""
    return 4 * d * d + (4 * d if bias else 0)
mha512, mha768 = mha_params(512), mha_params(768)
print(f"one multi-head attention block: d = 512 -> {mha512:,} parameters; d = 768 -> {mha768:,}")
'''),
        I("""
The shapes run (n, d) → (h, n, d/h) → (n, d): splitting into heads costs **no extra parameters**, it only cuts the same
d columns into slices. The two heads give different weights to the same pair of words (largest difference {{heads_differ}}).
One attention block has 4d² + 4d parameters: **{{mha512}}** at d = 512 (the original Transformer) and **{{mha768}}** at
d = 768 (BERT, DistilBERT).
"""),
        M("## 4 · The causal mask: no peeking at future words"),
        M("""
A model that writes text (GPT style) must predict each word from the words **before** it only. Before the softmax, every
score of a word with a later word is set to −∞; exp(−∞) = 0, so those weights vanish and the remaining weights of the row
still add up to 1. The masked positions form the upper triangle of the score matrix. (A **padding mask** does the same for
the empty padding tokens that make sentences in a batch equally long.)
"""),
        C('''
future = np.triu(np.ones((4, 4), dtype=bool), k=1)       # True above the diagonal = a later word
scaled_masked = np.where(future, -np.inf, scaled)
A_causal = softmax_rows(scaled_masked)
print("scaled scores with the causal mask (-inf = may not look)")
print(table(scaled_masked), "\\n")
print("causal attention weights");  print(table(A_causal))
print("row sums:", A_causal.sum(axis=1).round(6))
causal_max_future = float(A_causal[future].max())
causal_first_row = A_causal[0].round(3).tolist()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, mat, lab in [(axes[0], A, "full (encoder)"), (axes[1], A_causal, "causal (decoder)")]:
    ax.imshow(mat, cmap="Greens", vmin=0, vmax=1)
    for r in range(4):
        for c in range(4):
            ax.text(c, r, "-inf" if (lab.startswith("causal") and future[r, c]) else f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(4), toy_tokens); ax.set_yticks(range(4), toy_tokens); ax.grid(False); ax.set_xlabel(lab)
plt.tight_layout(); plt.show()
'''),
        I("""
Above the diagonal every weight is now {{causal_max_future}}. The first word, *rain*, can only look at itself, so its row is
{{causal_first_row}}. *Sowing*, the last word, may still look at all four. This is exactly how GPT-style models are trained: all
positions are predicted in parallel, but each one sees only its past (with the true previous words: *teacher forcing*).
"""),
        M("## 5 · Sinusoidal positions: clocks turning at different speeds"),
        M("""
Attention itself ignores word order: shuffle the rows of X and every output row is shuffled the same way. The original
Transformer therefore **adds** a position vector to every word embedding. Its entries come in pairs of
**embedding dimensions**: dimension 2i holds sin(pos · ω<sub>i</sub>) and dimension 2i + 1 holds cos(pos · ω<sub>i</sub>), with
ω<sub>i</sub> = 1 / 10000<sup>2i/d</sup> and i = 0 … d/2 − 1. Each pair is a clock hand turning at its own speed: the first pairs turn
fast, the last ones very slowly. Sine and cosine alternate over the **dimensions**, not over the positions.
"""),
        C('''
def sinusoidal_pe(n_pos, d, base=10000.0):
    """Sinusoidal position encoding: n_pos x d. Even dimensions sin, odd dimensions cos, one speed per pair."""
    pos = np.arange(n_pos)[:, None]
    omega = 1.0 / base ** (2 * np.arange(d // 2) / d)     # one angular speed per dimension pair i = 0 .. d/2 - 1
    pe = np.zeros((n_pos, d))
    pe[:, 0::2] = np.sin(pos * omega)
    pe[:, 1::2] = np.cos(pos * omega)
    return pe

pe4 = sinusoidal_pe(4, 4)
print("d = 4: dimension pair 0 turns at omega_0 = 1, pair 1 at omega_1 = 1/100 radians per position")
print(pd.DataFrame(pe4, index=[f"pos {p} ({w})" for p, w in enumerate(toy_tokens)],
                   columns=["dim 0: sin w0", "dim 1: cos w0", "dim 2: sin w1", "dim 3: cos w1"]).round(3), "\\n")
print("layer input = word embedding + position vector")
print(pd.DataFrame(X + pe4, index=toy_tokens, columns=toy_features).round(3))

PE = sinusoidal_pe(64, 64)
fig, ax = plt.subplots(figsize=(7, 3.8))
im = ax.imshow(PE, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xlabel("embedding dimension (pairs: sin, cos)"); ax.set_ylabel("position in the sentence"); ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.03)
plt.show()
'''),
        M("""
Why sines and cosines? Because moving every word **k** positions further turns each clock hand by the same angle
ω<sub>i</sub>k. A rotation is a linear map, so **PE(pos + k) is a fixed linear function of PE(pos)**, the same for every position:
the model can learn relative offsets ("two words back"). We build that matrix from k alone and check it numerically.
"""),
        C('''
def shift_matrix(k, d, base=10000.0):
    """The d x d matrix M_k with PE(pos + k) = M_k PE(pos): one 2 x 2 rotation per dimension pair."""
    M_k = np.zeros((d, d))
    for i in range(d // 2):
        w = 1.0 / base ** (2 * i / d)
        c, s = np.cos(w * k), np.sin(w * k)
        M_k[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]   # sin(a+b) = cos b sin a + sin b cos a, etc.
    return M_k

k_shift = 5
M5 = shift_matrix(k_shift, 64)
shift_err = float(np.abs(PE[k_shift:] - PE[:-k_shift] @ M5.T).max())
dots_k = np.array([PE[p] @ PE[p + k_shift] for p in range(64 - k_shift)])
print(f"largest |PE(pos + {k_shift}) - M_{k_shift} PE(pos)| over all {64 - k_shift} positions: {shift_err:.1e}")
print(f"PE(pos) . PE(pos + {k_shift}) is the same for every pos: from {dots_k.min():.6f} to {dots_k.max():.6f}")
pe_dot_spread = float(dots_k.max() - dots_k.min())
'''),
        I("""
One matrix built from k = 5 alone moves **every** position five steps on: the largest error is {{shift_err}}, which is rounding
error. The dot product of two position vectors depends only on their distance ({{pe_dot}} for every pair five apart). BERT and
DistilBERT do not use these formulas: they **learn** one position vector per slot (512 slots). Modern open LLMs (Llama, Qwen)
use **rotary** positions (RoPE), which rotate the query and key pairs by the same kind of angles inside attention.
"""),
        M("## 6 · From scores to words: temperature, greedy, top-k and top-p"),
        M("""
A text-writing model ends with one score (**logit**) per word of its vocabulary. A softmax with **temperature T** turns them
into probabilities: p<sub>i</sub> = exp(z<sub>i</sub>/T) / Σ<sub>j</sub> exp(z<sub>j</sub>/T). Low T sharpens, high T flattens. **Greedy** decoding
takes the most probable word; **top-k** samples among the k most probable; **top-p** (nucleus) samples among the smallest set
whose probabilities add up to at least p. The logits below are **made up** for eight candidate words after
*"Apply urea after ..."*; section 13 uses a real model.
"""),
        C('''
cand = ["irrigation", "rain", "sowing", "weeding", "transplanting", "flowering", "harvest", "tillering"]
logits = np.array([3.1, 2.4, 2.2, 1.9, 1.7, 1.2, 0.6, 0.3])        # made-up scores for teaching

def softmax_t(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

temp_table = pd.DataFrame({f"T = {T}": softmax_t(logits, T) for T in [0.5, 1.0, 2.0]}, index=cand)
greedy_word = cand[int(np.argmax(logits))]
p_t1 = softmax_t(logits, 1.0)

def top_k_filter(p, k):
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p); out[keep] = p[keep]
    return out / out.sum()

def top_p_filter(p, top_p):
    order = np.argsort(p)[::-1]
    n_keep = int(np.searchsorted(np.cumsum(p[order]), top_p) + 1)   # smallest set reaching top_p
    out = np.zeros_like(p); out[order[:n_keep]] = p[order[:n_keep]]
    return out / out.sum()

temp_table["top-k = 3"] = top_k_filter(p_t1, 3)
temp_table["top-p = 0.9"] = top_p_filter(p_t1, 0.9)
n_nucleus = int((temp_table["top-p = 0.9"] > 0).sum())
rng_draw = np.random.default_rng(42)
draws = rng_draw.choice(len(cand), size=1000, p=p_t1)                # sample 1,000 times at T = 1
temp_table["share of 1,000 draws (T = 1)"] = np.bincount(draws, minlength=len(cand)) / 1000
print("greedy choice:", greedy_word)
temp_table.round(3)
'''),
        C('''
# Training signal: the loss for one position is -log p(correct word); perplexity = exp(average loss)
loss_irrigation = -np.log(p_t1[cand.index("irrigation")])
loss_harvest = -np.log(p_t1[cand.index("harvest")])
p_correct = np.array([0.40, 0.25, 0.60, 0.10, 0.50])      # probabilities a model gave the 5 correct words of a sentence
toy_ppl = float(np.exp(-np.log(p_correct).mean()))
print(f"if the true next word is 'irrigation': loss = -ln {p_t1[0]:.3f} = {loss_irrigation:.3f}")
print(f"if the true next word is 'harvest'   : loss = -ln {p_t1[cand.index('harvest')]:.3f} = {loss_harvest:.3f}")
print(f"perplexity of a 5-word sentence with probabilities {p_correct.tolist()}: {toy_ppl:.2f}")
'''),
        I("""
At T = 1 the most likely word, *{{greedy_word}}*, gets {{p_irr_t1}}; at T = 0.5 it gets {{p_irr_t05}} and at T = 2 only {{p_irr_t2}}.
Greedy decoding always writes *{{greedy_word}}*; top-p = 0.9 keeps the {{n_nucleus}} most likely words and drops the rest. The
loss is small when the model gave the true word a high probability ({{loss_irr}} for *irrigation*) and large when it did not
({{loss_harv}} for *harvest*). A perplexity of {{toy_ppl}} means the model was, on average, as unsure as if it were choosing
among about {{toy_ppl}} equally likely words.
"""),
        X("Exercise 3 · A tighter nucleus",
          "Apply top-p = 0.5 to `p_t1`. Which words survive, and what are their new probabilities?",
          '''
p_half = top_p_filter(p_t1, ____)
print({w: round(float(v), 3) for w, v in zip(cand, p_half) if v > 0})
''', '''
p_half = top_p_filter(p_t1, 0.5)
print({w: round(float(v), 3) for w, v in zip(cand, p_half) if v > 0})
# Only the top words whose probabilities first reach 0.5 survive; their probabilities are rescaled to add up to 1.
'''),
        M("## 7 · Counting parameters, and the cost of attention"),
        M("""
A Transformer layer (block) has one multi-head attention (4d² + 4d), a feed-forward network with two linear layers
d → d<sub>ff</sub> → d (d<sub>ff</sub> = 4d: 8d² weights + biases) and two LayerNorms (a scale and a shift each, 4d). That is
**about 12d² per layer**. Below, the exact formula for DistilBERT (d = 768, 6 layers, vocabulary 30,522, 512 positions) and
GPT-2 small (d = 768, 12 layers, vocabulary 50,257, 1,024 positions); section 9 checks the first against the real model.
"""),
        C('''
def block_params(d, d_ff=None):
    """One Transformer layer: attention (4 d^2 + 4 d) + feed-forward (2 d d_ff + d_ff + d) + two LayerNorms (4 d)."""
    d_ff = d_ff or 4 * d
    return (4 * d * d + 4 * d) + (2 * d * d_ff + d_ff + d) + 4 * d

def encoder_params(vocab, d, n_layers, max_pos, token_types=0):
    """Token + position (+ segment) embeddings with their LayerNorm, plus n_layers blocks."""
    return vocab * d + max_pos * d + token_types * d + 2 * d + n_layers * block_params(d)

db_layer_formula = block_params(768)
db_total_formula = encoder_params(30522, 768, 6, 512)
gpt2_small_formula = 50257 * 768 + 1024 * 768 + 12 * block_params(768) + 2 * 768     # + final LayerNorm
print(f"one layer at d = 768: 12 d^2 = {12 * 768 ** 2:,}; with biases and LayerNorms = {db_layer_formula:,}")
print(f"DistilBERT (6 layers): {db_total_formula:,} parameters, of which embeddings {30522 * 768 + 512 * 768 + 2 * 768:,}")
print(f"GPT-2 small (12 layers): {gpt2_small_formula:,} parameters")

# Work per layer: self-attention ~ n^2 d (every pair of tokens), a recurrent layer ~ n d^2 (one d x d step per token)
cost = pd.DataFrame({"n tokens": [128, 512, 768, 4096, 32768]})
cost["attention n^2 d (millions)"] = cost["n tokens"] ** 2 * 768 / 1e6
cost["RNN n d^2 (millions)"] = cost["n tokens"] * 768 ** 2 / 1e6
cost["attention / RNN"] = cost["n tokens"] / 768
cost.round(2)
'''),
        I("""
The formula gives **{{db_layer_formula}}** parameters per DistilBERT layer, close to 12d² = {{twelve_d2}} (biases and LayerNorms
add the rest), and **{{db_total_formula}}** for the whole model. The same formula reproduces GPT-2 small: {{gpt2_formula}}.
Attention costs n²d per layer against n·d² for a recurrent layer, so it is cheaper while the text is shorter than d = 768 tokens
and {{cost_ratio_32k}} times dearer at 32,768 tokens. Its real advantages are elsewhere: all positions are trained **in parallel**,
and any two words are **one step** apart.
"""),
        X("Exercise 4 · How big is BERT-base?",
          "BERT-base has 12 layers (d = 768), 30,522 tokens, 512 positions, **2 segment (token-type) embeddings** and a 'pooler' "
          "(one d × d layer with bias on top of [CLS]). Use `encoder_params` to count its parameters.",
          '''
bert_base = encoder_params(30522, 768, ____, 512, token_types=____) + (768 * 768 + 768)
print(f"{bert_base:,}")
''', '''
bert_base = encoder_params(30522, 768, 12, 512, token_types=2) + (768 * 768 + 768)
print(f"BERT-base: {bert_base:,} parameters (about 110 million)")   # 109,482,240
'''),
        TEACH("""
Stop here if you are short of time: Part 1 is the core. Ask the room: "Which part of the layer holds most parameters?"
(the feed-forward network: 8d² of the 12d²). And: "Why can a GPU train a Transformer faster than an LSTM on the same text?"
(all positions at once; no step waits for the previous one).
"""),
        M("# Part 2 · Real models (needs PyTorch: run in Colab or Jupyter)"),
        M("""
From here on the cells load real pretrained models from the Hugging Face Hub: **DistilBERT** (an encoder, 66 million
parameters), **distilgpt2** (a decoder, 82 million) and **NLLB-200** (an encoder-decoder translation model, 600 million).
They run on a normal laptop CPU in a few seconds each. In Colab, run the cells in order; the first run downloads the models
(about 3 GB in total, most of it NLLB).
"""),
        FLOW("hf_pipeline", "What happens inside a Hugging Face model call"),
        M("## 8 · Tokens: how DistilBERT and NLLB cut the same sentences"),
        M("""
A model never sees words, only **token IDs** from a fixed vocabulary. DistilBERT uses **WordPiece** with 30,522 entries,
learnt mostly from English Wikipedia and books; NLLB uses a **SentencePiece** vocabulary of about 256,000 pieces shared by
200 languages. Rare words are cut into known pieces (`##` marks a piece that continues a word). What happens to Kannada?
"""),
        HEAVY('''
import time
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"      # no download / loading progress bars in the output
import torch, transformers
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM, AutoModelForCausalLM, AutoModelForSeq2SeqLM
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| device:", device)
heavy_t0 = time.time()

sentences = pd.read_csv(data_path("s2_agri_sentences.csv"))
bert_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
nllb_tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
tok_rows = []
for _, r in sentences.iterrows():
    pieces_bert, pieces_nllb = bert_tok.tokenize(r.sentence), nllb_tok.tokenize(r.sentence)
    print(f"{r.language}: {r.sentence}\\n  DistilBERT ({len(pieces_bert)}): {pieces_bert}\\n  NLLB       ({len(pieces_nllb)}): {pieces_nllb}\\n")
    tok_rows.append({"id": r.id, "language": r.language, "words": len(r.sentence.split()),
                     "DistilBERT tokens": len(pieces_bert), "of which [UNK]": pieces_bert.count("[UNK]"),
                     "NLLB tokens": len(pieces_nllb)})
tok_table = pd.DataFrame(tok_rows).set_index("id")
print("vocabulary sizes: DistilBERT", f"{bert_tok.vocab_size:,}", "| NLLB", f"{len(nllb_tok):,}")
enc_demo = bert_tok("Rain delayed paddy sowing in Mandya.")
print("token IDs with the special tokens added:", enc_demo["input_ids"])
print(bert_tok.convert_ids_to_tokens(enc_demo["input_ids"]))
tok_table
'''),
        I("""
English farm words that are not in DistilBERT's vocabulary are split into pieces: *sowing* → so + ##wing, *ragi* → rag + ##i,
*urea* → ur + ##ea. The Kannada sentence (*"sowing of paddy was delayed by rain"*) becomes **{{kn_bert}} tokens, {{kn_unk}} of them
[UNK]** (unknown): DistilBERT simply cannot read the Kannada script, and every Kannada word looks the same to it. NLLB cuts the same
sentence into **{{kn_nllb}}** meaningful pieces. The Hindi sentence fares little better in DistilBERT: {{hi_bert}} pieces, almost one
per letter, {{hi_unk}} of them [UNK], and some vowel signs silently dropped (the uncased model strips accent-like marks, so
गेहूं becomes ग + ##ह in Exercise 6); NLLB needs {{hi_nllb}}. More tokens per word also means **higher cost and a shorter
effective context** for Indian languages, and a model that cannot read the script at all is useless, however large.
"""),
        M("## 9 · Counting DistilBERT's parameters"),
        HEAVY('''
bert = AutoModel.from_pretrained("distilbert-base-uncased", attn_implementation="eager").to(device).eval()
layer0 = bert.transformer.layer[0]
part_counts = {}
for name, p in layer0.named_parameters():
    group = ("attention (Q, K, V, O)" if name.startswith("attention") else
             "feed-forward (d -> 4d -> d)" if name.startswith("ffn") else "two LayerNorms")
    part_counts[group] = part_counts.get(group, 0) + p.numel()
db_layer_real = sum(part_counts.values())
db_emb_real = sum(p.numel() for p in bert.embeddings.parameters())
db_total_real = sum(p.numel() for p in bert.parameters())
print(f"layers: {len(bert.transformer.layer)} | d = {bert.config.dim} | heads = {bert.config.n_heads} | d_ff = {bert.config.hidden_dim}")
for g, n in part_counts.items():
    print(f"  {g:30s} {n:>10,}")
print(f"one layer (real model): {db_layer_real:,} | formula block_params(768): {block_params(768):,} | 12 d^2: {12 * 768 ** 2:,}")
print(f"embeddings: {db_emb_real:,} | whole model: {db_total_real:,} | formula: {db_total_formula:,}")
'''),
        I("""
The real model has **{{db_layer_real}}** parameters per layer, exactly the formula of section 7, and **{{db_total_real}}** in total.
The feed-forward network holds {{ffn_share}} % of each layer; the embedding table alone holds {{emb_share}} % of the whole model.
"""),
        M("## 10 · Real attention: one sentence, one head"),
        M("""
`output_attentions=True` returns every attention matrix: 6 layers × 12 heads, each n × n. We look for the head that most
consistently looks at the **previous** token, plot it, and measure how much attention goes to the special tokens [CLS] and [SEP].
(For heatmaps of every head, use the widget on the [story page](story.html).)
"""),
        HEAVY('''
sent_att = "the farmer said rain delayed paddy sowing in mandya"
enc_att = bert_tok(sent_att, return_tensors="pt").to(device)
with torch.no_grad():
    att_out = bert(**enc_att, output_attentions=True)
att = torch.stack(att_out.attentions)[:, 0].cpu().numpy()          # (layers, heads, n, n)
att_tokens = bert_tok.convert_ids_to_tokens(enc_att["input_ids"][0])
n_att = len(att_tokens)
prev_score = att[:, :, np.arange(1, n_att), np.arange(n_att - 1)].mean(axis=2)   # weight on the previous token
L_prev, H_prev = (int(v) for v in np.unravel_index(prev_score.argmax(), prev_score.shape))
special_idx = [i for i, t in enumerate(att_tokens) if t in ("[CLS]", "[SEP]")]
special_share = att[:, :, :, special_idx].sum(axis=3).mean(axis=(1, 2))         # by layer
print("tokens:", att_tokens)
print("attention array shape (layers, heads, n, n):", att.shape)
print(f"strongest previous-token head: layer {L_prev + 1}, head {H_prev + 1} (average weight on the previous token {prev_score.max():.2f})")
print("share of attention on [CLS] + [SEP], layers 1-6:", special_share.round(2))

fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(att[L_prev, H_prev], cmap="Greens", vmin=0, vmax=1)
ax.set_xticks(range(n_att), att_tokens, rotation=60, ha="right"); ax.set_yticks(range(n_att), att_tokens)
ax.set_xlabel("token looked at (key)"); ax.set_ylabel("token asking (query)"); ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.046)
plt.show()
'''),
        I("""
Head {{H_prev}} of layer {{L_prev}} puts on average **{{prev_w}}** of each token's attention on the token just before it: a
simple, learnt "previous word" pattern, visible as the line below the diagonal. In the middle and upper layers a large share of the
attention goes to [CLS] and [SEP] ({{special_max}} in layer {{special_layer}}): heads with nothing useful to find park their weight
there. A heatmap shows **where** a head looks, not **why** the model answers as it does.
"""),
        M("## 11 · Fill in the blank: what DistilBERT learnt from its training text"),
        M("""
DistilBERT was trained to recover hidden ([MASK]) words, so it can play the fill-in-the-blank game directly. The model was
trained on general English, not on agronomy: read its answers critically, including the wrong ones.
"""),
        HEAVY('''
mlm = AutoModelForMaskedLM.from_pretrained("distilbert-base-uncased").to(device).eval()

def fill_mask(text, top=5):
    enc = bert_tok(text, return_tensors="pt").to(device)
    pos = int((enc["input_ids"][0] == bert_tok.mask_token_id).nonzero()[0, 0])
    with torch.no_grad():
        probs = mlm(**enc).logits[0, pos].softmax(-1)
    best = probs.topk(top)
    return [(bert_tok.decode([int(i)]).strip(), round(float(v), 3)) for v, i in zip(best.values, best.indices)]

mask_sents = ["Drip [MASK] saves water in sugarcane.",
              "Farmers in Karnataka grow [MASK] in the kharif season.",
              "Yellowing of older leaves is a sign of [MASK] deficiency.",
              "The rice crop was damaged by brown plant [MASK]."]
fm = {s: fill_mask(s) for s in mask_sents}
for s, best in fm.items():
    print(s, "\\n   ", "  ".join(f"{w} {p:.3f}" for w, p in best))
'''),
        I("""
*Drip [MASK]* is easy: **{{fm_drip_word}}** with probability {{fm_drip_p}}. For the kharif season in Karnataka the top answer is
**{{fm_kharif_word}}** ({{fm_kharif_p}}), a rabi crop in most of India: the model knows that crops are grown, not which crop
grows when. For yellowing of older leaves it prefers the vague *{{fm_yellow_word}}*; *nitrogen* is {{fm_n_rank}}. *Brown plant
[MASK]* gives **{{fm_bph_word}}**: the model does not complete the pest's name (for DistilBERT *planthopper* is two pieces,
plant + ##hopper, section 8). General models need domain text
(fine-tuning, or retrieval of extension documents) before they can be trusted on agronomy.
"""),
        M("## 12 · Contextual meaning: the word *blast*"),
        M("""
In a static embedding (word2vec, or DistilBERT's own input table) *blast* has one vector, whatever the sentence. After the
Transformer layers each occurrence has its own vector, shaped by its neighbours. We compare *blast* in two rice-disease
sentences and two explosion sentences by cosine similarity.
"""),
        HEAVY('''
blast_sents = ["Leaf blast lesions spread fast on the rice crop after the rains.",
               "Neck blast of paddy is caused by a fungus in humid weather.",
               "The quarry blast shattered windows in the village.",
               "A bomb blast was reported near the railway station."]

def word_vector(sentence, word):
    enc = bert_tok(sentence, return_tensors="pt").to(device)
    with torch.no_grad():
        hidden = bert(**enc).last_hidden_state[0]
    toks = bert_tok.convert_ids_to_tokens(enc["input_ids"][0])
    return hidden[toks.index(word)].cpu().numpy()

blast_vecs = np.stack([word_vector(s, "blast") for s in blast_sents])
unit = blast_vecs / np.linalg.norm(blast_vecs, axis=1, keepdims=True)
blast_cos = pd.DataFrame(unit @ unit.T, index=["disease 1", "disease 2", "explosion 1", "explosion 2"],
                         columns=["disease 1", "disease 2", "explosion 1", "explosion 2"])
cos_dd, cos_ee = float(blast_cos.iloc[0, 1]), float(blast_cos.iloc[2, 3])
cos_cross = float(blast_cos.iloc[:2, 2:].values.mean())
blast_id = bert_tok.convert_tokens_to_ids("blast")
static_rows = [bert_tok(s)["input_ids"].index(blast_id) for s in blast_sents]
print(f"input (static) vector: 'blast' is row {blast_id} of the embedding table in all four sentences (token positions {static_rows})")
print(f"contextual: disease-disease {cos_dd:.3f} | explosion-explosion {cos_ee:.3f} | across the two senses {cos_cross:.3f}")
blast_cos.round(3)
'''),
        I("""
At the input every *blast* is the same table row (cosine 1). After six layers the two disease uses agree at **{{cos_dd}}** and the
two explosion uses at **{{cos_ee}}**, but across the senses the similarity drops to **{{cos_cross}}**. The context has moved the
vectors apart: this is why a Transformer can tell rice blast from a quarry blast, and why its sentence vectors work well for search.
"""),
        M("## 13 · A decoder writes: next-token probabilities, greedy and sampled text"),
        M("""
distilgpt2 is a small GPT-2 style decoder. For the prompt below we read its probabilities for the next token, then let it
write 20 tokens: greedily (always the same output) and by sampling at three temperatures (seeded so this page is reproducible;
**sampled text changes from run to run** unless you fix the seed). Finally the loss turns into perplexity for a sensible and a
scrambled sentence.
"""),
        HEAVY('''
gpt_tok = AutoTokenizer.from_pretrained("distilgpt2")
gpt = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device).eval()
print(f"distilgpt2: {sum(p.numel() for p in gpt.parameters()):,} parameters, vocabulary {gpt_tok.vocab_size:,}")
prompt = "The farmer checked the weather forecast and decided to"
ids = gpt_tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    next_p = gpt(**ids).logits[0, -1].softmax(-1)
best10 = next_p.topk(10)
next_table = pd.DataFrame({"next token": [repr(gpt_tok.decode([int(i)])) for i in best10.indices],
                           "probability": best10.values.cpu().numpy()})
gen_kw = dict(max_new_tokens=20, pad_token_id=gpt_tok.eos_token_id)
with torch.no_grad():
    out_greedy = gpt.generate(**ids, do_sample=False, **gen_kw)
greedy_text = gpt_tok.decode(out_greedy[0, ids["input_ids"].shape[1]:])
print("GREEDY   :", prompt + greedy_text.split("\\n")[0], "(then only line breaks)" if "\\n" in greedy_text else "")
sampled = {}
for T in [0.7, 1.0, 1.5]:
    torch.manual_seed(42)
    with torch.no_grad():
        out_s = gpt.generate(**ids, do_sample=True, temperature=T, top_k=0, **gen_kw)
    sampled[T] = gpt_tok.decode(out_s[0, ids["input_ids"].shape[1]:]).replace("\\n", " ").strip()
    print(f"T = {T:<4} :", prompt, sampled[T])

def perplexity(text):
    enc = gpt_tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        return float(torch.exp(gpt(**enc, labels=enc["input_ids"]).loss))
ppl_good = perplexity("Farmers sow paddy after the first monsoon rains.")
ppl_bad = perplexity("Monsoon paddy the rains after sow first farmers.")
print(f"perplexity: sensible sentence {ppl_good:.0f} | same words scrambled {ppl_bad:.0f}")
next_table.round(3)
'''),
        I("""
The most likely next token is **{{next_top}}** with only {{next_top_p}}: the model spreads its bets over many verbs. Greedy
decoding writes *"... decided to{{greedy_line}}"*, which sounds plausible but is invented: the model has no access to any forecast.
Sampling at T = 1.5 drifts into nonsense. The sensible sentence has perplexity **{{ppl_good}}**; the same words scrambled,
**{{ppl_bad}}**: the model has learnt word order, not facts about farming.
"""),
        M("## 14 · An encoder-decoder translates: English to Kannada with NLLB-200"),
        M("""
NLLB-200 reads the English sentence with its encoder and writes Kannada with its decoder, which looks back at the English
through **cross-attention**. The target language is chosen by forcing the first output token to `kan_Knda`. Translation quality
must be checked by a Kannada speaker before any advisory goes out.
"""),
        HEAVY('''
nllb_t0 = time.time()
nllb = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(device).eval()
nllb_en = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="eng_Latn")
advice = "Delay paddy sowing until the soil has enough moisture after the rains."
batch = nllb_en(advice, return_tensors="pt").to(device)
with torch.no_grad():
    out_kn = nllb.generate(**batch, forced_bos_token_id=nllb_en.convert_tokens_to_ids("kan_Knda"),
                           max_new_tokens=60, num_beams=4)
kn_text = nllb_en.batch_decode(out_kn, skip_special_tokens=True)[0]
nllb_secs = time.time() - nllb_t0
nllb_params = sum(p.numel() for p in nllb.parameters())
paddy_word_kept = "ಭತ್ತ" in kn_text          # the specific Kannada word for paddy
print("English :", advice)
print("Kannada :", kn_text)
print(f"NLLB-200 distilled: {nllb_params / 1e6:.0f} million parameters; loading + translating took {nllb_secs:.0f} s on {device}")
print("specific word for paddy (ಭತ್ತ) used:", paddy_word_kept)
heavy_secs = time.time() - heavy_t0
'''),
        I("""
A 600-million-parameter model translated the advisory in {{nllb_secs}} s on a CPU, including loading. {{paddy_note}}
Machine translation is a first draft: a speaker must check crop names, doses and negations before the message reaches farmers.
"""),
        M("### Exercise 5 (Colab or Jupyter) · Your own blank"),
        M("""
Write two sentences from your own field with one [MASK] each: one where you expect the model to succeed, one where you expect
it to fail. Run `fill_mask` on both. Was your expectation right? A worked example:
"""),
        HEAVY('''
for s in ["Soil [MASK] is measured with a pH meter.", "Finger millet is also called [MASK] in Karnataka."]:
    print(s, "->", fill_mask(s, top=3))
'''),
        M("### Exercise 6 (Colab or Jupyter) · Tokens in your language"),
        M("Type a farm sentence in a language you know and compare how many tokens each tokenizer needs per word. A worked example in Hindi:"),
        HEAVY('''
my_sentence = "किसान ने गेहूं में यूरिया डाला।"          # "The farmer applied urea to the wheat."
for name, tk in [("DistilBERT", bert_tok), ("NLLB", nllb_tok)]:
    pieces = tk.tokenize(my_sentence)
    print(f"{name:10s} {len(pieces):2d} tokens for {len(my_sentence.split())} words ({len(pieces) / len(my_sentence.split()):.1f} per word):", pieces)
'''),
        M("## Decision: which model family for which agricultural task?"),
        M("""
| Task | Family | Small open example | Output | Check before use |
|---|---|---|---|---|
| Sort farmer queries into pest / fertiliser / scheme ... | encoder (fine-tuned) | DistilBERT, MuRIL, IndicBERT | a label + probability | macro-F1 on **unseen** phrasings; confusion matrix |
| Find similar past questions or relevant papers | encoder (sentence embeddings) | bge-base, multilingual-e5 | a vector per text | retrieval precision on a labelled sample |
| Pull out entities: crop, pest, dose, place | encoder (token classification) | DistilBERT / MuRIL fine-tuned for NER | tags per token | per-entity F1; unit and dose errors |
| Translate advisories into Kannada, Hindi | encoder-decoder | NLLB-200, IndicTrans2 | text in the target language | a native speaker reads every message |
| Summarise a report, draft a reply | decoder (instruction-tuned LLM) | Qwen2.5-Instruct, Llama, Gemma | free text | facts and doses against the source; human sign-off |
| Answer questions from extension manuals | decoder + retrieval (RAG) | any instruction-tuned LLM + an encoder for search | text with cited passages | is every statement in the retrieved passages? |

**Limitations of this notebook.** The sentences are a handful of typed examples, not a test set; the toy matrices are made up;
attention heatmaps describe where a head looks, not why the model decides; distilgpt2 is a small, old, English-only model and
writes fluent but invented text; NLLB's Kannada was not checked by a speaker here. Before a model touches a farmer's question,
measure it on your own labelled data and keep a person in the loop.
"""),
        I("""
In one sentence: an **encoder** for understanding (classify, search, extract), a **decoder** for writing (with retrieval when
facts matter), an **encoder-decoder** for translation, and in every case an evaluation on your own data, because the
general models in this notebook made agronomic mistakes ({{fm_kharif_word}} for kharif, *{{fm_bph_word}}* for planthopper).
"""),
    ],
)

# links to the story page must also work inside Colab: make them absolute
NOTEBOOKS["1"]["intro"] = NOTEBOOKS["1"]["intro"].replace("](story.html)", f"]({PAGES}story.html)")
NOTEBOOKS["1"]["cells"] = [(c[0], c[1].replace("](story.html)", f"]({PAGES}story.html)")) + tuple(c[2:]) if c[0] == "md" else c
                           for c in NOTEBOOKS["1"]["cells"]]

KEYS["1"] = {
    # part 1 (browser)
    "sow_top": "sow_top", "sow_top_w": "round(sow_top_w, 3)", "sow_second": "sow_second",
    "var4": "round(var_table.loc[4, 'variance of q.k'], 2)", "var64": "round(var_table.loc[64, 'variance of q.k'], 1)",
    "var256": "round(var_table.loc[256, 'variance of q.k'], 1)",
    "var256_scaled": "round(var_table.loc[256, 'variance of q.k / sqrt(d_k)'], 3)",
    "sat256_raw": "round(sat_table.loc[256, 'largest weight, unscaled'], 3)",
    "sat256_raw99": "round(sat_table.loc[256, 'rows with one weight > 0.99, unscaled (%)'], 1)",
    "sat256_scaled": "round(sat_table.loc[256, 'largest weight, scaled'], 3)",
    "sat4_raw": "round(sat_table.loc[4, 'largest weight, unscaled'], 3)",
    "heads_differ": "round(heads_differ, 2)", "mha512": "f'{mha512:,}'", "mha768": "f'{mha768:,}'",
    "causal_max_future": "round(causal_max_future, 3)", "causal_first_row": "causal_first_row",
    "shift_err": "f'{shift_err:.0e}'", "pe_dot": "round(float(dots_k.mean()), 4)",
    "greedy_word": "greedy_word", "p_irr_t1": "round(temp_table.loc['irrigation', 'T = 1.0'], 3)",
    "p_irr_t05": "round(temp_table.loc['irrigation', 'T = 0.5'], 3)", "p_irr_t2": "round(temp_table.loc['irrigation', 'T = 2.0'], 3)",
    "n_nucleus": "n_nucleus", "loss_irr": "round(float(loss_irrigation), 3)", "loss_harv": "round(float(loss_harvest), 3)",
    "toy_ppl": "round(toy_ppl, 1)",
    "db_layer_formula": "f'{db_layer_formula:,}'", "twelve_d2": "f'{12 * 768 ** 2:,}'", "db_total_formula": "f'{db_total_formula:,}'",
    "gpt2_formula": "f'{gpt2_small_formula:,}'", "cost_ratio_32k": "round(32768 / 768, 1)",
    # part 2 (real models)
    "kn_bert": "int(tok_table.loc['kn_rain', 'DistilBERT tokens'])", "kn_unk": "int(tok_table.loc['kn_rain', 'of which [UNK]'])",
    "kn_nllb": "int(tok_table.loc['kn_rain', 'NLLB tokens'])", "kn_words": "int(tok_table.loc['kn_rain', 'words'])",
    "hi_bert": "int(tok_table.loc['hi_rain', 'DistilBERT tokens'])", "hi_unk": "int(tok_table.loc['hi_rain', 'of which [UNK]'])",
    "hi_nllb": "int(tok_table.loc['hi_rain', 'NLLB tokens'])",
    "hi_words": "int(tok_table.loc['hi_rain', 'words'])", "en_words": "int(tok_table.loc['en_rain', 'words'])",
    "en_bert": "int(tok_table.loc['en_rain', 'DistilBERT tokens'])", "en_nllb": "int(tok_table.loc['en_rain', 'NLLB tokens'])",
    "bert_vocab": "f'{bert_tok.vocab_size:,}'", "nllb_vocab": "f'{len(nllb_tok):,}'",
    "db_layer_real": "f'{db_layer_real:,}'", "db_total_real": "f'{db_total_real:,}'",
    "db_total_m": "round(db_total_real / 1e6, 1)",
    "ffn_share": "round(100 * part_counts['feed-forward (d -> 4d -> d)'] / db_layer_real, 1)",
    "emb_share": "round(100 * db_emb_real / db_total_real, 1)",
    "L_prev": "L_prev + 1", "H_prev": "H_prev + 1", "prev_w": "round(float(prev_score.max()), 2)",
    "special_max": "round(float(special_share.max()), 2)", "special_layer": "int(special_share.argmax()) + 1",
    "fm_drip_word": "fm[mask_sents[0]][0][0]", "fm_drip_p": "fm[mask_sents[0]][0][1]",
    "fm_kharif_word": "fm[mask_sents[1]][0][0]", "fm_kharif_p": "fm[mask_sents[1]][0][1]",
    "fm_yellow_word": "fm[mask_sents[2]][0][0]",
    "fm_n_rank": "(lambda r: f'number {r} in its top five' if r else 'not in its top five')"
                 "(next((i + 1 for i, (w, p) in enumerate(fm[mask_sents[2]]) if w == 'nitrogen'), 0))",
    "fm_bph_word": "fm[mask_sents[3]][0][0]",
    "cos_dd": "round(cos_dd, 3)", "cos_ee": "round(cos_ee, 3)", "cos_cross": "round(cos_cross, 3)",
    "next_top": "next_table.iloc[0, 0]", "next_top_p": "round(float(next_table.iloc[0, 1]), 3)",
    "greedy_line": "greedy_text.split(chr(10))[0]",
    "ppl_good": "round(ppl_good)", "ppl_bad": "round(ppl_bad)",
    "kn_text": "kn_text", "nllb_secs": "round(nllb_secs)",
    "paddy_note": "('The output uses ಭತ್ತ, the specific Kannada word for paddy.' if paddy_word_kept else "
                  "'Note that the output does not use ಭತ್ತ, the specific Kannada word for paddy: a speaker should check whether the '"
                  "'more general word the model chose is acceptable.')",
    "heavy_secs": "round(heavy_secs)", "distilgpt2_params": "f'{sum(p.numel() for p in gpt.parameters()):,}'",
}

CHECKS["1"] = [
    # toy attention
    "sow_top == 'rain' and sow_top_w > 0.45 and sow_second == 'sowing'",
    "np.allclose(A.sum(axis=1), 1) and np.allclose(z_hand, Z[i_sow])",
    "np.allclose(scores[i_sow], [9, 6.5, 2.5, 8])",
    # scaling
    "all(abs(var_table.loc[d, 'variance of q.k'] / d - 1) < 0.05 for d in [4, 16, 64, 256])",
    "abs(var_table.loc[256, 'variance of q.k / sqrt(d_k)'] - 1) < 0.05",
    "sat_table.loc[256, 'largest weight, unscaled'] > 0.85 and sat_table.loc[256, 'rows with one weight > 0.99, unscaled (%)'] > 40",
    "sat_table['largest weight, scaled'].max() - sat_table['largest weight, scaled'].min() < 0.03",
    "sat_table['largest weight, unscaled'].is_monotonic_increasing",
    # heads, mask, PE
    "mha512 == 1050624 and heads_differ > 0.05",
    "causal_max_future == 0 and causal_first_row[0] == 1.0 and np.allclose(A_causal.sum(axis=1), 1)",
    "shift_err < 1e-10 and pe_dot_spread < 1e-10",
    # decoding
    "greedy_word == 'irrigation' and temp_table.loc['irrigation', 'T = 0.5'] > temp_table.loc['irrigation', 'T = 1.0'] > temp_table.loc['irrigation', 'T = 2.0']",
    "n_nucleus < len(cand) and abs(temp_table['top-p = 0.9'].sum() - 1) < 1e-9",
    "loss_harvest > loss_irrigation",
    # parameter formulas
    "db_layer_formula == 7087872 and db_total_formula == 66362880 and gpt2_small_formula == 124439808",
    # real models
    "tok_table.loc['kn_rain', 'of which [UNK]'] >= 3 and tok_table.loc['kn_rain', 'NLLB tokens'] > tok_table.loc['kn_rain', 'DistilBERT tokens']",
    "tok_table.loc['hi_rain', 'of which [UNK]'] >= 1 and tok_table.loc['hi_rain', 'DistilBERT tokens'] > 2 * tok_table.loc['hi_rain', 'NLLB tokens'] - 4",
    "bert_tok.tokenize('गेहूं') == ['ग', '##ह'] and bert_tok.tokenize('planthopper') == ['plant', '##hopper']",
    "db_layer_real == db_layer_formula and db_total_real == db_total_formula",
    "part_counts['feed-forward (d -> 4d -> d)'] > 0.6 * db_layer_real",
    "prev_score.max() > 0.4",
    "int(special_share.argmax()) >= 2 and special_share.max() > 0.3",
    "fm[mask_sents[0]][0][0] == 'irrigation'",
    "fm[mask_sents[1]][0][0] == 'wheat'",
    "fm[mask_sents[3]][0][0] != 'hopper' and 'hopper' not in [w for w, p in fm[mask_sents[3]]]",
    "fm[mask_sents[2]][0][0] == 'nutrient'",
    "cos_dd > cos_cross + 0.08 and cos_ee > cos_cross + 0.08",
    "blast_id != bert_tok.unk_token_id and all(blast_id in bert_tok(s)['input_ids'] for s in blast_sents)",
    "bert_tok.tokenize('sowing ragi urea') == ['so', '##wing', 'rag', '##i', 'ur', '##ea']",
    "next_table.iloc[0, 1] < 0.2",
    "ppl_bad > 3 * ppl_good",
    "sampled[0.7] != sampled[1.5]",
    "len(kn_text) > 10",
    "sum(p.numel() for p in gpt.parameters()) == 81912576",
]
