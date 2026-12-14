"""Graphical abstract, Session 2: attention and Transformers, from a 4-word toy to DistilBERT, distilgpt2 and NLLB-200.
Numbers come from results/s2_nb1_keys.json and results/s2_explorer_summary.json; the 4 x 4 toy matrices from
docs/assets/s2_data.js (the same preset the notebook and the browser explorer use)."""
import numpy as np
from ga_nlp import *

a = keys("s2_nb1_keys")
x = keys("s2_explorer_summary")
st = keys("story_keys")
toy = js_data("s2_data")
P = toy["presets"]["agri"]
words = toy["tokens"]

# ---------------------------------------------------------------- guards
A = np.array(P["ref"]["A"]); Ac = np.array(P["ref"]["A_causal"]); S = np.array(P["ref"]["S"])
dk = len(P["W_K"][0])
assert np.allclose(A.sum(1), 1) and np.allclose(Ac.sum(1), 1)
sm = lambda m: np.exp(m - m.max(1, keepdims=True)) / np.exp(m - m.max(1, keepdims=True)).sum(1, keepdims=True)
assert np.allclose(sm(S / np.sqrt(dk)), A, atol=1e-6)
i_sow = words.index("sowing")
assert words[int(np.argmax(A[i_sow]))] == a["sow_top"] and abs(A[i_sow].max() - a["sow_top_w"]) < 0.001
assert words[int(np.argsort(A[i_sow])[-2])] == a["sow_second"]
assert Ac[np.triu_indices(4, 1)].max() == a["causal_max_future"] and [round(v, 3) for v in Ac[0]] == a["causal_first_row"]
d = 768
assert num(a["twelve_d2"]) == 12 * d * d and num(a["mha768"]) == 4 * d * d + 4 * d and num(a["mha512"]) == 4 * 512 ** 2 + 4 * 512
assert a["db_layer_real"] == a["db_layer_formula"] and a["db_total_real"] == a["db_total_formula"]
assert num(a["db_total_real"]) == st["params_total"] and num(a["db_layer_real"]) == st["params_layer"]
assert abs(a["cost_ratio_32k"] - 32768 / d) < 0.05
for dd, kk in ((4, "var4"), (64, "var64"), (256, "var256")):
    assert abs(x["var"][str(dd)] / a[kk] - 1) < 0.03                    # notebook and explorer simulations agree
assert abs(x["top_raw"]["256"] - a["sat256_raw"]) < 0.01 and abs(x["top_scaled"]["256"] - a["sat256_scaled"]) < 0.01
assert x["greedy"] == a["greedy_line"]
assert a["kn_unk"] <= a["kn_bert"] and a["hi_unk"] <= a["hi_bert"]
assert a["ppl_bad"] > 10 * a["ppl_good"]
assert "ಭತ್ತ" not in a["kn_text"] and "does not use" in a["paddy_note"]       # quoted as a translation check below

mpl_style()


def heat(M, title, mask=None, width=250):
    fig, ax = plt.subplots(figsize=(fw(width), fw(width) * 0.86))
    ax.pcolormesh(M, cmap="Greens", vmin=0, vmax=1, edgecolors="white", lw=1.5)
    for r in range(4):
        for c in range(4):
            if mask is not None and mask[r, c]:
                ax.text(c + 0.5, r + 0.5, "−∞", ha="center", va="center", fontsize=10.5, color=GREY)
            else:
                ax.text(c + 0.5, r + 0.5, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=10.5,
                        color="white" if M[r, c] > 0.45 else INK, fontweight="bold" if (r == i_sow and c == 0) else "normal")
    ax.set_xlim(0, 4); ax.set_ylim(4, 0)
    ax.set_xticks(np.arange(4) + 0.5); ax.set_xticklabels(words, fontsize=10.5, rotation=30, ha="right")
    ax.set_yticks(np.arange(4) + 0.5); ax.set_yticklabels(words, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=11.5, pad=4)
    fig.tight_layout(pad=0.2)
    return svg(fig)


full_svg = heat(A, "encoder: sees every word")
causal_svg = heat(Ac, "decoder: causal mask", mask=np.triu(np.ones((4, 4), bool), 1))

# (2) scaling: variance of q.k and the largest weight
dks = np.array([int(v) for v in x["var"]])
fig, ax = plt.subplots(figsize=(fw(250), 2.05))
ax.loglog(dks, [x["var"][str(v)] for v in dks], "o", color=BLUE, ms=5, label="simulated Var(q·k)")
ax.loglog(dks, dks, color=GOLD, lw=1.8, label="Var = d$_k$")
ax.set_xlabel("d$_k$"); ax.set_ylabel("variance")
ax.set_xticks([1, 8, 64, 512]); ax.set_xticklabels(["1", "8", "64", "512"])
ax.legend(loc="upper left", fontsize=9.6, handlelength=1.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
var_svg = svg(fig)

fig, ax = plt.subplots(figsize=(fw(250), 2.05))
ax.semilogx(dks, [x["top_raw"][str(v)] for v in dks], "o-", color=RED, lw=2, ms=4.5, label="QK$^T$, not scaled")
ax.semilogx(dks, [x["top_scaled"][str(v)] for v in dks], "o-", color=TEAL, lw=2, ms=4.5, label="QK$^T$ / √d$_k$")
ax.set_ylim(0, 1.05)
ax.set_xlabel("d$_k$"); ax.set_ylabel("largest of 10 weights")
ax.set_xticks([1, 8, 64, 512]); ax.set_xticklabels(["1", "8", "64", "512"])
ax.legend(loc="center right", fontsize=9.6, handlelength=1.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
top_svg = svg(fig)

# (3) one DistilBERT layer, by parts
att_p, ln_p = st["params_layer_attn"], st["params_layer_ln"]
ffn_p = st["params_layer_ffn"]
assert abs(100 * ffn_p / num(a["db_layer_real"]) - a["ffn_share"]) < 0.06 and att_p == num(a["mha768"])
fig, ax = plt.subplots(figsize=(fw(560), 0.95))
x0 = 0
for lab, v, col in ((f"attention {n(att_p)}", att_p, BLUE), (f"feed-forward {n(ffn_p)} ({a['ffn_share']} %)", ffn_p, TEAL)):
    ax.barh(0, v / 1e6, left=x0, height=0.6, color=col, edgecolor="white", lw=1.5)
    ax.text(x0 + v / 2e6, 0, lab, ha="center", va="center", fontsize=10.5, color="white", fontweight="bold")
    x0 += v / 1e6
ax.barh(0, ln_p / 1e6, left=x0, height=0.6, color=GOLD)
ax.set_xlim(0, num(a["db_layer_real"]) / 1e6 * 1.003)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("parameters in one layer (millions)", fontsize=11)
fig.tight_layout(pad=0.25)
layer_svg = svg(fig)

# (4) decoder: perplexity, sensible vs scrambled
fig, ax = plt.subplots(figsize=(fw(250), 1.3))
ax.barh([1, 0], [a["ppl_good"], a["ppl_bad"]], height=0.6, color=[TEAL, RED])
ax.set_xscale("log")
for yi, v in zip([1, 0], [a["ppl_good"], a["ppl_bad"]]):
    ax.text(v * 1.12, yi, f"{v:,}", va="center", fontsize=10.5, fontweight="bold")
ax.set_yticks([1, 0]); ax.set_yticklabels(["sensible", "scrambled"], fontsize=10.5)
ax.set_xlim(10, a["ppl_bad"] * 6)
ax.set_xlabel("perplexity (log scale)", fontsize=10.5)
fig.tight_layout(pad=0.25)
ppl_svg = svg(fig)

# (5) tokens per sentence: DistilBERT vs NLLB
langs = [("English", "en"), ("Kannada", "kn"), ("Hindi", "hi")]
fig, ax = plt.subplots(figsize=(fw(590), 2.0))
xs = np.arange(3)
bert = [a[f"{c}_bert"] for _, c in langs]
unk = [a.get(f"{c}_unk", 0) for _, c in langs]
nllb = [a[f"{c}_nllb"] for _, c in langs]
ax.bar(xs - 0.19, [b - u for b, u in zip(bert, unk)], width=0.36, color=BLUE, label="DistilBERT pieces")
ax.bar(xs - 0.19, unk, bottom=[b - u for b, u in zip(bert, unk)], width=0.36, color=RED, label="of which [UNK]")
ax.bar(xs + 0.19, nllb, width=0.36, color=TEAL, label="NLLB-200 pieces")
for xi, b, nn in zip(xs, bert, nllb):
    ax.text(xi - 0.19, b + 0.4, str(b), ha="center", fontsize=10.5, fontweight="bold")
    ax.text(xi + 0.19, nn + 0.4, str(nn), ha="center", fontsize=10.5, fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels([f"{l} ({a[c + '_words']} words)" for l, c in langs], fontsize=10.5)
ax.set_ylabel("tokens")
ax.set_ylim(0, max(bert + nllb) * 1.5)
ax.legend(loc="upper left", fontsize=9.6, handlelength=1, borderaxespad=0.05, ncol=3)
fig.tight_layout(pad=0.3)
tok_svg = svg(fig)

# fill-mask sentences of the notebook (scripts/s2_content.py, section 11) with the saved top answers
fm = [("Drip [MASK] saves water in sugarcane.", f"<b class='ok'>{a['fm_drip_word']}</b> ({a['fm_drip_p']})"),
      ("Farmers in Karnataka grow [MASK] in the kharif season.", f"<b class='bad'>{a['fm_kharif_word']}</b> ({a['fm_kharif_p']}), a rabi crop"),
      ("Yellowing of older leaves is a sign of [MASK] deficiency.", f"vague <b>{a['fm_yellow_word']}</b>; nitrogen is {a['fm_n_rank']}"),
      ("The rice crop was damaged by brown plant [MASK].", f"<b class='bad'>{a['fm_bph_word']}</b>, not planthopper")]
fm_rows = "".join(f"<tr><td>{e(s)}</td><td>{r}</td></tr>" for s, r in fm)

css = NLP_CSS + f"""
.main {{ display: grid; grid-template-columns: 590px 600px 1fr; gap: 16px; align-items: stretch; height: 100%; }}
.col {{ display: grid; gap: 14px; }}
.c1 {{ grid-template-rows: auto 1fr; }}
.c2 {{ grid-template-rows: auto 1fr; }}
.c3 {{ grid-template-rows: 1fr auto; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }}
.steps {{ display: grid; grid-template-columns: repeat(4, auto); gap: 6px; align-items: center; justify-content: start; margin: 4px 0 6px; }}
.st {{ border: 1.2px solid {GREEN}; padding: 4px 9px; font-size: 15px; background: #EFF3F1; }}
.ar {{ color: {GOLD}; font-weight: 700; font-size: 18px; }}
.fm td {{ font-size: 13.8px; padding: 3px 4px; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.3; }}
.fm td:first-child {{ color: {GREY}; width: 54%; }}
.kv td:first-child {{ width: 62%; }}
.kn {{ font-family: "Kannada Sangam MN", "Noto Sans Kannada", sans-serif; }}
.fam {{ margin-top: 8px; padding-top: 6px; border-top: 1px solid #E8ECEA; }}
.fam h4 {{ margin-top: 0; }}
.tag {{ display: inline-block; font-size: 11.5px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; color: {BLUE}; margin-right: 6px; }}
"""

body = f"""
<div class="main">
 <div class="col c1">
  <div class="panel">
   <div class="ph"><span class="num">1</span><span class="pt">Attention by hand: four words, four numbers each</span></div>
   <div class="steps"><span class="st">S = QK<sup>T</sup></span><span class="st">S / √d<sub>k</sub></span><span class="st">A = softmax by row</span><span class="st">Z = A V</span></div>
   <p class="cap" style="margin-top:0">Q = XW<sub>Q</sub>, K = XW<sub>K</sub>, V = XW<sub>V</sub>; here d<sub>k</sub> = {dk}. Every row of A sums to 1, so each output is a weighted average of the value rows.</p>
   <div class="two"><div>{full_svg}</div><div>{causal_svg}</div></div>
   <p class="cap"><b>sowing</b> puts <b>{a['sow_top_w']}</b> of its attention on <b>{a['sow_top']}</b>, the next most on itself. With the causal mask the weights above the diagonal
   become {a['causal_max_future']:g}: <i>rain</i> can only see itself ({', '.join(f'{v:g}' for v in a['causal_first_row'])}). That is how GPT-style decoders are trained.</p>
  </div>
  <div class="panel">
   <div class="ph"><span class="num">2</span><span class="pt">Why divide by √d<sub>k</sub>?</span></div>
   <div class="two"><div>{var_svg}</div><div>{top_svg}</div></div>
   <p class="cap">For random unit-variance q and k, Var(q·k) = d<sub>k</sub>: {a['var4']} at d<sub>k</sub> = 4, {a['var64']} at 64, {a['var256']} at 256; scaled, {a['var256_scaled']}.
   Unscaled at d<sub>k</sub> = 256 the softmax saturates: the largest of 10 weights averages {a['sat256_raw']} and <b>{a['sat256_raw99']} %</b> of rows give more than 0.99 to one word.
   Scaled, it stays near {a['sat256_scaled']} for every d<sub>k</sub>.</p>
  </div>
 </div>

 <div class="col c2">
  <div class="panel">
   <div class="ph"><span class="num">3</span><span class="pt">Many heads, one block, and its size</span></div>
   <p class="q">Each head has its own W<sub>Q</sub>, W<sub>K</sub>, W<sub>V</sub> on a slice of the d columns, so heads look for different things (two toy heads differ by up to {a['heads_differ']}).
   A block = multi-head attention + feed-forward network, each wrapped in a residual connection and LayerNorm.</p>
   {layer_svg}
   <table class="kv" style="margin-top:6px">
    <tr><td>multi-head attention, 4d² + 4d, at d = 512 (original Transformer)</td><td>{a['mha512']}</td></tr>
    <tr><td>one DistilBERT layer (d = 768): formula = real model</td><td>{a['db_layer_real']}</td></tr>
    <tr><td>rule of thumb 12d²</td><td>{a['twelve_d2']}</td></tr>
    <tr><td>DistilBERT, 6 layers: formula = real ({a['emb_share']} % is the embedding table)</td><td>{a['db_total_real']}</td></tr>
    <tr><td>GPT-2 small, 12 layers, from the same formula</td><td>{a['gpt2_formula']}</td></tr>
   </table>
   <p class="cap">Attention costs n²d per layer against n·d² for a recurrent layer: cheaper while the text is shorter than d = {d} tokens, {a['cost_ratio_32k']} times dearer at 32,768.
   Inside the real DistilBERT, head {a['H_prev']} of layer {a['L_prev']} puts {a['prev_w']} on the previous token; in layer {a['special_layer']} up to {a['special_max']} of the attention parks on [CLS] and [SEP].</p>
  </div>
  <div class="panel">
   <div class="ph"><span class="num">4</span><span class="pt">Encoders: real outputs on farm sentences</span></div>
   <h4><span class="tag">Encoder</span>DistilBERT fills the blank</h4>
   <table class="fm">{fm_rows}</table>
   <div class="fam"><h4><span class="tag">Embeddings</span>context separates two senses of <i>blast</i></h4>
   <p class="cap">After 6 layers: rice blast vs rice blast <b>{a['cos_dd']}</b>, explosion vs explosion {a['cos_ee']}, across the senses only <b>{a['cos_cross']}</b>. At the input every <i>blast</i> is the same row.</p></div>
  </div>
 </div>

 <div class="col c3">
  <div class="panel">
   <div class="ph"><span class="num">5</span><span class="pt">Decoders write; NLLB translates; can it read Kannada?</span></div>
   <div class="fam" style="border:0;margin-top:0;padding-top:0"><h4><span class="tag">Decoder</span>distilgpt2 writes the next word</h4>
   <p class="cap">After “The farmer checked the weather forecast and decided to” the top token is “{a['next_top'].strip(chr(39)).strip()}” with only {a['next_top_p']}.
   Greedy decoding: “… decided to<b>{e(a['greedy_line'])}</b>”: plausible, and invented.</p>
   <div class="two" style="grid-template-columns: 250px 1fr"><div>{ppl_svg}</div>
   <p class="cap" style="margin-top:2px">Perplexity of “Farmers sow paddy after the first monsoon rains.” and of the same words scrambled: the model has learnt word order, not facts about farming.</p></div></div>
   <h4 style="margin-top:10px">Tokens for “Rain delayed paddy sowing …” in three languages</h4>
   {tok_svg}
   <p class="cap">DistilBERT's {a['bert_vocab']}-piece English vocabulary turns the Kannada sentence into {a['kn_bert']} pieces, <b>{a['kn_unk']} of them [UNK]</b>; NLLB's {a['nllb_vocab']} pieces read it.
  </p>
   <div class="note"><b>NLLB-200 (encoder-decoder) translates</b> “Delay paddy sowing until the soil has enough moisture after the rains.” in {a['nllb_secs']} s on a CPU:
   <span class="kn">{e(a['kn_text'])}</span> The output does not use <span class="kn">ಭತ್ತ</span>, the specific word for paddy: a Kannada speaker must check it.</div>
  </div>
  <div class="panel take">
   <div class="ph"><span class="num">6</span><span class="pt">Take-home</span></div>
   <p>Attention is a soft look-up, softmax(QK<sup>T</sup>/√d<sub>k</sub>)V, that you can check by hand; a block's size follows from d (≈ 12d²).
   Encoders fill blanks and give context-aware vectors, decoders write fluent text with no access to facts, encoder-decoders translate.
   Check that the tokenizer can read your language before you trust any of them.</p>
  </div>
 </div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Session 2 · Graphical abstract",
            "Transformers: attention you can compute by hand, and what the models really output",
            "The attention formula on a 4-word example, why divide by √dₖ, multi-head blocks and their parameter count, and real DistilBERT, distilgpt2 and NLLB-200 outputs on farm sentences",
            body, 1920, css)
render(html, "GA_Session2_Transformers")
