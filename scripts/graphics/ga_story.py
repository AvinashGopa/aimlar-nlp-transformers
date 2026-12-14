"""Graphical abstract, the story page: the journey of one farmer's sentence through DistilBERT (and three other models).
Numbers come from results/story_keys.json; the arrays for the two heat maps come from docs/assets/story_data.js."""
import re
import numpy as np
from ga_nlp import *

k = keys("story_keys")
D = js_data("story_data")

# ---------------------------------------------------------------- guards: the plotted arrays agree with the quoted keys
toks = k["db_tokens"]
assert D["strip"]["tokens"] == toks == D["att"]["tokens"] and len(toks) == k["db_n_tokens"] == len(k["db_ids"])
strip = np.array(D["strip"]["rows"])
assert abs(strip.min() - k["strip_min"]) < 1e-6 and abs(strip.max() - k["strip_max"]) < 1e-6
W = np.array(D["att"]["w"])
assert list(W.shape) == k["att_shape"] and np.abs(W.sum(-1) - 1).max() < 1e-2
hp = k["head_best_prev"]
A = W[hp["layer"] - 1, hp["head"] - 1]                           # layer and head are 1-based in the keys
assert abs(np.mean([A[i, i - 1] for i in range(1, len(toks))]) - hp["prev"]) < 0.002
ws = k["wordlink_spray"]
assert (ws["layer"], ws["head"]) == (hp["layer"], hp["head"]) and abs(A[toks.index("spray"), toks.index("should")] - ws["weight"]) < 0.01
d, nl = k["d_model"], k["n_layers"]
assert k["params_12d2"] == 12 * d * d and k["params_layer"] == k["params_layer_attn"] + k["params_layer_ffn"] + k["params_layer_ln"]
assert k["params_all_layers"] == nl * k["params_layer"] and k["params_total"] == k["params_embeddings"] + k["params_all_layers"]
assert k["params_word_emb"] == k["E_shape"][0] * k["E_shape"][1] and k["E_shape"] == [k["db_vocab"], d]
assert sum(k["head_kinds"].values()) == k["n_heads_total"] == nl * k["n_heads"]
assert k["ragi_pieces"] == ["rag", "##i"] and k["kan_db_n_unk"] == k["kan_n_words"] == len(k["kan_db_tokens"])
assert abs(-np.log(k["mlm_p_spots"]) - k["mlm_loss_spots"]) < 0.01 and abs(-np.log(k["gpt_p_spray"]) - k["gpt_loss_spray"]) < 0.02
zs = k["zeroshot"]
assert zs[0][0] != "disease"                                       # the honest failure quoted below
zs_dis = dict(zs)["disease"]
zs_rank = [z[0] for z in zs].index("disease") + 1
bt = k["bge_top"][0]
assert not any(re.search(r"blast|leaf spot", (r["title"] or "").lower()) for r in k["bge_top"][:3])
qa = k["qwen_answer"].lower()
assert "overwater" in qa and "nutrient" in qa and "aphid" in qa and "fung" not in qa
kan = k["nllb_kannada"]
assert "ರಾಗಿ" not in kan and "ರಿಗಿ" in kan and "ಮಳೆಗಾಲದ" in kan
sq = k["similar_queries"][0]
fm = k["fillmask"][0]
assert fm["text"].startswith("my ragi leaves show brown [MASK]")
blast = k["ctx"]["blast"]
assert blast["same_cos"][0] == blast["other_cos"][0] == 1.0

mpl_style()

# (2) static embedding rows: the first 32 of 768 numbers per token
fig, ax = plt.subplots(figsize=(fw(330), 3.45))
lim = max(abs(k["strip_min"]), abs(k["strip_max"]))
ax.pcolormesh(strip, cmap="RdBu_r", vmin=-lim, vmax=lim, edgecolors="none")
ax.set_ylim(len(toks), 0)
ax.set_yticks(np.arange(len(toks)) + 0.5)
ax.set_yticklabels(toks, fontsize=10.5)
for t in ax.get_yticklabels():
    if t.get_text() in ("rag", "##i"):
        t.set_color(GOLDTXT); t.set_fontweight("bold")
ax.set_xticks([0.5, 15.5, 31.5]); ax.set_xticklabels(["1", "16", "32"])
ax.set_xlabel("first 32 of 768 numbers")
ax.tick_params(length=0)
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3)
strip_svg = svg(fig)

# (3) one real attention head (layer 4, head 5): previous word
fig, ax = plt.subplots(figsize=(fw(372), 3.55))
ax.pcolormesh(A, cmap="Greens", vmin=0, vmax=1, edgecolors="none")
ax.set_xlim(0, len(toks)); ax.set_ylim(len(toks), 0)
ax.set_xticks(np.arange(len(toks)) + 0.5); ax.set_yticks(np.arange(len(toks)) + 0.5)
ax.set_xticklabels(toks, rotation=90, fontsize=9.6); ax.set_yticklabels(toks, fontsize=9.6)
ax.tick_params(length=0)
i_s, i_sh = toks.index("spray"), toks.index("should")
ax.add_patch(plt.Rectangle((i_sh, i_s), 1, 1, fill=False, ec=GOLD, lw=2.2))
ax.set_xlabel("key: the word looked at", fontsize=11)
ax.set_ylabel("query: the word asking", fontsize=11)
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.25)
att_svg = svg(fig)

# (4a) the whole model, block by block
fig, ax = plt.subplots(figsize=(fw(330), 1.05))
segs = [("word\nembeddings", k["params_word_emb"], "#A7B1B5")] + [(f"L{i + 1}", k["params_layer"], TEAL if i % 2 == 0 else "#2F9384") for i in range(nl)]
x0 = 0
for lab, v, col in segs:
    ax.barh(0, v / 1e6, left=x0, height=0.62, color=col, edgecolor="white", lw=1.2)
    ax.text(x0 + v / 2e6, 0, lab, ha="center", va="center", fontsize=9.6 if "\n" in lab else 10.5, color="white" if col != "#A7B1B5" else INK,
            fontweight="bold", linespacing=0.95)
    x0 += v / 1e6
x0 += k["params_pos_emb"] / 1e6
ax.set_xlim(0, k["params_total"] / 1e6 * 1.005)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("parameters (millions)", fontsize=11)
fig.tight_layout(pad=0.25)
model_svg = svg(fig)

# (4b) context moves 'blast' away from the explosion sense, layer by layer
fig, ax = plt.subplots(figsize=(fw(330), 1.75))
L = np.arange(len(blast["same_cos"]))
ax.plot(L, blast["same_cos"], "o-", color=TEAL, lw=2, ms=4.5, label="blast: rice disease vs neck blast")
ax.plot(L, blast["other_cos"], "o-", color=RED, lw=2, ms=4.5, label="blast: rice disease vs explosion")
ax.set_xticks(L); ax.set_xticklabels(["in"] + [str(i) for i in L[1:]])
ax.set_xlabel("after layer", fontsize=11)
ax.set_ylabel("cosine", fontsize=11)
ax.set_ylim(0.6, 1.08)
ax.legend(loc="upper right", fontsize=9.6, handlelength=1.2, borderaxespad=0.05)
fig.tight_layout(pad=0.25)
ctx_svg = svg(fig)

# (5a) fill-mask: brown [MASK]
fig, ax = plt.subplots(figsize=(fw(200), 1.6))
top = fm["top"]
y = np.arange(len(top))[::-1]
ax.barh(y, [p for _, p in top], height=0.66, color=BLUE)
for yi, (w, p) in zip(y, top):
    ax.text(p + 0.004, yi, f"{p:.3f}", va="center", fontsize=9.8)
ax.set_yticks(y); ax.set_yticklabels([w for w, _ in top], fontsize=10.5)
ax.set_xlim(0, max(p for _, p in top) * 1.42); ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
fig.tight_layout(pad=0.2)
fm_svg = svg(fig)

# (5c) next token after the leaf-spot prompt
g = k["gpt_top15"][:5]
fig, ax = plt.subplots(figsize=(fw(200), 1.6))
y = np.arange(len(g))[::-1]
ax.barh(y, [p for _, _, p in g], height=0.66, color=GOLD)
for yi, (w, _, p) in zip(y, g):
    ax.text(p + 0.002, yi, f"{p:.3f}", va="center", fontsize=9.8)
ax.set_yticks(y); ax.set_yticklabels([w.strip() for w, _, _ in g], fontsize=10.5)
ax.set_xlim(0, g[0][2] * 1.42); ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
fig.tight_layout(pad=0.2)
gpt_svg = svg(fig)

# ---------------------------------------------------------------- HTML
tok_rows = "".join(f'<tr class="{"hl" if t in ("rag", "##i") else ""}"><td class="mono">{e(t)}</td><td class="mono r">{i}</td></tr>'
                   for t, i in zip(toks, k["db_ids"]))
wp = k["word_pieces"]
pieces = lambda w: " + ".join(wp[w])
hk = k["head_kinds"]
nb = k["static_neighbours"]["rice"]

css = NLP_CSS + f"""
#page {{ padding: 28px 40px 20px; }}
.banner {{ display: grid; grid-template-columns: 1fr auto; align-items: center; gap: 24px; border: 2px solid {GREEN}; background: #EFF3F1; padding: 9px 16px; }}
.sent {{ font-size: 25px; font-weight: 700; color: {GREEN}; }}
.sent .r {{ color: {GOLDTXT}; }}
.bside {{ font-size: 14.5px; color: {GREY}; line-height: 1.4; text-align: right; }}
.row {{ display: grid; grid-template-columns: 272px 34px 342px 34px 400px 34px 352px 34px 1fr; align-items: stretch; margin-top: 12px; }}
.panel {{ padding: 11px 13px; }}
.ph {{ margin-bottom: 5px; }}
.pt {{ font-size: 18.5px; }}
.tt {{ width: 100%; }}
.tt td {{ font-size: 13.6px; padding: 1.5px 6px; border-bottom: 1px solid #EDF0EE; }}
.tt td.r {{ text-align: right; color: {BLUE}; }}
.tt tr.hl td {{ background: #FBF1D3; font-weight: 700; color: {GOLDTXT}; }}
.tt th {{ font-size: 12.5px; color: {GREY}; text-align: left; padding: 0 6px 3px; font-weight: 600; }}
.cap {{ font-size: 13.6px; }}
.kv td {{ font-size: 13.6px; padding: 2.5px 0; }}
.formula {{ font-size: 14.5px; }}
.out3 h4 {{ margin-top: 4px; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
.fail {{ margin-top: 12px; border: 1.6px solid {RED}; padding: 9px 14px 10px; }}
.fail .pt {{ color: {RED}; }}
.f5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 18px; }}
.f5 h4 {{ margin: 0 0 2px; font-size: 15px; }}
.f5 p {{ font-size: 13.8px; line-height: 1.36; }}
.kn {{ font-family: "Kannada Sangam MN", "Noto Sans Kannada", "Tunga", sans-serif; }}
.take {{ margin-top: 12px; padding: 9px 14px; }}
.take p {{ font-size: 15.5px; line-height: 1.42; }}
"""

sent_html = e(k["sentence"]).replace("ragi", '<span class="r">ragi</span>')
body = f"""
<div>
<div class="banner">
 <div class="sent">“{sent_html}”</div>
 <div class="bside">a farmer's message, {k['n_words']} words, read by DistilBERT<br>({n(k['params_total'])} parameters, {nl} layers × {k['n_heads']} heads, d = {d})</div>
</div>

<div class="row">
 <div class="panel">
  <div class="ph"><span class="num">1</span><span class="pt">Tokens → IDs</span></div>
  <table class="tt"><tr><th>WordPiece token</th><th style="text-align:right">ID</th></tr>{tok_rows}</table>
  <p class="cap"><b>ragi</b> is not among the {n(k['db_vocab'])} pieces, so it becomes <b>rag + ##i</b>; sorghum → {pieces('sorghum')}, mancozeb → {pieces('mancozeb')}.</p>
 </div>
 <div class="arrow">{ARROW_R}</div>
 <div class="panel">
  <div class="ph"><span class="num">2</span><span class="pt">Embeddings + positions</span></div>
  <div class="formula">h<sup>(0)</sup> = E[ID] + P[position]</div>
  <p class="cap">E is a table of <b>{n(k['E_shape'][0])} × {k['E_shape'][1]}</b> learned numbers ({k['params_word_emb_pct']} % of the model); P is {k['P_shape'][0]} × {k['P_shape'][1]}.</p>
  {strip_svg}
  <p class="cap">In E, rice is nearest to {nb[0][0]} ({nb[0][1]:.2f}), {nb[1][0]} ({nb[1][1]:.2f}), {nb[2][0]} ({nb[2][1]:.2f}), but also to “{nb[6][0]}” ({nb[6][1]:.2f}): a word's row knows nothing yet about its sentence.</p>
 </div>
 <div class="arrow">{ARROW_R}</div>
 <div class="panel">
  <div class="ph"><span class="num">3</span><span class="pt">Attention: tokens look at each other</span></div>
  <div class="formula">softmax(QK<sup>T</sup> / √{k['d_head']}) V &nbsp;· each row of weights sums to 1</div>
  {att_svg}
  <p class="cap">Real weights, layer {hp['layer']} head {hp['head']}: a <b>previous-word</b> head (mean {hp['prev']:.2f}); <b>spray</b> puts {ws['weight']:.3f} on <b>{ws['to']}</b> (gold box).
  Of the {k['n_heads_total']} heads, {hk['spread out']} spread out, {hk['[SEP]']} park on [SEP], {hk['punctuation']} on punctuation, {hk['previous word']} take the previous word, {hk['next word']} the next.</p>
 </div>
 <div class="arrow">{ARROW_R}</div>
 <div class="panel">
  <div class="ph"><span class="num">4</span><span class="pt">Block × {nl}</span></div>
  <table class="kv">
   <tr><td>attention (Q, K, V, output)</td><td>{n(k['params_layer_attn'])}</td></tr>
   <tr><td>feed-forward {d} → {k['d_ff']} → {d}</td><td>{n(k['params_layer_ffn'])}</td></tr>
   <tr><td>2 LayerNorms</td><td>{n(k['params_layer_ln'])}</td></tr>
   <tr><td><b style="color:{INK}">one layer</b></td><td>{n(k['params_layer'])}</td></tr>
   <tr><td>rule of thumb 12d²</td><td>{n(k['params_12d2'])}</td></tr>
  </table>
  <p class="cap">12d² is off by only {k['params_layer_vs_12d2_pct']} % (biases, LayerNorm). Six blocks plus the embeddings make {n(k['params_total'])}:</p>
  {model_svg}
  <h4>Context moves the vectors</h4>
  {ctx_svg}
  <p class="cap">At the input every “blast” is the same row; after layer {nl} the disease sense scores {blast['same_cos'][-1]:.3f} and the explosion sense {blast['other_cos'][-1]:.3f}.</p>
 </div>
 <div class="arrow">{ARROW_R}</div>
 <div class="panel out3">
  <div class="ph"><span class="num">5</span><span class="pt">Three ways to use the output</span></div>
  <div class="two">
   <div><h4>Fill the blank (encoder)</h4><p class="cap" style="margin:0 0 2px">“… show brown [MASK] after rain.”</p>{fm_svg}
    <p class="cap">The farmer's word <b>spots</b> is only rank {k['mlm_rank_spots']} (p = {k['mlm_p_spots']}).</p></div>
   <div><h4>Next token (decoder)</h4><p class="cap" style="margin:0 0 2px">“To control leaf spot in finger millet, farmers should …”</p>{gpt_svg}
    <p class="cap">“spray” is rank {k['gpt_rank_spray']} (p = {k['gpt_p_spray']}), loss −ln p = {k['gpt_loss_spray']:.2f}.</p></div>
  </div>
  <h4>Search by meaning (bge, {k['bge_dim']} numbers per text)</h4>
  <p class="cap">Among {n(k['n_queries'])} helpline messages the nearest is “{e(sq['query'])}” (cosine {sq['cos']:.3f}, desk: {sq['label']}).</p>
  <h4>Perplexity of distilgpt2</h4>
  <p class="cap">The farmer's sentence {k['ppl_sentence']:,.1f}; the same words shuffled {k['ppl_shuffled']:,.1f}: the model has learned what normal English looks like, not agronomy.</p>
 </div>
</div>

<div class="fail">
 <div class="ph"><span class="num" style="color:{RED}">!</span><span class="pt">Honest failures on the same sentence: fluent or confident is not the same as correct</span></div>
 <div class="f5">
  <div><h4>Sort it (zero-shot)</h4><p>DistilBERT-MNLI's top label is <b class="bad">{zs[0][0]}</b> ({zs[0][1]:.3f}): “rain” pulls it there. <b>disease</b> is only rank {zs_rank} ({zs_dis:.3f}).</p></div>
  <div><h4>Find the right paper</h4><p>The best of {n(k['n_abstracts'])} real abstracts is a <b class="bad">mung bean irrigation</b> paper (cosine {bt['cos']:.3f}). Only {k['n_abs_blast']} abstracts mention blast and {k['n_abs_leaf_spot']} leaf spot: search finds only what the library holds.</p></div>
  <div><h4>Read Kannada</h4><p><span class="kn">{e(k['kan_sentence'])}</span> ({k['kan_n_words']} words) becomes <b class="bad">{k['kan_db_n_unk']} × [UNK]</b> in DistilBERT; NLLB's {n(k['nllb_vocab'])}-piece vocabulary cuts it into {k['kan_nllb_n']} real pieces.</p></div>
  <div><h4>Answer it</h4><p>Qwen2.5-0.5B-Instruct blames <b class="bad">overwatering, nutrients or aphids</b> and never a fungal leaf disease, the first thing a pathologist would check after brown spots and rain.</p></div>
  <div><h4>Translate it</h4><p>NLLB writes <span class="kn">ರಿಗಿ</span> for <span class="kn">ರಾಗಿ</span> (ragi) and <span class="kn">ಮಳೆಗಾಲದ ನಂತರ</span>, “after the rainy season”: a Kannada speaker must check it.</p></div>
 </div>
</div>
<div class="panel take">
 <div class="ph"><span class="num">6</span><span class="pt">Take-home</span></div>
 <p>A Transformer turns text into numbers ({k['db_n_tokens']} tokens → IDs → rows of a {n(k['E_shape'][0])} × {d} table), lets every token mix in the others through attention,
 and refines the vectors in {nl} blocks of about 12d² = {n(k['params_12d2'])} parameters each. The same design, as an encoder, an embedding model or a decoder, fills blanks, searches by meaning and writes text.
 Every step is arithmetic on learned numbers: the model knows <b>patterns of words</b>, not agronomy, so check its output against the literature and an expert before it reaches a farmer.</p>
</div>
</div>
"""

html = page("ICAR AIMLAR Winter School · The story of one sentence · Graphical abstract",
            "The journey of a farmer's sentence through a Transformer",
            "Real WordPiece tokens, embeddings, attention weights and outputs of DistilBERT, with bge search, distilgpt2, Qwen2.5 and NLLB on the same message",
            body, 2000, css)
render(html, "GA_Story_Journey_of_a_Sentence")
