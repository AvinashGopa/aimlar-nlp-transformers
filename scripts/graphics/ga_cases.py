"""Graphical abstract, case studies: (1) farmer helpline triage, (2) literature mining of 960 abstracts, (3) RAG "ask the literature".
Numbers come from results/s3_nb1_keys.json, s3_nb2_keys.json and s3_nb3_keys.json (the x_cs* entries are JSON strings
with the per-message, per-paper and per-sentence records written by the case-study notebooks)."""
import collections
import numpy as np
from ga_nlp import *

c1, c2, c3 = keys("s3_nb1_keys"), keys("s3_nb2_keys"), keys("s3_nb3_keys")
x1, x2, x3 = J(c1, "x_cs1"), J(c2, "x_cs2"), J(c3, "x_cs3")

# ---------------------------------------------------------------- guards
models = x1["models"]
best = next(m for m in models if m["name"] == x1["best"])
assert x1["best"] == c1["best_name"] and abs(best["f1"] - num(c1["best_f1"])) < 0.006 and abs(best["acc"] - c1["bge_lr_acc"]) < 0.06
assert abs(x1["random_f1"] - num(c1["f1_random"])) < 0.006 and abs(x1["honest_f1"] - num(c1["f1_honest"])) < 0.006
f1_of = {m["name"][:3]: m["f1"] for m in models}
assert abs(f1_of["(a)"] - num(c1["tfidf_f1"])) < 0.006 and abs(f1_of["(b)"] - num(c1["nli_f1"])) < 0.006
assert abs(f1_of["(c)"] - num(c1["bge_zs_f1"])) < 0.006 and abs(f1_of["(e)"] - num(c1["ft_f1"])) < 0.006
cm = np.array(x1["cm"]); desks = x1["desks"]
assert cm.sum() == x1["n_test"] == c1["n_test"]
assert cm[desks.index(c1["conf1_true"]), desks.index(c1["conf1_pred"])] == c1["conf1_n"]
conf, ok = np.array(best["conf"]), np.array(best["ok"])
tau = x1["tau"]
routed = conf >= tau
assert round(100 * routed.mean()) == c1["cov_best"] and abs(100 * ok[routed].mean() - c1["acc_routed"]) < 0.06
assert abs(100 * ok.mean() - c1["acc_all"]) < 0.06

pts = x2["pts"]
assert len(pts) == c2["n_papers"] and x2["k"] == 8 and x2["map_method"] == c2["map_method"]
lab = {int(k): v for k, v in x2["labels"].items()}
dis_c = next(c for c, v in lab.items() if v == c2["dis_label"])
yr = np.array([p[4] for p in pts]); cl = np.array([p[2] for p in pts])
periods = [("2010-19", 2009, 2019), ("2020-22", 2019, 2022), ("2023-24", 2022, 2024), ("2025-26", 2024, 2026)]
share = {c: [100 * np.mean(cl[(yr > lo) & (yr <= hi)] == c) for _, lo, hi in periods] for c in lab}
assert abs(share[dis_c][0] - c2["dis_old"]) < 0.06 and abs(share[dis_c][-1] - c2["dis_new"]) < 0.06
rd = x2["reading"]
assert len(rd) == 12 and rd[0]["title"] == c2["read_first"] and sum(r["year"] >= 2023 for r in rd) == c2["read_recent"]

thr = x3["threshold"]
qs = x3["questions"]
best_scores = [q["sources"][0]["score"] if isinstance(q["sources"], list) else None for q in qs]
assert [round(s, 2) for s in best_scores] == [c3["best_q1"], c3["best_q2"], c3["best_q3"]]
assert [q["refused"] for q in qs] == [False, False, True] and c3["best_q3"] < thr
flags = collections.Counter(f["flag"] for q in qs for f in q["faith"])
cflags = collections.Counter(f["flag"] for q in qs for f in q["closed_faith"])
assert sum(flags.values()) == c3["rag_sentences"] and flags["supported"] == c3["rag_supported"]
assert flags["cites a source that does not exist"] == c3["rag_badcite"] and flags.get("no citation", 0) == c3["rag_nocite"]
assert sum(cflags.values()) == c3["closed_sentences"] and cflags.get("supported", 0) == c3["closed_supported"]
assert len(qs[0]["sources"]) == c3["top_k"]

mpl_style()

# (1a) five systems on unseen phrasing, with the random-split score of the same TF-IDF model
short = {"(a)": "TF-IDF + logistic", "(b)": "zero-shot NLI", "(c)": "zero-shot bge", "(d)": "bge + logistic", "(e)": "fine-tuned DistilBERT"}
order = sorted(models, key=lambda m: m["f1"])
fig, ax = plt.subplots(figsize=(fw(560), 2.25))
y = np.arange(len(order))
ax.barh(y, [m["f1"] for m in order], height=0.62, color=[GOLD if m["name"] == x1["best"] else TEAL for m in order])
for yi, m in zip(y, order):
    ax.text(m["f1"] + 0.012, yi, f"{m['f1']:.2f}", va="center", fontsize=10.5, fontweight="bold" if m["name"] == x1["best"] else "normal")
ax.axvline(x1["random_f1"], color=RED, lw=1.6, ls=(0, (4, 2)))
ax.text(x1["random_f1"] - 0.015, len(order) - 0.05, f"TF-IDF on a random split: {x1['random_f1']:.2f} (leakage: tested on near-copies)",
        ha="right", va="center", fontsize=9.8, color=RED)
ax.set_ylim(-0.55, len(order) + 0.35)
ax.set_yticks(y); ax.set_yticklabels([short[m["name"][:3]] for m in order], fontsize=10.8)
ax.set_xlim(0, 1.0); ax.set_xlabel(f"macro-F1, {x1['n_test']} messages with unseen phrasing")
fig.tight_layout(pad=0.3)
f1_svg = svg(fig)

# (1b) coverage vs accuracy of the best system as the threshold rises
taus = np.round(np.arange(0.15, 0.75, 0.01), 2)
cov = np.array([100 * (conf >= t).mean() for t in taus])
acc = np.array([100 * ok[conf >= t].mean() if (conf >= t).sum() >= 10 else np.nan for t in taus])
fig, ax = plt.subplots(figsize=(fw(270), 2.05))
ax.plot(cov, acc, color=TEAL, lw=2.2)
ax.plot(c1["cov_best"], c1["acc_routed"], "o", color=GOLD, ms=8, mec=INK, mew=0.8, zorder=5)
ax.annotate(f"τ = {tau}", (c1["cov_best"], c1["acc_routed"]), xytext=(10, -22), textcoords="offset points", fontsize=10, color=GOLDTXT, fontweight="bold")
ax.set_xlim(102, 0)
ax.set_xlabel("routed automatically (%)"); ax.set_ylabel("routed correctly (%)")
fig.tight_layout(pad=0.3)
cov_svg = svg(fig)

# (1c) code-mixed vs English test messages
fig, ax = plt.subplots(figsize=(fw(250), 1.25))
vals = [num(c1["en_f1"]), num(c1["cm_f1"])]
ax.barh([1, 0], vals, height=0.6, color=[TEAL, RED])
for yi, v in zip([1, 0], vals):
    ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=10.5, fontweight="bold")
ax.set_yticks([1, 0]); ax.set_yticklabels(["English only", f"code-mixed ({c1['n_cm_test']})"], fontsize=10.3)
ax.set_xlim(0, 1.15); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("macro-F1, best system", fontsize=10.5)
fig.tight_layout(pad=0.25)
cmx_svg = svg(fig)

# (2a) the literature map coloured by cluster
PAL = [GREEN, TEAL, RED, GOLD, "#8A6D1F", BLUE, "#7F8C92", "#5B4A8B"]
xy = np.array([[p[0], p[1]] for p in pts])
fig, ax = plt.subplots(figsize=(fw(560), 3.0))
for c in sorted(lab):
    m = cl == c
    ax.scatter(xy[m, 0], xy[m, 1], s=7, color=PAL[c], alpha=0.85, lw=0)
for c in sorted(lab):
    m = cl == c
    cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
    ax.text(cx, cy, lab[c], ha="center", va="center", fontsize=9.6, fontweight="bold", color=PAL[c],
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xticks([]); ax.set_yticks([])
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.2)
map_svg = svg(fig)

# (2b) share of each period's abstracts in each cluster
fig, ax = plt.subplots(figsize=(fw(560), 1.75))
xs = np.arange(len(periods))
for c in sorted(lab):
    if c == dis_c:
        continue
    ax.plot(xs, share[c], color="#C3CBCE", lw=1.3)
ax.plot(xs, share[dis_c], "o-", color=RED, lw=2.4, ms=5, label=f"cluster “{c2['dis_label']}”")
ax.text(xs[-1] - 0.05, share[dis_c][-1], f"{c2['dis_new']} %", ha="right", va="bottom", fontsize=10.5, color=RED, fontweight="bold")
ax.text(xs[0] + 0.05, share[dis_c][0] + 1.5, f"{c2['dis_old']} %", ha="left", va="bottom", fontsize=10.5, color=RED, fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels([p[0] for p in periods])
ax.set_ylabel("% of period")
ax.legend(loc="upper left", fontsize=9.8, handlelength=1.4, borderaxespad=0.05)
fig.tight_layout(pad=0.3)
trend_svg = svg(fig)

# (3a) best retrieval score per question vs the refusal threshold
qshort = ["millets for diabetes", "fall armyworm, not only chemicals", "tomato price today, Kolar APMC"]
fig, ax = plt.subplots(figsize=(fw(560), 1.65))
y = np.arange(3)[::-1]
ax.barh(y, best_scores, height=0.6, color=[TEAL, TEAL, RED])
for yi, v, q in zip(y, best_scores, qs):
    ax.text(max(v, thr) + 0.008, yi, f"{v:.2f}  {'answer' if not q['refused'] else 'REFUSE'}", va="center", fontsize=10.3,
            color=INK if not q["refused"] else RED, fontweight="bold")
ax.axvline(thr, color=GOLD, lw=2)
ax.text(thr, 2.55, f"threshold {thr:.2f}", ha="center", va="bottom", fontsize=10, color=GOLDTXT, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(qshort, fontsize=10.5)
ax.set_xlim(0.4, 0.92); ax.set_ylim(-0.5, 2.95)
ax.set_xlabel("best bge cosine to the 960 abstracts", fontsize=10.5)
fig.tight_layout(pad=0.3)
ret_svg = svg(fig)

# (3b) faithfulness screen: what the answer sentences are
cats = [("supported", OKGREEN), ("weak support", GOLD), ("cites a source that does not exist", RED), ("no citation", "#9AA6AA")]
fig, ax = plt.subplots(figsize=(fw(560), 1.35))
for yi, cnt in ((1, flags), (0, cflags)):
    x0 = 0
    for cat, col in cats:
        v = cnt.get(cat, 0)
        if v:
            ax.barh(yi, v, left=x0, height=0.62, color=col, edgecolor="white", lw=1.5)
            ax.text(x0 + v / 2, yi, str(v), ha="center", va="center", fontsize=10.5, color="white", fontweight="bold")
            x0 += v
ax.set_yticks([1, 0]); ax.set_yticklabels(["RAG answers", "same model,\nno retrieval"], fontsize=10.3)
ax.set_xlabel("answer sentences (2 answered questions)", fontsize=10.5)
ax.set_xlim(0, max(sum(flags.values()), sum(cflags.values())) + 0.3)
fig.tight_layout(pad=0.25)
faith_svg = svg(fig)
leg = " &nbsp;".join(f'<span class="sw" style="background:{col}"></span>{cat}' for cat, col in cats)

css = NLP_CSS + f"""
.main {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; align-items: stretch; height: 100%; }}
.panel {{ display: flex; flex-direction: column; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }}
.dec {{ margin-top: auto; padding: 7px 11px; border-left: 4px solid {GREEN}; background: #EFF3F1; font-size: 14.2px; line-height: 1.38; }}
.dec b.k {{ color: {GREEN}; }}
.flow {{ display: flex; align-items: center; flex-wrap: wrap; gap: 4px 6px; font-size: 14px; margin: 2px 0 6px; line-height: 1.3; }}
.flow span.s {{ border: 1.2px solid {GREEN}; padding: 3px 7px; }}
.flow span.r {{ border: 1.4px solid {RED}; color: {RED}; padding: 3px 7px; font-weight: 700; }}
.flow b.a {{ color: {GOLD}; font-size: 16px; }}
b.a {{ color: {GOLD}; }}
.sw {{ display: inline-block; width: 11px; height: 11px; margin-right: 4px; vertical-align: -1px; }}
.leg {{ font-size: 12.8px; color: {GREY}; }}
.kn {{ font-family: "Kannada Sangam MN", "Noto Sans Kannada", sans-serif; }}
.cap {{ font-size: 13.8px; }}
"""

kn = x3["kannada"][0] if x3["kannada"] else None
body = f"""
<div class="main">
 <div class="panel">
  <div class="ph"><span class="num">1</span><span class="pt">Helpline triage: send each message to the right desk</span></div>
  <p class="q">{c1['n_msgs']} synthetic farmer messages ({c1['pct_cm']} % code-mixed Kannada-English), 7 desks. Train on {c1['n_train']} messages from {c1['n_train_tpl']} templates;
  test on {c1['n_test']} messages from <b>{c1['n_test_tpl']} templates the model never saw</b>.</p>
  {f1_svg}
  <p class="cap">On the random split {c1['shared_tpl']} % of test messages share a template with training: {c1['f1_random']} measures memory. Honest scores: TF-IDF {c1['tfidf_f1']},
  zero-shot bge {c1['bge_zs_f1']}, <b>bge + logistic {c1['bge_lr_f1']}</b> (accuracy {c1['bge_lr_acc']} %). Fine-tuning DistilBERT gave only {c1['ft_min']}–{c1['ft_max']} over 3 seeds:
  {c1['n_train_tpl']} templates are too few to retrain 66 million weights.</p>
  <div class="two">
   <div><h4>Route only the confident ones</h4>{cov_svg}</div>
   <div><h4>Code-mixed messages fail</h4>{cmx_svg}
    <p class="cap">Most frequent error: {c1['conf1_true']} → {c1['conf1_pred']} ({c1['conf1_n']} messages). An English model does not read <i>bele</i>, <i>male</i> or <i>neeru</i>.</p></div>
  </div>
  <p class="cap">τ = {tau}, chosen on the training templates: <b>{c1['cov_best']} %</b> routed automatically, <b>{c1['acc_routed']} %</b> of them correct (all messages: {c1['acc_all']} %); {c1['to_human']} % go to a person.</p>
  <div class="dec"><b class="k">Decision.</b> Deploy bge + logistic as a <b>first sorter</b> above τ = {tau}, with every other message in the human queue. Re-measure on real,
  Kannada-script messages; a multilingual model is needed for those.</div>
 </div>

 <div class="panel">
  <div class="ph"><span class="num">2</span><span class="pt">Literature mining: {c2['n_papers']} abstracts, {c2['n_journals']} journals</span></div>
  <p class="q">Keyword search (TF-IDF) is precise about words, meaning search (bge embeddings) about ideas. For <i>“ragi for diabetic patients”</i> the two top-10
  lists share only <b>{c2['ov_ragi']} paper</b>, and <b>{c2['nw_ragi']} of the 10</b> meaning hits contain none of the query words (they say millets, diabetes, glucose).
  A careful reviewer runs both.</p>
  <h4>A map of the literature ({c2['map_method']} of the bge vectors, 8 clusters)</h4>
  {map_svg}
  <p class="cap">Silhouette only {c2['sil']} (research themes touch), but ARI {c2['ari']} with the six search topics: the clusters rediscover them and split millets
  ({c2['millet_clusters']} clusters) and crop yield (classical machine learning vs deep learning).</p>
  <h4>A cluster that grows</h4>
  {trend_svg}
  <p class="cap">The disease-detection cluster holds {c2['dis_old']} % of 2010-19 abstracts and {c2['dis_new']} % of 2025-26 ones; partly real growth, partly how the open-access sample was drawn.</p>
  <div class="dec"><b class="k">Decision.</b> A reading list of the 12 abstracts closest to the two millet questions, starting with <i>{e(c2['read_first'])}</i> ({c2['read_first_year']});
  {c2['read_recent']} of the 12 are from 2023 or later, {c2['read_ccby']} are CC BY. Use the cluster labels as review section headings.</div>
 </div>

 <div class="panel">
  <div class="ph"><span class="num">3</span><span class="pt">Ask the literature: RAG with a refusal rule</span></div>
  <p class="q">A question <b class="a">→</b> bge finds the top {c3['top_k']} of {c2['n_papers']} abstracts <b class="a">→</b> <b class="bad">refuse if the best score is below {thr:.2f}</b>
   <b class="a">→</b> {e(x3['model'].split('/')[-1])} answers citing [1]–[{c3['top_k']}] <b class="a">→</b> a faithfulness screen <b class="a">→</b> staff (and NLLB for Kannada).</p>
  <h4>Retrieval decides whether to answer at all</h4>
  {ret_svg}
  <p class="cap">Keyword retrieval still returns three papers for the price question (best score {c3['kw_q3_best']}): a retriever never says “nothing relevant” unless a rule makes it.
  With the refusal rule switched off, the model answered from a tomato pest paper: “{e(c3['forced_q3_short'])}”</p>
  <h4>Faithfulness screen: does each sentence cite a source that supports it?</h4>
  {faith_svg}
  <p class="leg">{leg}</p>
  <p class="cap">With retrieval, {c3['rag_supported']} of {c3['rag_sentences']} sentences are supported and {c3['rag_badcite']} cite a source number that does not exist (only {c3['top_k']} were given);
  without retrieval, {c3['closed_supported']} of {c3['closed_sentences']}. About {c3['rag_seconds']} s per draft on a laptop CPU.</p>
  <div class="dec"><b class="k">Decision for a KVK.</b> RAG drafts answers <b>for staff</b>, not farmers: refuse below {thr:.2f}, show every source with its DOI, send any flagged sentence back to a person,
  and have a specialist sign off doses, chemicals and health claims. Never use the no-retrieval model for advice.</div>
 </div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Case studies · Graphical abstract",
            "NLP for agricultural decisions: three case studies, tested honestly",
            "Routing farmer helpline messages, mining 960 research abstracts, and answering questions from the literature with retrieval, refusal and a faithfulness check",
            body, 1920, css)
render(html, "GA_Case_Studies")
