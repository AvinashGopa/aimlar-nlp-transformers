"""Graphical abstract, Session 1: text mining of 704 farmer helpline messages and 960 research abstracts.
Every number comes from results/s1_nb1_keys.json (the tables inside it are JSON strings)."""
import numpy as np
from ga_nlp import *

a = keys("s1_nb1_keys")
ladder = J(a, "ladder_json")
zipf = J(a, "zipf_json")
cov = J(a, "cov_json")
nmf = J(a, "nmf_json")
trend = J(a, "trend_json")

# guards: the plotted tables agree with the quoted keys
assert [r["vocabulary"] for r in ladder] == [int(a[f"voc{i}"]) for i in range(6)]
assert round(100 * (1 - int(a["voc5"]) / int(a["voc0"]))) == a["voc_drop"]
tau = a["tau"]
row = lambda split: next(r for r in cov[split] if abs(r[0] - tau) < 1e-9)
assert abs(row("rnd")[1] - a["cov_rnd"]) < 0.06 and abs(row("rnd")[2] - a["acc_rnd"]) < 0.06
assert abs(row("tpl")[1] - a["cov_tpl"]) < 0.06 and abs(row("tpl")[2] - a["acc_tpl_tau"]) < 0.06
assert abs(cov["tpl"][0][2] - a["acc_all_tpl"]) < 0.06 and abs(a["acc_all_tpl"] - a["acc_tpl"]) < 0.06
assert len(nmf) == a["nmf_distinct"] and zipf["rank"][0] == 1
assert a["n_test_tpl"] == 182 and a["scheme_to_n"] <= a["scheme_n"]
tt = {"crop disease": a["tt_disease"], "soil health": a["tt_soil"], "irrigation": a["tt_irrigation"],
      "pest management": a["tt_pest"], "crop yield": a["tt_yield"], "millets": a["tt_millets"]}
assert set(tt) == set(J(a, "topterms_json"))

mpl_style()

# (1) cleaning ladder: vocabulary per step
lab = {"0 split on spaces": "split on spaces", "1 lower-case": "lower-case", "2 remove punctuation": "remove punctuation",
       "3 remove numbers": "remove numbers", "4 remove stop words": "remove stop words", "5 stem (Porter)": "stem (Porter)"}
fig, ax = plt.subplots(figsize=(fw(510), 1.95))
y = np.arange(len(ladder))[::-1]
v = [r["vocabulary"] for r in ladder]
ax.barh(y, v, height=0.64, color=[GREEN] + [TEAL] * 4 + [BLUE])
for yi, r in zip(y, ladder):
    ax.text(r["vocabulary"] + 5, yi, f"{r['vocabulary']}", va="center", fontsize=10.5, fontweight="bold")
    ax.annotate(f"({r['tokens']:,} tokens)", (r["vocabulary"], yi), xytext=(30, 0), textcoords="offset points", va="center", fontsize=9.8, color=GREY)
ax.set_yticks(y); ax.set_yticklabels([lab[r["index"]] for r in ladder], fontsize=10.8)
ax.set_xlim(0, max(v) * 1.55)
ax.set_xlabel("distinct words in the 704 messages")
fig.tight_layout(pad=0.3)
ladder_svg = svg(fig)

# (2) Zipf
fig, ax = plt.subplots(figsize=(fw(270), 2.8))
r_, f_ = np.array(zipf["rank"]), np.array(zipf["freq"])
ax.loglog(r_, f_, "o", ms=3, color=BLUE)
m = (r_ >= 10) & (r_ <= 1000)
c = np.polyfit(np.log10(r_[m]), np.log10(f_[m]), 1)
assert abs(c[0] - a["zipf_slope"]) < 0.05
xx = np.array([10, 1000])
ax.plot(xx, 10 ** np.polyval(c, np.log10(xx)), color=GOLD, lw=2.4)
ax.text(30, 10 ** np.polyval(c, np.log10(30)) * 2.2, f"slope {a['zipf_slope']:.2f}".replace("-", "−"), color=GOLDTXT, fontsize=10.5, fontweight="bold")
ax.set_xlabel("rank of the word")
ax.set_ylabel("count")
ax.annotate(f'"{a["top_word"]}"', (1, f_[0]), xytext=(10, -6), textcoords="offset points", fontsize=10, color=GREY)
fig.tight_layout(pad=0.3)
zipf_svg = svg(fig)

# (4) the leakage lesson
fig, ax = plt.subplots(figsize=(fw(285), 2.0))
xs = np.arange(2)
f1 = [a["f1_random"], a["f1_tpl"]]
ax.bar(xs, f1, width=0.58, color=["#B7C2C6", RED])
for xi, val in zip(xs, f1):
    ax.text(xi, val + 0.025, f"{val:.2f}", ha="center", fontsize=12, fontweight="bold")
ax.axhline(1 / 7, color=GREY, lw=1, ls=(0, (3, 2)))
ax.text(1.34, 1 / 7 + 0.03, "chance\n1/7", fontsize=9.6, color=GREY, ha="left", va="bottom")
ax.set_xticks(xs); ax.set_xticklabels(["random\nsplit", "unseen\nphrasing"], fontsize=10.8)
ax.set_ylim(0, 1.12); ax.set_ylabel("macro-F1")
ax.set_xlim(-0.5, 1.75)
fig.tight_layout(pad=0.3)
leak_svg = svg(fig)

# (5) coverage vs accuracy as the confidence threshold rises
fig, ax = plt.subplots(figsize=(fw(285), 2.0))
for split, col, nm in (("rnd", "#9AA6AA", "random split"), ("tpl", RED, "unseen phrasing")):
    t = np.array(cov[split])
    ax.plot(t[:, 1], t[:, 2], "o-", color=col, lw=2, ms=4, label=nm)
    rr = row(split)
    ax.plot(rr[1], rr[2], "o", color=GOLD, ms=8, mec=INK, mew=0.8, zorder=5)
ax.annotate(f"τ = {tau}", (row("tpl")[1], row("tpl")[2]), xytext=(8, 8), textcoords="offset points", fontsize=10, color=GOLDTXT, fontweight="bold")
ax.invert_xaxis()
ax.set_xlabel("answered automatically (%)")
ax.set_ylabel("accuracy (%)")
ax.set_ylim(38, 104)
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.66), fontsize=9.6, handlelength=1.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
cov_svg = svg(fig)

# (6) the "trend" is partly a change in which papers were sampled
fig, ax = plt.subplots(figsize=(fw(590), 1.85))
groups = ["“deep learning”\nmentioned", "crop-disease\npapers"]
early, late = [a["dl_early"], a["cd_early"]], [a["dl_late"], a["cd_late"]]
xs = np.arange(2)
ax.bar(xs - 0.19, early, width=0.36, color="#B7C2C6", label=f"2010-17 ({a['n_early']} abstracts)")
ax.bar(xs + 0.19, late, width=0.36, color=BLUE, label=f"2024-26 ({a['n_late']})")
for xi, (e0, e1) in enumerate(zip(early, late)):
    ax.text(xi - 0.19, e0 + 0.8, f"{e0:g}", ha="center", fontsize=10)
    ax.text(xi + 0.19, e1 + 0.8, f"{e1:g}", ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels(groups, fontsize=10.5)
ax.set_ylabel("% of abstracts")
ax.set_ylim(0, max(late) * 1.45)
ax.legend(loc="upper left", fontsize=9.6, handlelength=1, borderaxespad=0.05, ncol=1)
fig.tight_layout(pad=0.3)
trend_svg = svg(fig)

_tt = list(tt.items())
tt_rows = "".join(f"<tr><td>{e(q1)}</td><td>{e(t1)}</td><td>{e(q2)}</td><td>{e(t2)}</td></tr>" for (q1, t1), (q2, t2) in zip(_tt[:3], _tt[3:]))
nmf_rows = "".join(f"<tr><td>{i}</td><td>{', '.join(w[:5])}</td></tr>" for i, w in nmf.items())

css = NLP_CSS + f"""
.main {{ display: grid; grid-template-columns: 560px 620px 1fr; gap: 16px; align-items: stretch; height: 100%; }}
.col {{ display: grid; gap: 14px; }}
.c1 {{ grid-template-rows: auto 1fr; }}
.c2 {{ grid-template-rows: auto 1fr; }}
.c3 {{ grid-template-rows: 1fr auto; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
.tt td {{ font-size: 13.8px; padding: 3px 4px; border-bottom: 1px solid #E8ECEA; vertical-align: top; line-height: 1.28; }}
.tt td:nth-child(odd) {{ font-weight: 700; color: {GREEN}; white-space: nowrap; width: 1%; padding-right: 10px; }}
.big {{ font-size: 15px; line-height: 1.4; }}
.kn {{ font-family: "Kannada Sangam MN", "Noto Sans Kannada", sans-serif; }}
ul.b {{ margin: 4px 0 0 18px; }}
ul.b li {{ font-size: 14px; line-height: 1.36; margin-bottom: 2px; }}
"""

body = f"""
<div class="main">
 <div class="col c1">
  <div class="panel">
   <div class="ph"><span class="num">1</span><span class="pt">Clean the text, and see what is lost</span></div>
   <p class="q">{a['n_q']} synthetic helpline messages ({a['pct_codemix']} % mix Kannada words in Latin letters) climb a cleaning ladder.</p>
   {ladder_svg}
   <p class="cap">The vocabulary shrinks by {a['voc_drop']} %, but the fertilizer grade <b>19:19:19</b> disappears with the numbers and
   “top dressing” becomes “dressing” (<i>top</i> is a stop word).</p>
   <ul class="b">
    <li><b>Negation trap:</b> <i>not</i> is on the stop list, so “not resistant to blast” = “resistant to blast”; {a['abs_neg_pct']} % of the abstracts contain not / no / without / never.</li>
    <li><b>Kannada script:</b> scikit-learn's default token pattern turns the {a['kn_unicode_n']}-word Kannada message into {a['kn_sklearn_n']} broken pieces (<span class="kn">{e(a['kn_sklearn_tokens'])}</span>); a Unicode-aware split keeps all {a['kn_unicode_n']} words.</li>
   </ul>
  </div>
  <div class="panel">
   <div class="ph"><span class="num">2</span><span class="pt">Count words: Zipf, bag of words, TF-IDF</span></div>
   <div class="two" style="grid-template-columns: 270px 1fr">
    <div>{zipf_svg}</div>
    <div><p class="cap" style="margin-top:0">{a['n_abs']} real abstracts: {a['n_tokens_abs']} tokens, {a['vocab_abs']} distinct words. The top 100 words make up
    <b>{a['top100_share']} %</b> of the text; <b>{a['hapax_pct']} %</b> of the words occur once. Bag of words: {a['dtm_cols1']} columns, only
    <b>{a['dtm_dense1']} %</b> of the cells non-zero (bigrams {a['dtm_cols2']} columns).</p></div>
   </div>
  </div>
 </div>

 <div class="col c2">
  <div class="panel">
   <div class="ph"><span class="num">3</span><span class="pt">Keyword search: cosine of TF-IDF vectors</span></div>
   <p class="big">“drip irrigation water saving” works: the top hit is <i>{e(a['drip_top'])}</i> (cosine {a['drip_top_cos']}).
   “finger millet blast resistance” finds the one relevant abstract at rank {a['best_blast_rank']} (cosine {a['blast_top_cos']}), but the next hit scores almost the same
   ({a['blast_second_cos']}): only <b>{a['n_blast_abs']} of {a['n_abs']}</b> abstracts mention blast, and the score never says “nothing more to find”.
   Synonyms defeat it: {a['n_finger']} abstracts say <i>finger millet</i>, {a['n_ragi']} <i>ragi</i>, {a['n_eleusine']} <i>Eleusine</i>; {a['n_ragi_only']} say ragi but never finger millet.</p>
   <h4>Counting can still learn meaning: word vectors from co-occurrence (PPMI + SVD)</h4>
   <table class="tt"><tr><td>millet</td><td>{e(a['nb_millet'])}</td></tr><tr><td>irrigation</td><td>{e(a['nb_irrigation'])}</td></tr>
   <tr><td>drought</td><td>{e(a['nb_drought'])}</td></tr></table>
   <p class="cap">Nobody told the computer these pairs. But “blast” occurs only {a['n_blast_tok']} times, too rare for a vector, and each word gets <b>one</b> vector whatever its sense.</p>
  </div>
  <div class="panel">
   <div class="ph"><span class="num">4</span><span class="pt">Route messages to 7 desks: the leakage lesson</span></div>
   <p class="q">TF-IDF + logistic regression, tested two ways on {a['n_test_tpl']} messages. The helpline will receive <b>new phrasings</b>, so hold out whole templates.</p>
   <div class="two">
    <div><h4>Same model, two test sets</h4>{leak_svg}
     <p class="cap">Accuracy {a['acc_random']} % vs <b>{a['acc_tpl']} %</b>. In the random split {a['tpl_seen_pct']} % of test messages share a template with training
     (median similarity to the nearest training message {a['nn_random_med']} vs {a['nn_tpl_med']}): it measures memory, not understanding.</p></div>
    <div><h4>Answer only when confident?</h4>{cov_svg}
     <p class="cap">At τ = {tau} the random split looks solved ({a['cov_rnd']} % answered, {a['acc_rnd']} % right). On new phrasings only {a['cov_tpl']} % pass, and just
     <b>{a['acc_tpl_tau']} %</b> of those are right.</p></div>
   </div>
   <div class="note"><b>What goes wrong:</b> {a['n_wrong']} of {a['n_test_tpl']} messages reach the wrong desk; code-mixed messages are misrouted {a['mixed_err']:g} % of the time, English ones {a['english_err']:g} %.
   The <b>{a['worst_class']}</b> desk is found {a['worst_recall']} % of the time ({a['scheme_to_n']} of {a['scheme_n']} go to {a['scheme_to']}). Use it to suggest the top two desks
   (right {a['top2_tpl']} % of the time), not to answer farmers.</div>
  </div>
 </div>

 <div class="col c3">
  <div class="panel">
   <div class="ph"><span class="num">5</span><span class="pt">Topics and trends in 960 abstracts</span></div>
   <h4>Top TF-IDF terms of each search query (idf down-weights common words)</h4>
   <table class="tt">{tt_rows}</table>
   <h4>NMF finds {a['nmf_distinct']} topics without any labels</h4>
   <table class="tt">{nmf_rows}</table>
   <p class="cap"><b>{a['nmf_purity']} %</b> of the abstracts fall in the topic that matches their search query.</p>
   <h4>A keyword “trend”, read with care</h4>
   {trend_svg}
   <p class="cap">“Deep learning” rises from {a['dl_early']:g} % to {a['dl_late']} %, but the sample also changed: crop-disease papers went from {a['cd_early']} % to {a['cd_late']} %,
   and they mention deep learning far more ({a['dl_cd_late']} % vs {a['dl_other_late']} % in 2024-26). Part of the trend is <b>which papers were picked</b>.</p>
  </div>
  <div class="panel take">
   <div class="ph"><span class="num">6</span><span class="pt">Take-home</span></div>
   <p>Counting words is fast, transparent and a strong baseline, but every cleaning step is a decision about meaning (numbers, negations, Kannada).
   Test the way the tool will be used: a random split gave macro-F1 {a['f1_random']}, unseen phrasing only <b>{a['f1_tpl']}</b>. Words cannot match synonyms or new phrasings;
   that is the job of embeddings and Transformers in Session 2.</p>
  </div>
 </div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Session 1 · Graphical abstract",
            "Text mining: from farmer messages and abstracts to numbers you can trust",
            "Cleaning, counting, TF-IDF search, a desk-routing classifier tested honestly, and topics in 704 helpline messages and 960 research abstracts",
            body, 1920, css)
render(html, "GA_Session1_Text_Mining")
