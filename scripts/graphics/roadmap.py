"""Course roadmap: what do you want to do with agricultural text -> which method (climb the ladder only as far as needed)
-> what to check before trusting it. Mostly conceptual; the course results quoted come from the keys files."""
from ga_nlp import *

s1, s2, st = keys("s1_nb1_keys"), keys("s2_nb1_keys"), keys("story_keys")
c1, c2, c3 = keys("s3_nb1_keys"), keys("s3_nb2_keys"), keys("s3_nb3_keys")
x3 = J(c3, "x_cs3")
x1 = J(c1, "x_cs1")
thr = x3["threshold"]

# guards: the quoted numbers agree across the files that report them
assert abs(num(c1["f1_honest"]) - s1["f1_tpl"]) < 0.006 and abs(num(c1["f1_random"]) - s1["f1_random"]) < 0.006 and c1["tfidf_f1"] == c1["f1_honest"]
assert abs(num(c1["f1_honest"]) - x1["honest_f1"]) < 0.006 and abs(num(c1["bge_lr_f1"]) - x1["models"][0]["f1"]) < 0.006
assert c1["best_f1"] == c1["bge_lr_f1"] and c1["best_name"].startswith("(d) bge")
assert c1["to_human"] == 100 - c1["cov_best"]
assert c3["best_q3"] < thr <= min(c3["best_q1"], c3["best_q2"])
assert c3["rag_supported"] + c3["rag_badcite"] + c3["rag_nocite"] <= c3["rag_sentences"]
assert st["kan_db_n_unk"] == st["kan_n_words"] and "ರಿಗಿ" in st["nllb_kannada"]
qa = st["qwen_answer"].lower()
assert "overwater" in qa and "fung" not in qa

W = 2400


def card(title, how, when, course):
    return (f'<div class="ac"><div class="at">{title}</div>'
            f'<div class="row"><span class="lab">How</span>{how}</div>'
            f'<div class="row"><span class="lab use">Use when</span><span class="usex">{when}</span></div>'
            f'<div class="course">{course}</div></div>')


TASKS = [
    ("Classify", "TF-IDF + logistic regression first; then sentence embeddings + logistic regression; fine-tune an encoder only with many varied labels",
     "routing helpline messages to desks, tagging reports or advisories",
     f"desk routing, unseen phrasing: TF-IDF macro-F1 {c1['tfidf_f1']}, bge + logistic {c1['bge_lr_f1']}"),
    ("Search", "keyword search (TF-IDF cosine) and meaning search (bge embeddings); run both and compare",
     "finding papers, past answers or similar complaints",
     f"“ragi for diabetic patients”: the two top-10 lists share {c2['ov_ragi']} paper; {c2['nw_ragi']} meaning hits use none of the query words"),
    ("Extract themes and facts", "top TF-IDF terms, NMF topics, clusters of embeddings with automatic labels; rules or NER for crops, pests, doses",
     "mapping a literature, following trends, structuring reports",
     f"NMF topics match the queries for {s1['nmf_purity']} %; 8 clusters, ARI {c2['ari']}"),
    ("Answer questions", f"retrieval-augmented generation (RAG): fetch the top {c3['top_k']} abstracts, answer with numbered sources, refuse below a score",
     "the question is covered by a trusted document collection",
     f"refused the tomato-price question (score {c3['best_q3']} &lt; {thr:.2f}); {c3['rag_supported']} of {c3['rag_sentences']} answer sentences supported"),
    ("Translate", "an encoder-decoder (NLLB-200); first check that the tokenizer can read the script",
     "advisories in Kannada, Hindi and other languages",
     f"DistilBERT reads {st['kan_n_words']} Kannada words as {st['kan_db_n_unk']} × [UNK]; NLLB wrote ರಿಗಿ for ರಾಗಿ"),
    ("Generate", "a decoder LLM with temperature or top-p; give it sources and keep a person in the loop",
     "drafting text for staff to edit, never final advice",
     f"Qwen2.5-0.5B blamed overwatering, not a fungal disease; scrambled text perplexity {s2['ppl_bad']:,} vs {s2['ppl_good']}"),
]
task_cards = "".join(card(*t) for t in TASKS)

RUNGS = [
    ("1", "Count words", "TF-IDF + logistic regression, keyword search, NMF topics",
     "a few hundred labelled texts; runs in the browser; every weight can be read",
     f"honest macro-F1 {c1['tfidf_f1']}; misses synonyms (ragi, finger millet, Eleusine)"),
    ("2", "Embeddings", f"sentence vectors (bge, {st['bge_dim']} numbers): similarity for search and zero-shot, + logistic regression",
     "no or few labels; a laptop CPU",
     f"zero-shot {c1['bge_zs_f1']}, + logistic regression <b>{c1['bge_lr_f1']}</b>: best in the course"),
    ("3", "Fine-tuned encoder", f"DistilBERT ({s2['db_total_m']} M parameters) retrained end to end on your labels",
     "thousands of varied labelled examples; a GPU helps",
     f"{c1['ft_min']}–{c1['ft_max']} over 3 seeds: {c1['n_train']} messages from {c1['n_train_tpl']} templates are too few"),
    ("4", "Decoder LLM + retrieval (RAG)", "a small instruction model answers from the retrieved documents, citing them",
     "a curated document index, a refusal rule, a faithfulness screen and expert sign-off",
     f"{c3['rag_supported']} of {c3['rag_sentences']} sentences supported, {c3['rag_badcite']} cite a source that does not exist; without retrieval {c3['closed_supported']} of {c3['closed_sentences']} supported"),
]
rung_html = ""
for i, (no, name, how, needs, course) in enumerate(RUNGS):
    rung_html += (f'<div class="rung" style="margin-top:{(3 - i) * 26}px"><div class="rn"><span class="sn">{no}</span>{name}</div>'
                  f'<div class="row"><span class="lab">How</span>{how}</div>'
                  f'<div class="row"><span class="lab use">Needs</span><span class="usex">{needs}</span></div>'
                  f'<div class="course">{course}</div></div>')
    if i < 3:
        rung_html += f'<div class="arrow">{ARROW_R}</div>'

CHECKS = [
    ("Held-out, unseen data", "hold out whole templates, years or sources, never random near-copies",
     f"{c1['shared_tpl']} % of random-split test messages shared a template with training"),
    ("Leakage", "fit cleaning, vocabulary and thresholds on the training part only",
     f"random split macro-F1 {c1['f1_random']}, unseen phrasing {c1['f1_honest']}"),
    ("Macro-F1, per class", "accuracy hides the small desks; report every class",
     f"the scheme desk was found {s1['worst_recall']} % of the time (TF-IDF)"),
    ("Coverage vs accuracy", "act automatically only above a confidence threshold, re-checked on real data",
     f"τ = {c1['tau_best']}: {c1['cov_best']} % routed at {c1['acc_routed']} %, {c1['to_human']} % to a person"),
    ("Faithfulness", "every generated sentence must cite a real source that supports it",
     f"{c3['rag_badcite']} of {c3['rag_sentences']} RAG sentences cited a source that does not exist"),
    ("Human review", "a specialist signs off doses, chemicals and health claims; a native speaker checks translations",
     "fluent is not correct"),
    ("Privacy", "remove names, phone numbers and exact locations; prefer local models for farmer data",
     "every model in the course ran on a laptop CPU"),
]
check_html = "".join(f'<div class="ck"><div class="ct">{t}</div><div class="cx">{d}</div><div class="course">{r}</div></div>' for t, d, r in CHECKS)


def diamond(text, w, h, cls=""):
    return (f'<div class="dia {cls}" style="width:{w}px;height:{h}px">'
            f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polygon points="{w / 2},2 {w - 2},{h / 2} {w / 2},{h - 2} 2,{h / 2}" '
            f'fill="#FFFFFF" stroke="{GOLD}" stroke-width="3"/></svg><div class="dt">{text}</div></div>')


css = NLP_CSS + f"""
#page {{ padding: 30px 40px 20px; }}
#content > div {{ zoom: 1.07; }}
h1 {{ font-size: 40px; }}
.sub {{ font-size: 19px; }}
.logo {{ height: 100px; }}
.foot {{ font-size: 14.5px; }}
.top {{ display: grid; grid-template-columns: 1fr 520px 1fr; gap: 0 40px; align-items: center; }}
.h0 {{ border: 2px solid {GREEN}; padding: 10px 14px; font-size: 16px; line-height: 1.42; }}
.h0 b.k {{ color: {GREEN}; font-size: 17px; }}
.rightbox {{ display: grid; grid-template-columns: 1fr; gap: 10px; }}
.keys {{ border: 1.2px solid {LGREY}; padding: 8px 14px; font-size: 15px; line-height: 1.6; }}
.dia {{ position: relative; margin: 0 auto; }}
.dia svg {{ position: absolute; left: 0; top: 0; }}
.dt {{ position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; text-align: center; font-size: 21px; font-weight: 700; color: {INK}; line-height: 1.22; padding: 0 17%; }}
.dia.small .dt {{ font-size: 17px; padding: 0 16%; }}
.stub {{ height: 22px; width: 3.2px; background: {GOLD}; margin: 0 auto; }}
.busrow {{ position: relative; display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; }}
.busrow::before {{ content: ""; position: absolute; top: 0; left: calc((100% - 60px) / 12); right: calc((100% - 60px) / 12); border-top: 3.2px solid {GOLD}; }}
.busrow > div {{ display: flex; justify-content: center; padding-top: 2px; }}
.g6 {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; }}
.ac {{ border: 1.4px solid {GREEN}; padding: 8px 11px; background: #fff; }}
.at {{ font-size: 18px; font-weight: 700; color: {GREEN}; margin-bottom: 4px; line-height: 1.22; }}
.row {{ font-size: 14.6px; line-height: 1.34; margin-bottom: 3px; }}
.lab {{ font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em; color: {BLUE}; margin-right: 5px; }}
.lab.use {{ color: {GOLDTXT}; }}
.usex {{ color: {GOLDTXT}; }}
.course {{ font-size: 13.8px; color: {GREY}; border-top: 1px solid #E6EAE8; padding-top: 4px; margin-top: 4px; line-height: 1.3; }}
.bar {{ border: 2px solid {GREEN}; background: #EFF3F1; padding: 7px 14px; display: flex; justify-content: space-between; align-items: baseline; gap: 16px; margin-top: 14px; }}
.bar.s2 {{ border-color: {BLUE}; background: #EEF3F8; }}
.bar.s3 {{ border-color: {RED}; background: #FBEFED; }}
.sh {{ font-size: 20px; font-weight: 700; color: {GREEN}; line-height: 1.25; }}
.sn {{ color: {GOLD}; margin-right: 9px; }}
.bar .r {{ font-size: 15px; color: {GREY}; }}
.ladder {{ display: grid; grid-template-columns: 1fr 34px 1fr 34px 1fr 34px 1fr; align-items: end; margin-top: 10px; }}
.rung {{ border: 1.6px solid {BLUE}; border-bottom-width: 5px; padding: 8px 12px; background: #fff; }}
.rn {{ font-size: 18.5px; font-weight: 700; color: {INK}; margin-bottom: 4px; }}
.ladder .arrow {{ align-self: center; }}
.more {{ display: flex; align-items: center; gap: 12px; margin-top: 6px; font-size: 15px; color: {GREY}; }}
.more .line {{ flex: 1; height: 0; border-top: 2px dashed {GREY}; }}
.bottom {{ display: grid; grid-template-columns: 1fr 34px 330px 34px 430px; gap: 8px; align-items: center; margin-top: 10px; }}
.g7 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
.ck {{ border: 1.4px solid {RED}; padding: 7px 10px; background: #fff; }}
.ct {{ font-size: 16.5px; font-weight: 700; color: {RED}; margin-bottom: 2px; }}
.cx {{ font-size: 14.4px; line-height: 1.33; }}
.out {{ display: grid; gap: 12px; }}
.yes {{ border: 2px solid {OKGREEN}; padding: 8px 12px; font-size: 15px; line-height: 1.38; }}
.yes b {{ color: {OKGREEN}; }}
.no {{ border: 2px solid {RED}; padding: 8px 12px; font-size: 15px; line-height: 1.38; }}
.no b {{ color: {RED}; }}
.yn {{ font-size: 16px; font-weight: 700; }}
"""

body = f"""
<div>
<div class="top">
 <div class="h0"><b class="k">Agricultural text is data.</b> Farmer helpline messages (English, Kannada and code-mixed), advisories, survey answers and
  thousands of research abstracts. NLP turns them into decisions: which desk, which papers, which answer. Start from the decision and from the person who will read
  the output; choose the simplest method that passes an honest test.</div>
 {diamond("What do you want to do with agricultural text?", 520, 168)}
 <div class="rightbox">
  <div class="keys"><span class="sw2" style="display:inline-block;width:14px;height:14px;border:1.5px solid {GREEN};vertical-align:-2px;margin-right:5px"></span>task &nbsp;
   <span style="display:inline-block;width:14px;height:14px;border:1.5px solid {BLUE};border-bottom-width:4px;vertical-align:-2px;margin-right:5px"></span>method rung &nbsp;
   <span style="display:inline-block;width:14px;height:14px;border:1.5px solid {RED};vertical-align:-2px;margin-right:5px"></span>check<br>
   <span class="lab">How</span>method · <span class="usex"><b>Use when</b></span>: the situation · Grey: a result from this course</div>
  <div class="keys">Data used in the course: {c1['n_msgs']} synthetic helpline messages ({c1['pct_cm']} % code-mixed), {c2['n_papers']} open-access abstracts
   from {c2['n_journals']} journals, and one farmer's sentence followed through DistilBERT.</div>
 </div>
</div>
<div class="stub"></div>
<div class="busrow">{"".join(f'<div>{ARROW_D}</div>' for _ in TASKS)}</div>
<div class="g6">{task_cards}</div>

<div class="bar s2"><span class="sh"><span class="sn">1</span>Climb the method ladder only as far as the task needs</span>
 <span class="r">each rung needs more data, compute and checking; start with the baseline and keep it as the benchmark</span></div>
<div class="ladder">{rung_html}</div>
<div class="more"><span>simple, transparent, cheap</span><span class="line"></span><span>more capable, more data, more ways to fail →</span></div>

<div class="bar s3"><span class="sh"><span class="sn">2</span>Check before you trust</span>
 <span class="r">the same seven checks apply to every rung</span></div>
<div class="bottom">
 <div class="g7">{check_html}</div>
 <div class="arrow">{ARROW_R}</div>
 {diamond("Passes on unseen data, with a person in the loop?", 330, 190, "small")}
 <div class="arrow">{ARROW_R}</div>
 <div class="out">
  <div class="yes"><span class="yn" style="color:{OKGREEN}">Yes →</span> <b>deploy as an assistant to staff</b>: route only above the threshold, show sources, log every output and audit a weekly sample.</div>
  <div class="no"><span class="yn" style="color:{RED}">No →</span> <b>do not deploy</b>: collect more varied (and real) labelled text, try the next rung, or narrow the task, and test again. Fluent output is not evidence.</div>
 </div>
</div>
</div>
"""

html = page("ICAR AIMLAR Winter School · Course roadmap",
            "NLP for agricultural text: which task, which method, what to check",
            "The whole course in one decision flow: from counting words to embeddings, fine-tuned encoders and retrieval-augmented LLMs, with results from the practicals and case studies",
            body, W, css)
render(html, "NLP_Transformers_Roadmap")
