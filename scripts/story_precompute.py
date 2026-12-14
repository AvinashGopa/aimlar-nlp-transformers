"""Precompute every number shown on docs/story.html ("From a farmer's question to a Transformer").

    ~/Desktop/Agromet_AI_CBP_2026/.venv/bin/python scripts/story_precompute.py

Writes
    docs/assets/story_data.js   window.STORY_DATA = {...}   (data for the widgets)
    results/story_keys.json     every number or output quoted in the page text
    results/story_bge_abstracts.npy  cache of the 960 bge abstract vectors (re-used on re-runs)

CPU only, seeds fixed, greedy decoding wherever an exact saved output matters. Uses only models already in the
local Hugging Face cache (HF_HUB_OFFLINE=1).
"""
import base64
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForSeq2SeqLM,
                          AutoModelForSequenceClassification, AutoTokenizer)

ROOT = Path(__file__).resolve().parents[1]
OUT_JS = ROOT / "docs" / "assets" / "story_data.js"
OUT_KEYS = ROOT / "results" / "story_keys.json"
BGE_CACHE = ROOT / "results" / "story_bge_abstracts.npy"
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(max(1, os.cpu_count() or 1))

SENT = "My ragi leaves show brown spots after rain. What should I spray?"
KANNADA = "ಮಳೆಯ ನಂತರ ರಾಗಿ ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಚುಕ್ಕೆಗಳು"          # "after rain, brown spots on ragi leaves"
KANNADA_GLOSS = "after rain, brown spots on ragi leaves"
GPT_PROMPT = "To control leaf spot in finger millet, farmers should"

T0 = time.time()
K, D = {}, {}          # keys (quoted in text) and widget data


def r(x, n=3):
    return float(round(float(x), n))


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------------------------- tokenizers
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = tok(SENT)
ids = enc["input_ids"]
toks = tok.convert_ids_to_tokens(ids)
K["sentence"] = SENT
K["sentence_lower"] = SENT.lower()
K["n_words"] = len(SENT.split())
K["db_vocab"] = tok.vocab_size
K["db_tokens"] = toks
K["db_ids"] = ids
K["db_n_tokens"] = len(toks)
K["ragi_pieces"] = tok.tokenize("ragi")
single_word_check = ["ragi", "millet", "finger", "rice", "wheat", "maize", "paddy", "sorghum", "fungicide", "pesticide",
                     "fertilizer", "mancozeb", "tractor", "spray", "blast", "plant", "leaf", "drought"]
K["word_pieces"] = {w: tok.tokenize(w) for w in single_word_check}
K["kan_sentence"] = KANNADA
K["kan_gloss"] = KANNADA_GLOSS
K["kan_db_tokens"] = tok.tokenize(KANNADA)
K["kan_db_ids"] = tok(KANNADA, add_special_tokens=False)["input_ids"]
K["kan_db_n_unk"] = sum(t == "[UNK]" for t in K["kan_db_tokens"])
K["kan_n_words"] = len(KANNADA.split())
# why: how many Kannada pieces does the English vocabulary hold, and what does its normaliser (lower-case + strip accents) do?
K["db_kn_vocab"] = sorted(w for w in tok.get_vocab() if any("\u0c80" <= ch <= "\u0cff" for ch in w))
K["kan_db_normalized"] = tok.backend_tokenizer.normalizer.normalize_str(KANNADA)

ntok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
K["nllb_vocab"] = len(ntok)
K["kan_nllb_tokens"] = ntok.tokenize(KANNADA)
K["kan_nllb_ids"] = ntok.convert_tokens_to_ids(K["kan_nllb_tokens"])
K["kan_nllb_n"] = len(K["kan_nllb_tokens"])
K["en_nllb_tokens"] = ntok.tokenize(SENT)
K["en_nllb_n"] = len(K["en_nllb_tokens"])
print(f"tokenizers done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- DistilBERT encoder
db = AutoModel.from_pretrained("distilbert-base-uncased", attn_implementation="eager").eval()
cfg = db.config
K["d_model"], K["n_layers"], K["n_heads"], K["d_ff"] = cfg.dim, cfg.n_layers, cfg.n_heads, cfg.hidden_dim
K["d_head"] = cfg.dim // cfg.n_heads
K["max_pos"] = cfg.max_position_embeddings
E = db.embeddings.word_embeddings.weight.detach().numpy()
P = db.embeddings.position_embeddings.weight.detach().numpy()
K["E_shape"] = list(E.shape)
K["P_shape"] = list(P.shape)

# heat strip: first 32 dims of each token's static input vector
D["strip"] = {"tokens": toks, "dims": 32, "rows": [[r(v, 3) for v in E[i, :32]] for i in ids]}
K["strip_min"] = r(min(min(row) for row in D["strip"]["rows"]), 3)
K["strip_max"] = r(max(max(row) for row in D["strip"]["rows"]), 3)

# cosine similarities between static input embeddings (single-token words only)
cw = ["rice", "wheat", "maize", "paddy", "harvest", "rain", "drought", "leaf", "spray", "fungus", "tractor", "truck", "car", "cow"]
assert all(len(tok.tokenize(w)) == 1 for w in cw)
vec = {w: E[tok.convert_tokens_to_ids(w)] for w in cw}
D["cosine"] = {"words": cw, "m": [[r(cos(vec[a], vec[b]), 3) for b in cw] for a in cw]}
pairs = {}
for a, b in [("rice", "wheat"), ("rice", "paddy"), ("rice", "maize"), ("rice", "tractor"), ("tractor", "truck"),
             ("rain", "drought"), ("spray", "fungus"), ("rice", "car"), ("leaf", "cow"), ("truck", "car")]:
    pairs[f"{a}-{b}"] = r(cos(vec[a], vec[b]), 3)
K["cos_pairs"] = pairs

# nearest neighbours in the whole vocabulary (static embeddings)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
nn = {}
for w in ["rice", "spray", "blast", "rain", "leaf"]:
    i = tok.convert_tokens_to_ids(w)
    s = En @ En[i]
    order = [j for j in np.argsort(-s) if j != i]
    nb = []
    for j in order:
        t = tok.convert_ids_to_tokens(int(j))
        if t.startswith("[") or t.startswith("##"):
            continue
        nb.append([t, r(s[j], 3)])
        if len(nb) == 8:
            break
    nn[w] = nb
K["static_neighbours"] = nn

# attention weights, all layers and heads, for the farmer's sentence
with torch.no_grad():
    out = db(**tok(SENT, return_tensors="pt"), output_attentions=True, output_hidden_states=True)
att = np.stack([a[0].numpy() for a in out.attentions])          # (layers, heads, n, n)
n = len(toks)
K["att_shape"] = list(att.shape)
row_sums = att.sum(-1)
K["att_rowsum_maxdev"] = float(np.abs(row_sums - 1).max())
D["att"] = {"tokens": toks, "w": [[[[r(v, 3) for v in row] for row in att[l, h]] for h in range(att.shape[1])]
                                    for l in range(att.shape[0])]}
sep, cls = n - 1, 0
heads = []
for l in range(att.shape[0]):
    for h in range(att.shape[1]):
        A = att[l, h]
        to_sep = float(A[:, sep].mean())
        to_cls = float(A[:, cls].mean())
        prev = float(np.mean([A[i, i - 1] for i in range(1, n)]))
        nxt = float(np.mean([A[i, i + 1] for i in range(0, n - 1)]))
        selfw = float(np.mean(np.diag(A)))
        punct = [i for i, t in enumerate(toks) if t in (".", "?")]
        to_punct = float(A[:, punct].sum(1).mean())
        ent = float(np.mean(-(A * np.log(A + 1e-12)).sum(1)))
        kind = ("[SEP]" if to_sep > 0.5 else "previous word" if prev > 0.5 else "next word" if nxt > 0.5
                else "itself" if selfw > 0.5 else "[CLS]" if to_cls > 0.5 else "punctuation" if to_punct > 0.5 else "spread out")
        heads.append({"layer": l + 1, "head": h + 1, "sep": r(to_sep), "cls": r(to_cls), "prev": r(prev), "next": r(nxt),
                      "self": r(selfw), "punct": r(to_punct), "entropy": r(ent), "kind": kind})
D["heads"] = heads
kc = Counter(h["kind"] for h in heads)
K["head_kinds"] = dict(kc)
K["n_heads_total"] = len(heads)
K["n_heads_sep"] = kc.get("[SEP]", 0)
K["n_heads_prev"] = kc.get("previous word", 0)
K["n_heads_next"] = kc.get("next word", 0)
K["n_heads_spread"] = kc.get("spread out", 0)
best_prev = max(heads, key=lambda h: h["prev"])
best_sep = max(heads, key=lambda h: h["sep"])
best_next = max(heads, key=lambda h: h["next"])
K["head_best_prev"] = best_prev
K["head_best_sep"] = best_sep
K["head_best_next"] = best_next
# where does "spray" look in the last layer (averaged over heads)?
i_spray = toks.index("spray")
avg_last = att[-1].mean(0)[i_spray]
top = np.argsort(-avg_last)[:4]
K["spray_last_layer_top"] = [[toks[j], r(avg_last[j], 3)] for j in top]
# a "content" head: among heads not mainly on [SEP]/[CLS]/punctuation, where does "spray" look most strongly
content = [h for h in heads if h["kind"] == "spread out"]
best_c = None
for h in content:
    A = att[h["layer"] - 1, h["head"] - 1]
    row = A[i_spray].copy()
    row[[0, sep]] = 0
    j = int(np.argmax(row))
    if best_c is None or row[j] > best_c[2]:
        best_c = (h["layer"], h["head"], float(row[j]), toks[j])
K["spray_content_head"] = {"layer": best_c[0], "head": best_c[1], "weight": r(best_c[2]), "to": best_c[3]}
# strongest link from "spray" / "spots" to ANOTHER word (not [CLS], [SEP], punctuation or itself), over all 72 heads
skip = {0, sep} | {i for i, t in enumerate(toks) if t in (".", "?")}
for wname in ("spray", "spots", "##i"):
    iw = toks.index(wname)
    best = None
    for l in range(att.shape[0]):
        for h in range(att.shape[1]):
            row = att[l, h, iw].copy()
            row[list(skip | {iw})] = 0
            j = int(np.argmax(row))
            if best is None or row[j] > best[2]:
                best = (l + 1, h + 1, float(row[j]), toks[j])
    K[f"wordlink_{wname.strip('#')}"] = {"layer": best[0], "head": best[1], "weight": r(best[2]), "to": best[3]}
print(f"attention done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- toy Q, K, V
words4 = ["rain", "delayed", "paddy", "sowing"]
X = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0], [0, 1, 0]], float)
WQ = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0]], float)
WK = np.array([[0, 1, 1], [1, 0, 0], [0, 1, 0]], float)
WV = np.array([[1, 0, 0], [0, 1, 1], [1, 0, 1]], float)
Q, Kt, V = X @ WQ, X @ WK, X @ WV
assert (np.abs(V).sum(1) > 0).all(), "no all-zero value rows"
S = Q @ Kt.T
Ss = S / math.sqrt(3)
A = np.exp(Ss - Ss.max(1, keepdims=True))
A = A / A.sum(1, keepdims=True)
Z = A @ V
D["toy"] = {"words": words4, "X": X.tolist(), "WQ": WQ.tolist(), "WK": WK.tolist(), "WV": WV.tolist(),
            "Q": Q.tolist(), "K": Kt.tolist(), "V": V.tolist(), "S": S.tolist(),
            "Ss": [[r(v, 3) for v in row] for row in Ss], "A": [[r(v, 3) for v in row] for row in A],
            "Z": [[r(v, 3) for v in row] for row in Z]}
K["toy"] = {"S_rain_paddy": S[0, 2], "Ss_rain_paddy": r(Ss[0, 2], 3), "A_row0": [r(v, 3) for v in A[0]],
            "Z_row0": [r(v, 3) for v in Z[0]], "sqrt3": r(math.sqrt(3), 3), "rowsums": [r(v, 3) for v in A.sum(1)]}

# --------------------------------------------------------------------------------------------- parameter counting
def count(m):
    return int(sum(p.numel() for p in m.parameters()))


L0 = db.transformer.layer[0]
d = cfg.dim
K["params_layer"] = count(L0)
K["params_layer_attn"] = count(L0.attention)
K["params_layer_ffn"] = count(L0.ffn)
K["params_layer_ln"] = count(L0.sa_layer_norm) + count(L0.output_layer_norm)
K["params_12d2"] = 12 * d * d
K["params_4d2"] = 4 * d * d
K["params_8d2"] = 8 * d * d
K["params_layer_vs_12d2_pct"] = r(100 * (K["params_layer"] - 12 * d * d) / (12 * d * d), 2)
K["params_embeddings"] = count(db.embeddings)
K["params_word_emb"] = int(E.size)
K["params_pos_emb"] = int(P.size)
K["params_all_layers"] = count(db.transformer)
K["params_total"] = count(db)
K["params_word_emb_pct"] = r(100 * E.size / K["params_total"], 1)

# --------------------------------------------------------------------------------------------- contextual vectors across layers
CTX = {
    "blast": {"word": "blast", "base": "rice blast disease spread quickly in the field after the rain.",
              "same": "neck blast was seen on the paddy panicles this season.",
              "other": "the blast from the explosion broke all the windows."},
    "plant": {"word": "plant", "base": "each ragi plant produced five tillers in the dry season.",
              "same": "the tomato plant wilted because the soil was too dry.",
              "other": "the sugar processing plant employs many workers in the town."},
}
ctx_out = {}
for key, c in CTX.items():
    vecs = {}
    for role in ("base", "same", "other"):
        e = tok(c[role], return_tensors="pt")
        tk = tok.convert_ids_to_tokens(e["input_ids"][0])
        assert tk.count(c["word"]) == 1, (c[role], tk)
        j = tk.index(c["word"])
        with torch.no_grad():
            hs = db(**e, output_hidden_states=True).hidden_states
        vecs[role] = [h[0, j].numpy() for h in hs]
    same = [r(cos(vecs["base"][l], vecs["same"][l]), 3) for l in range(len(vecs["base"]))]
    other = [r(cos(vecs["base"][l], vecs["other"][l]), 3) for l in range(len(vecs["base"]))]
    ctx_out[key] = {**c, "same_cos": same, "other_cos": other}
D["ctx"] = ctx_out
K["ctx"] = ctx_out
print(f"contextual done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- fill-mask
mlm = AutoModelForMaskedLM.from_pretrained("distilbert-base-uncased").eval()
K["params_mlm_total"] = count(mlm)
MASKS = ["my ragi leaves show brown [MASK] after rain.",
         "rice [MASK] is a fungal disease spread by wind and rain.",
         "the farmer sprayed a [MASK] to control the leaf spot."]
fm = []
for s in MASKS:
    e = tok(s, return_tensors="pt")
    mi = int((e["input_ids"][0] == tok.mask_token_id).nonzero()[0])
    with torch.no_grad():
        lg = mlm(**e).logits[0, mi]
    pr = torch.softmax(lg, -1)
    top = torch.topk(pr, 5)
    fm.append({"text": s, "top": [[tok.convert_ids_to_tokens(int(i)), r(p, 4)] for p, i in zip(top.values, top.indices)]})
D["fillmask"] = fm
K["fillmask"] = fm
# probability of the true word "spots" in the first sentence -> masked-LM loss
e = tok(MASKS[0], return_tensors="pt")
mi = int((e["input_ids"][0] == tok.mask_token_id).nonzero()[0])
with torch.no_grad():
    pr = torch.softmax(mlm(**e).logits[0, mi], -1)
p_spots = float(pr[tok.convert_tokens_to_ids("spots")])
K["mlm_p_spots"] = r(p_spots, 4)
K["mlm_loss_spots"] = r(-math.log(p_spots), 3)
K["mlm_rank_spots"] = int((pr > p_spots).sum()) + 1
del mlm
print(f"fill-mask done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- bge search
ab = pd.read_csv(ROOT / "data" / "agri_abstracts.csv")
fq = pd.read_csv(ROOT / "data" / "farmer_queries.csv")
btok = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
bge = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5").eval()


def bge_encode(texts, bs=16, max_len=512):
    vs = []
    for i in range(0, len(texts), bs):
        b = btok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        with torch.no_grad():
            h = bge(**b).last_hidden_state[:, 0]
        vs.append(torch.nn.functional.normalize(h, dim=-1).numpy())
    return np.vstack(vs)


docs_text = (ab["title"].fillna("") + ". " + ab["abstract"].fillna("")).tolist()
if BGE_CACHE.exists() and np.load(BGE_CACHE).shape[0] == len(docs_text):
    AV = np.load(BGE_CACHE)
else:
    t1 = time.time()
    AV = bge_encode(docs_text)
    np.save(BGE_CACHE, AV)
    K["bge_abstract_seconds"] = round(time.time() - t1)
QPREFIX = "Represent this sentence for searching relevant passages: "
qv = bge_encode([QPREFIX + SENT])[0]
sims = AV @ qv
order = np.argsort(-sims)[:5]
K["bge_dim"] = int(AV.shape[1])
K["n_abstracts"] = int(len(ab))
K["bge_top"] = [{"title": ab.title[i], "year": int(ab.year[i]), "doi": ab.doi[i], "journal": ab.journal[i],
                 "topic": ab.topic[i], "cos": r(sims[i], 3)} for i in order]
K["bge_median_cos"] = r(np.median(sims), 3)
RQ = "fungal leaf spot and blast disease management in finger millet"
rv = bge_encode([QPREFIX + RQ])[0]
rs = AV @ rv
ro = np.argsort(-rs)[:5]
K["bge_query2"] = RQ
K["bge_top2"] = [{"title": ab.title[i], "year": int(ab.year[i]), "doi": ab.doi[i], "journal": ab.journal[i],
                  "topic": ab.topic[i], "cos": r(rs[i], 3)} for i in ro]
low = (ab["title"].fillna("") + " " + ab["abstract"].fillna("")).str.lower()
K["n_abs_blast"] = int(low.str.contains("blast").sum())
K["n_abs_finger_millet"] = int(low.str.contains("finger millet").sum())
K["n_abs_leaf_spot"] = int(low.str.contains("leaf spot").sum())
K["n_abs_ragi"] = int(low.str.contains(r"\bragi\b", regex=True).sum())
# similar farmer messages (synthetic data set)
FV = bge_encode(fq["query"].tolist(), bs=64, max_len=64)
sv = bge_encode([SENT])[0]
fs = FV @ sv
fo = np.argsort(-fs)[:5]
K["similar_queries"] = [{"query": fq["query"][i], "label": fq["label"][i], "cos": r(fs[i], 3)} for i in fo]
K["n_queries"] = int(len(fq))
del bge
print(f"bge done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- zero-shot "sort the message"
nli_t = AutoTokenizer.from_pretrained("typeform/distilbert-base-uncased-mnli")
nli = AutoModelForSequenceClassification.from_pretrained("typeform/distilbert-base-uncased-mnli").eval()
ent_id = [i for i, l in nli.config.id2label.items() if l.lower().startswith("entail")][0]
labels = sorted(fq["label"].unique())
scores = []
for lab in labels:
    e = nli_t(SENT, f"This message is about {lab}.", return_tensors="pt")
    with torch.no_grad():
        scores.append(float(nli(**e).logits[0, ent_id]))
pz = np.exp(np.array(scores) - max(scores))
pz /= pz.sum()
K["zeroshot"] = sorted([[lab, r(p, 3)] for lab, p in zip(labels, pz)], key=lambda x: -x[1])
del nli
print(f"zero-shot done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- distilgpt2 next token
gt = AutoTokenizer.from_pretrained("distilgpt2")
gpt = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
K["gpt_vocab"] = len(gt)
K["gpt_params"] = count(gpt)
e = gt(GPT_PROMPT, return_tensors="pt")
K["gpt_prompt"] = GPT_PROMPT
K["gpt_prompt_tokens"] = gt.convert_ids_to_tokens(e["input_ids"][0])
with torch.no_grad():
    lg = gpt(**e).logits[0, -1].numpy().astype(np.float64)
order = np.argsort(-lg)
TOPS = 400
D["gpt"] = {"prompt": GPT_PROMPT, "n": int(len(lg)),          # all logits as little-endian float32, base64
            "logits_b64": base64.b64encode(lg.astype("<f4").tobytes()).decode(),
            "top_ids": [int(i) for i in order[:TOPS]], "top_str": [gt.decode([int(i)]) for i in order[:TOPS]]}
p1 = np.exp(lg - lg.max())
p1 /= p1.sum()
K["gpt_top15"] = [[gt.decode([int(i)]), r(lg[i], 2), r(p1[i], 4)] for i in order[:15]]
K["gpt_top1_p"] = r(p1[order[0]], 4)
K["gpt_top15_mass"] = r(p1[order[:15]].sum(), 3)
# how many tokens are needed to reach 90 % probability at T = 1
K["gpt_nucleus90"] = int(np.searchsorted(np.cumsum(p1[order]), 0.9) + 1)
sp = gt.encode(" spray")
K["gpt_spray_ids"] = sp
if len(sp) == 1:
    K["gpt_p_spray"] = r(p1[sp[0]], 4)
    K["gpt_loss_spray"] = r(-math.log(p1[sp[0]]), 3)
    K["gpt_rank_spray"] = int((p1 > p1[sp[0]]).sum()) + 1
with torch.no_grad():
    g = gpt.generate(**e, max_new_tokens=30, do_sample=False, pad_token_id=gt.eos_token_id)
K["gpt_greedy"] = gt.decode(g[0, e["input_ids"].shape[1]:])


def ppl(text):
    ee = gt(text, return_tensors="pt")
    with torch.no_grad():
        return float(torch.exp(gpt(**ee, labels=ee["input_ids"]).loss))


rng = np.random.default_rng(42)
w = SENT.split()
shuf = " ".join(rng.permutation(w))
K["ppl_sentence"] = r(ppl(SENT), 1)
K["ppl_shuffled"] = r(ppl(shuf), 1)
K["shuffled_sentence"] = shuf
del gpt
print(f"gpt done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- instruction-tuned answer (exhibit)
qt = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
qm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").eval()
msgs = [{"role": "user", "content": SENT}]
prompt = qt.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
e = qt(prompt, return_tensors="pt")
with torch.no_grad():
    g = qm.generate(**e, max_new_tokens=110, do_sample=False, pad_token_id=qt.eos_token_id)
K["qwen_answer"] = qt.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True).strip()
K["qwen_params"] = count(qm)
del qm
print(f"qwen done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- NLLB translation
nm = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").eval()
ntok.src_lang = "eng_Latn"
e = ntok(SENT, return_tensors="pt")
with torch.no_grad():
    g = nm.generate(**e, forced_bos_token_id=ntok.convert_tokens_to_ids("kan_Knda"), max_new_tokens=60, num_beams=1,
                    do_sample=False)
K["nllb_kannada"] = ntok.decode(g[0], skip_special_tokens=True)
K["nllb_kannada_n_tokens"] = len(ntok.tokenize(K["nllb_kannada"]))
K["nllb_params"] = count(nm)
del nm
print(f"nllb done {time.time() - T0:.0f}s")

# --------------------------------------------------------------------------------------------- counting words in the 960 abstracts
words = [re.findall(r"[a-z]+", t.lower()) for t in docs_text]
uni = Counter(w for ws in words for w in ws)
bi = Counter((a, b) for ws in words for a, b in zip(ws, ws[1:]))
K["n_tokens_abstracts"] = int(sum(uni.values()))
K["n_types_abstracts"] = int(len(uni))
K["n_bigram_types"] = int(len(bi))
K["bigram_once_pct"] = r(100 * sum(1 for v in bi.values() if v == 1) / len(bi), 1)
K["unigram_once_pct"] = r(100 * sum(1 for v in uni.values() if v == 1) / len(uni), 1)
leaf_next = Counter({b: c for (a, b), c in bi.items() if a == "leaf"})
K["leaf_count"] = int(uni["leaf"])
K["leaf_next"] = [[w2, int(c)] for w2, c in leaf_next.most_common(8)]
K["leaf_next_types"] = int(len(leaf_next))
for a, b in [("ragi", "leaves"), ("brown", "spots"), ("leaf", "spot"), ("leaf", "blast"), ("finger", "millet")]:
    K[f"bigram_{a}_{b}"] = int(bi[(a, b)])
K["count_ragi"] = int(uni["ragi"])
K["count_blast"] = int(uni["blast"])
# document-term sparsity
vocab_docs = [set(ws) for ws in words]
nz = sum(len(s) for s in vocab_docs)
K["dtm_zero_pct"] = r(100 * (1 - nz / (len(vocab_docs) * len(uni))), 2)
K["dtm_avg_distinct"] = r(nz / len(vocab_docs), 1)
print(f"counts done {time.time() - T0:.0f}s")

K["runtime_seconds"] = round(time.time() - T0)
K["versions"] = {"torch": torch.__version__, "transformers": __import__("transformers").__version__}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if math.isnan(float(o)) else float(o)
    return o


OUT_KEYS.parent.mkdir(exist_ok=True)
OUT_KEYS.write_text(json.dumps(clean(K), indent=1, ensure_ascii=False), encoding="utf-8")
D["keys"] = clean(K)
js = "window.STORY_DATA = " + json.dumps(clean(D), separators=(",", ":"), ensure_ascii=False) + ";\n"
OUT_JS.write_text(js, encoding="utf-8")
print(f"wrote {OUT_JS} ({len(js.encode()) / 1e6:.2f} MB) and {OUT_KEYS}; total {K['runtime_seconds']} s")
