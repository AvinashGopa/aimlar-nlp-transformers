"""Precompute the data of the Session 2 Part C explorers -> docs/assets/s2_data.js (window.S2_DATA).

    ~/Desktop/Agromet_AI_CBP_2026/.venv/bin/python scripts/s2_make_data.py

C1  QKV calculator: the toy matrices of the notebook (scripts/s2_content.py TOY) and NumPy reference results for the
    presets, so the page self-test can check the JavaScript arithmetic against NumPy.
C2  sqrt(d_k) demo: random dot products q.k (unit-variance entries) for d_k = 1 ... 512, their variance, and the
    average largest softmax weight with and without scaling (all computed here with NumPy, seed 42).
C3  positional encoding: a reference PE table (d = 16, positions 0-9) for the self-test.
C4  generation loop: distilgpt2 greedy decoding step by step (top-5 next tokens per step) and the real attention of
    the last layer (mean over 12 heads) for the final sequence (CPU, float32, greedy, so the output is reproducible).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "scripts"))
from s2_content import TOY  # noqa: E402


def softmax_rows(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)


def attention(X, WQ, WK, WV, scale=True, causal=False):
    X, WQ, WK, WV = (np.array(m, dtype=float) for m in (X, WQ, WK, WV))
    Q, K, V = X @ WQ, X @ WK, X @ WV
    S = Q @ K.T
    Ss = S / np.sqrt(K.shape[1]) if scale else S.copy()
    if causal:
        Ss = np.where(np.triu(np.ones_like(Ss, dtype=bool), k=1), -np.inf, Ss)
    A = softmax_rows(Ss)
    return {"Q": Q, "K": K, "V": V, "S": S, "A": A, "Z": A @ V}


def r(a, nd=10):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def presets():
    X = np.array(TOY["X"], float)
    eye = np.eye(4).tolist()
    rng = np.random.default_rng(7)
    rand = [np.round(rng.uniform(-1.5, 1.5, (4, 4)), 1).tolist() for _ in range(4)]
    out = {
        "agri": {"label": "Agri example (notebook section 1)", "X": TOY["X"], "W_Q": TOY["W_Q"], "W_K": TOY["W_K"], "W_V": TOY["W_V"]},
        "identity": {"label": "Identity weights: Q = K = V = X", "X": TOY["X"], "W_Q": eye, "W_K": eye, "W_V": eye},
        "double": {"label": "Embeddings doubled (sharper attention)", "X": (2 * X).tolist(), "W_Q": TOY["W_Q"], "W_K": TOY["W_K"], "W_V": TOY["W_V"]},
        "random": {"label": "Random numbers (seed 7)", "X": rand[0], "W_Q": rand[1], "W_K": rand[2], "W_V": rand[3]},
    }
    for p in out.values():
        res = attention(p["X"], p["W_Q"], p["W_K"], p["W_V"])
        resc = attention(p["X"], p["W_Q"], p["W_K"], p["W_V"], causal=True)
        p["ref"] = {"S": r(res["S"]), "A": r(res["A"]), "Z": r(res["Z"]), "A_causal": r(resc["A"])}
    return out


def scaling():
    rng = np.random.default_rng(42)
    dks = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    out = {"dks": dks, "samples": {}, "var": {}, "top_raw": {}, "top_scaled": {}, "sat_raw": {}, "example": {}}
    for dk in dks:
        q, k = rng.standard_normal((20000, dk)), rng.standard_normal((20000, dk))
        dots = (q * k).sum(axis=1)
        out["var"][dk] = round(float(dots.var()), 3)
        out["samples"][dk] = np.round(dots[:1500], 2).tolist()
        qq, kk = rng.standard_normal((2000, 1, dk)), rng.standard_normal((2000, 10, dk))
        raw = (qq * kk).sum(axis=2)
        top_raw, top_sc = softmax_rows(raw).max(axis=1), softmax_rows(raw / np.sqrt(dk)).max(axis=1)
        out["top_raw"][dk], out["top_scaled"][dk] = round(float(top_raw.mean()), 4), round(float(top_sc.mean()), 4)
        out["sat_raw"][dk] = round(float(100 * (top_raw > 0.99).mean()), 1)
        out["example"][dk] = np.round(raw[0], 3).tolist()
    return out


def pe_ref(n_pos=10, d=16):
    pos = np.arange(n_pos)[:, None]
    omega = 1.0 / 10000 ** (2 * np.arange(d // 2) / d)
    pe = np.zeros((n_pos, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(pos * omega), np.cos(pos * omega)
    return {"d": d, "pe": r(pe, 12)}


def generation(prompt="The farmer checked the weather forecast and decided to", max_steps=8):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    transformers.logging.set_verbosity_error()
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2", attn_implementation="eager").eval()
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    n_prompt = ids.shape[1]
    steps = []
    for _ in range(max_steps):
        with torch.no_grad():
            p = model(input_ids=ids).logits[0, -1].softmax(-1)
        top = p.topk(5)
        cands = [[tok.decode([int(i)]), round(float(v), 4)] for v, i in zip(top.values, top.indices)]
        nxt = int(top.indices[0])                              # greedy
        if tok.decode([nxt]).strip() == "" and "\n" in tok.decode([nxt]):
            break
        steps.append({"cands": cands, "chosen": tok.decode([nxt])})
        ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    with torch.no_grad():
        att = model(input_ids=ids, output_attentions=True).attentions
    last = att[-1][0].mean(0).numpy()                          # last layer, mean over heads: (n, n)
    first = att[0][0].mean(0).numpy()
    tokens = [tok.decode([int(i)]) for i in ids[0]]
    return {"prompt": prompt, "tokens": tokens, "n_prompt": n_prompt, "steps": steps, "att_last": r(last, 4), "att_first": r(first, 4),
            "n_layers": len(att), "n_heads": att[-1].shape[1], "first_token_share_last": round(float(last[1:, 0].mean()), 3)}


def main():
    data = {"presets": presets(), "scaling": scaling(), "pe_ref": pe_ref(), "gen": generation(),
            "tokens": TOY["tokens"], "features": TOY["features"]}
    js = "/* Session 2 explorer data, written by scripts/s2_make_data.py: do not edit by hand. */\nwindow.S2_DATA = " + \
         json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n"
    out = ROOT / "docs" / "assets" / "s2_data.js"
    out.write_text(js, encoding="utf-8")
    g = data["gen"]
    print(f"{out.name}: {len(js) / 1e3:.0f} kB | greedy: {g['prompt']}{''.join(s['chosen'] for s in g['steps'])} | "
          f"first-token share (last layer) {g['first_token_share_last']}")
    print("var(q.k):", data["scaling"]["var"])
    json.dump({"greedy": "".join(s["chosen"] for s in g["steps"]), "first_token_share_last": g["first_token_share_last"],
               "var": data["scaling"]["var"], "top_raw": data["scaling"]["top_raw"], "top_scaled": data["scaling"]["top_scaled"]},
              open(ROOT / "results" / "s2_explorer_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
