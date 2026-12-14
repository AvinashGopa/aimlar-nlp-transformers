/* Session 2 · Part C: interactive explorers for Transformers (no Python needed).
   window.S2_DATA (docs/assets/s2_data.js) holds numbers computed in Python by scripts/s2_make_data.py:
   NumPy reference results for the QKV presets, random dot products for the sqrt(d_k) demo, a reference
   positional-encoding table, and a real distilgpt2 greedy generation with its attention. */
(function () {
  "use strict";
  const CFG = { responsive: true, displaylogo: false, displayModeBar: false };
  const FONT = { family: "Segoe UI, system-ui, -apple-system, sans-serif", size: 12, color: "#1d2a31" };
  const BASE = { font: FONT, paper_bgcolor: "#fff", plot_bgcolor: "#fff", margin: { l: 70, r: 20, t: 40, b: 50 } };
  const COL = { navy: "#0F1D26", teal: "#1F7A6E", rust: "#C0632B", blue: "#1F5C8B", grey: "#8a979e", lime: "#8DB32A", red: "#B03A2E", light: "#e6e9e2" };
  const GREENS = [[0, "#ffffff"], [0.25, "#d6ecd0"], [0.5, "#8fca86"], [0.75, "#3f9a52"], [1, "#11592c"]];
  const DIVERGE = [[0, "#1F5C8B"], [0.5, "#ffffff"], [1, "#B03A2E"]];
  const $ = id => document.getElementById(id);
  const D = () => window.S2_DATA || {};
  const fmt = (v, nd = 2) => (v === -Infinity ? "−∞" : (Math.abs(v) < 5e-13 ? 0 : v).toFixed(nd));
  const lay = (extra) => Object.assign({}, BASE, extra);

  // ---------------------------------------------------------------- linear algebra
  const matmul = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0)));
  const T = A => A[0].map((_, j) => A.map(r => r[j]));
  function softmaxRows(S) {
    return S.map(row => {
      const m = Math.max(...row.filter(v => v !== -Infinity));
      const e = row.map(v => (v === -Infinity ? 0 : Math.exp(v - m)));
      const s = e.reduce((a, b) => a + b, 0);
      return e.map(v => v / s);
    });
  }
  function attention(X, WQ, WK, WV, scale, causal) {
    const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV);
    const S = matmul(Q, T(K)), dk = K[0].length;
    let Ss = S.map(r => r.map(v => (scale ? v / Math.sqrt(dk) : v)));
    if (causal) Ss = Ss.map((r, i) => r.map((v, j) => (j > i ? -Infinity : v)));
    const A = softmaxRows(Ss);
    return { Q, K, V, S, Ss, A, Z: matmul(A, V), dk };
  }
  function sinusoidal(nPos, d) {
    const pe = [];
    for (let p = 0; p < nPos; p++) {
      const row = new Array(d).fill(0);
      for (let i = 0; i < d / 2; i++) { const w = 1 / Math.pow(10000, (2 * i) / d); row[2 * i] = Math.sin(p * w); row[2 * i + 1] = Math.cos(p * w); }
      pe.push(row);
    }
    return pe;
  }
  const maxAbsDiff = (A, B) => Math.max(...A.flatMap((r, i) => r.map((v, j) => Math.abs(v - B[i][j]))));

  function heat(div, z, x, y, title, o = {}) {
    const text = z.map(r => r.map(v => (v === null ? "" : (v === -Infinity ? "−∞" : fmt(v, o.nd ?? 2)))));
    const zz = z.map(r => r.map(v => (v === -Infinity ? null : v)));
    const traces = [];
    if (o.maskBelow) {      // grey cells for −∞ (masked) entries
      traces.push({ type: "heatmap", z: z.map(r => r.map(v => (v === -Infinity ? 1 : null))), x, y, showscale: false,
        colorscale: [[0, "#d5d9d2"], [1, "#d5d9d2"]], hoverinfo: "skip", xgap: 1, ygap: 1 });
    }
    traces.push({ type: "heatmap", z: zz, x, y, text, texttemplate: o.noText ? "" : "%{text}", textfont: { size: o.fs || 12 },
      colorscale: o.colorscale || GREENS, zmin: o.zmin, zmax: o.zmax, zmid: o.zmid, showscale: o.showscale ?? false, xgap: 1, ygap: 1,
      hovertemplate: `${o.rowLab || "row"} %{y} · ${o.colLab || "column"} %{x}<br>value %{text}<extra></extra>` });
    if (o.maskBelow) traces.push({ type: "heatmap", z: z.map(r => r.map(v => (v === -Infinity ? 0 : null))), x, y, text: z.map(r => r.map(v => (v === -Infinity ? "−∞" : ""))),
      texttemplate: o.noText ? "" : "%{text}", textfont: { size: o.fs || 12, color: "#5D6D75" }, showscale: false, colorscale: [[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], hoverinfo: "skip" });
    Plotly.react(div, traces, lay({ title: { text: title, font: { size: 13.5 } }, height: o.height || 300,
      margin: { l: o.ml || 70, r: 15, t: 42, b: o.mb || 55 },
      xaxis: { title: { text: o.xt || "" }, side: "bottom", tickangle: o.tickangle || 0, automargin: true, type: "category" },
      yaxis: { title: { text: o.yt || "" }, autorange: "reversed", automargin: true, type: "category" } }), CFG);
  }

  // ---------------------------------------------------------------- C1 QKV calculator
  const MATS = ["X", "W_Q", "W_K", "W_V"];
  const MAT_HELP = { X: "X: one row per word (embedding)", W_Q: "W_Q: makes the queries", W_K: "W_K: makes the keys", W_V: "W_V: makes the values" };
  function c1build() {
    const host = $("c1-mats"); if (!host) return;
    const toks = D().tokens, feats = D().features;
    host.innerHTML = MATS.map(m => {
      const rows = m === "X" ? toks : feats, cols = m === "X" ? feats : ["d1", "d2", "d3", "d4"];
      return `<div class="mat-ed"><div class="mat-title">${MAT_HELP[m]}</div><table><thead><tr><th></th>${cols.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>` +
        rows.map((rn, i) => `<tr><th>${rn}</th>${cols.map((_, j) => `<td><input type="number" step="0.5" data-m="${m}" data-i="${i}" data-j="${j}"></td>`).join("")}</tr>`).join("") +
        "</tbody></table></div>";
    }).join("");
    const sel = $("c1-preset");
    sel.innerHTML = Object.entries(D().presets).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join("");
    $("c1-row").innerHTML = toks.map((t, i) => `<option value="${i}" ${i === 3 ? "selected" : ""}>${t}</option>`).join("");
    sel.addEventListener("change", () => { c1load(sel.value); c1draw(); });
    host.addEventListener("input", c1draw);
    ["c1-scale", "c1-causal", "c1-row"].forEach(id => $(id).addEventListener("change", c1draw));
    c1load("agri"); c1draw();
  }
  function c1load(key) {
    const p = D().presets[key];
    document.querySelectorAll("#c1-mats input").forEach(inp => { inp.value = p[inp.dataset.m][+inp.dataset.i][+inp.dataset.j]; });
  }
  function c1read() {
    const M = {}; MATS.forEach(m => { M[m] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]; });
    document.querySelectorAll("#c1-mats input").forEach(inp => { const v = parseFloat(inp.value); M[inp.dataset.m][+inp.dataset.i][+inp.dataset.j] = isFinite(v) ? v : 0; });
    return M;
  }
  function c1draw() {
    const M = c1read(), toks = D().tokens, scale = $("c1-scale").checked, causal = $("c1-causal").checked;
    const r = attention(M.X, M.W_Q, M.W_K, M.W_V, scale, causal);
    const o = { xt: "word looked at (key)", yt: "word asking (query)", rowLab: "query", colLab: "key", height: 300 };
    heat("c1a", r.S, toks, toks, "1 · scores Q Kᵀ", Object.assign({ colorscale: DIVERGE, zmid: 0 }, o));
    heat("c1b", r.Ss, toks, toks, scale ? `2 · scaled: ÷ √d_k (= ${Math.sqrt(r.dk)})${causal ? ", causal mask" : ""}` : `2 · not scaled${causal ? ", causal mask" : ""}`,
      Object.assign({ colorscale: DIVERGE, zmid: 0, maskBelow: true }, o));
    heat("c1c", r.A, toks, toks, "3 · A = softmax of each row (rows sum to 1)", Object.assign({ zmin: 0, zmax: 1, showscale: true }, o));
    heat("c1d", r.Z, ["d1", "d2", "d3", "d4"], toks, "4 · Z = A V (new vector per word)", Object.assign({ colorscale: GREENS }, o, { xt: "dimension of the output", colLab: "dimension" }));
    const i = +$("c1-row").value, row = r.Ss[i], ex = row.map(v => (v === -Infinity ? 0 : Math.exp(v)));
    const sum = ex.reduce((a, b) => a + b, 0);
    const lines = toks.map((t, j) => `${toks[i]} → ${t.padEnd(8)} score ${fmt(r.S[i][j], 3).padStart(7)}` +
      `${scale ? ` ÷ ${Math.sqrt(r.dk)} = ${fmt(row[j], 3).padStart(7)}` : ""}   exp = ${row[j] === -Infinity ? "0 (masked)" : ex[j].toFixed(3).padStart(8)}` +
      `   weight = ${ex[j] === 0 ? "0.000" : (ex[j] / sum).toFixed(3)}`);
    lines.push(`sum of exp = ${sum.toFixed(3)}; the weights add up to ${r.A[i].reduce((a, b) => a + b, 0).toFixed(6)}`);
    lines.push(`z_${toks[i]} = ${r.A[i].map((a, j) => `${a.toFixed(3)}·v_${toks[j]}`).join(" + ")} = [${r.Z[i].map(v => v.toFixed(3)).join(", ")}]`);
    $("c1-arith").textContent = lines.join("\n");
    const top = r.A.map((rw, k) => { const j = rw.indexOf(Math.max(...rw)); return `<b>${toks[k]}</b> → ${toks[j]} (${rw[j].toFixed(2)})`; });
    $("c1-stats").innerHTML = "Where each word looks most: " + top.join(" · ") +
      `. Largest weight in the table: ${Math.max(...r.A.flat()).toFixed(3)}.`;
  }

  // ---------------------------------------------------------------- C2 sqrt(d_k)
  function c2draw() {
    const sc = D().scaling, idx = +$("c2-dk").value, dk = sc.dks[idx];
    $("c2-dk-val").textContent = dk;
    const raw = sc.samples[dk], scaled = raw.map(v => v / Math.sqrt(dk));
    Plotly.react("c2a", [
      { type: "histogram", x: raw, name: "q·k (unscaled)", marker: { color: COL.rust }, opacity: 0.6, xbins: { size: 1 } },
      { type: "histogram", x: scaled, name: "q·k / √d_k (scaled)", marker: { color: COL.teal }, opacity: 0.6, xbins: { size: 0.5 } },
    ], lay({ barmode: "overlay", height: 320, title: { text: `1,500 random dot products, d_k = ${dk}`, font: { size: 13.5 } },
      xaxis: { title: { text: "value of the score" }, range: [-75, 75] }, yaxis: { title: { text: "count" } },
      legend: { orientation: "h", y: -0.25 }, margin: { l: 60, r: 15, t: 42, b: 85 } }), CFG);
    const ex = sc.example[dk], sm = a => { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), s = e.reduce((x, y) => x + y, 0); return e.map(v => v / s); };
    const keys = ex.map((_, j) => `key ${j + 1}`);
    Plotly.react("c2b", [
      { type: "bar", x: keys, y: sm(ex), name: "softmax(q·k)", marker: { color: COL.rust } },
      { type: "bar", x: keys, y: sm(ex.map(v => v / Math.sqrt(dk))), name: "softmax(q·k / √d_k)", marker: { color: COL.teal } },
    ], lay({ barmode: "group", height: 320, title: { text: "one query against 10 keys: attention weights", font: { size: 13.5 } },
      yaxis: { title: { text: "weight" }, range: [0, 1.02] }, legend: { orientation: "h", y: -0.25 }, margin: { l: 60, r: 15, t: 42, b: 85 } }), CFG);
    const xs = sc.dks;
    Plotly.react("c2c", [
      { x: xs, y: xs.map(d => sc.top_raw[d]), mode: "lines+markers", name: "unscaled", line: { color: COL.rust } },
      { x: xs, y: xs.map(d => sc.top_scaled[d]), mode: "lines+markers", name: "scaled by √d_k", line: { color: COL.teal } },
      { x: [dk, dk], y: [0, 1], mode: "lines", line: { color: COL.grey, dash: "dot" }, showlegend: false, hoverinfo: "skip" },
    ], lay({ height: 280, title: { text: "average largest weight among 10 keys (2,000 random rows per d_k)", font: { size: 13.5 } },
      xaxis: { type: "log", title: { text: "d_k (log scale)" }, tickvals: xs, ticktext: xs.map(String) }, yaxis: { title: { text: "largest weight" }, range: [0, 1] },
      legend: { orientation: "h", y: -0.3 }, margin: { l: 60, r: 15, t: 42, b: 80 } }), CFG);
    $("c2-stats").innerHTML = `d<sub>k</sub> = ${dk}: variance of q·k = <b>${sc.var[dk]}</b> (theory: ${dk}); after dividing by √d<sub>k</sub> = ${Math.sqrt(dk).toFixed(2)} it is about 1. ` +
      `Largest of 10 weights, on average: <b>${sc.top_raw[dk].toFixed(3)}</b> unscaled vs <b>${sc.top_scaled[dk].toFixed(3)}</b> scaled; ` +
      `${sc.sat_raw[dk]} % of unscaled rows give more than 0.99 to a single key.`;
  }

  // ---------------------------------------------------------------- C3 positional encoding
  function c3draw() {
    const d = +$("c3-d").value, pos = +$("c3-pos").value;
    $("c3-d-val").textContent = d; $("c3-pos-val").textContent = pos;
    const half = d / 2, nShow = Math.min(8, half);
    const pairs = [...new Set(Array.from({ length: nShow }, (_, k) => Math.round(k * (half - 1) / Math.max(1, nShow - 1))))];
    const R = 34, W = 120;
    let svg = `<svg viewBox="0 0 ${pairs.length * W} 152" class="clocks" role="img" aria-label="clock hands for position ${pos}">`;
    pairs.forEach((i, k) => {
      const w = 1 / Math.pow(10000, (2 * i) / d), th = pos * w, cx = k * W + W / 2, cy = 40;
      const period = 2 * Math.PI / w;
      svg += `<circle cx="${cx}" cy="${cy}" r="${R}" fill="#fff" stroke="#0F1D26" stroke-width="1.5"/>`;
      for (let t = 0; t < 12; t++) { const a = t * Math.PI / 6; svg += `<line x1="${cx + (R - 4) * Math.sin(a)}" y1="${cy - (R - 4) * Math.cos(a)}" x2="${cx + R * Math.sin(a)}" y2="${cy - R * Math.cos(a)}" stroke="#8a979e"/>`; }
      svg += `<line x1="${cx}" y1="${cy}" x2="${cx + (R - 6) * Math.sin(th)}" y2="${cy - (R - 6) * Math.cos(th)}" stroke="#C0632B" stroke-width="3" stroke-linecap="round"/>`;
      svg += `<circle cx="${cx}" cy="${cy}" r="3" fill="#0F1D26"/>`;
      svg += `<text x="${cx}" y="${cy + R + 16}" text-anchor="middle" class="ck1">pair ${i}: dims ${2 * i}, ${2 * i + 1}</text>`;
      svg += `<text x="${cx}" y="${cy + R + 30}" text-anchor="middle" class="ck2">1 turn = ${period < 1000 ? period.toFixed(1) : Math.round(period).toLocaleString("en")} pos.</text>`;
      svg += `<text x="${cx}" y="${cy + R + 44}" text-anchor="middle" class="ck2">sin ${Math.sin(th).toFixed(2)} · cos ${Math.cos(th).toFixed(2)}</text>`;
    });
    $("c3-clocks").innerHTML = svg + "</svg>";
    const nPos = 100, pe = sinusoidal(nPos, d);
    Plotly.react("c3a", [{ type: "heatmap", z: pe, colorscale: DIVERGE, zmin: -1, zmax: 1, colorbar: { thickness: 10 },
      hovertemplate: "position %{y} · dimension %{x}<br>%{z:.3f}<extra></extra>" }],
      lay({ height: 340, title: { text: `PE matrix: 100 positions × d = ${d} dimensions`, font: { size: 13.5 } },
        xaxis: { title: { text: "embedding dimension (even = sin, odd = cos)" } }, yaxis: { title: { text: "position" }, autorange: "reversed" },
        shapes: [{ type: "rect", xref: "paper", x0: 0, x1: 1, y0: pos - 0.5, y1: pos + 0.5, line: { color: COL.navy, width: 2 } }],
        margin: { l: 60, r: 15, t: 42, b: 55 } }), CFG);
    const sim = pe.map(row => row.reduce((s, v, j) => s + v * pe[pos][j], 0) / half);
    Plotly.react("c3b", [{ x: [...Array(nPos).keys()], y: sim, mode: "lines", line: { color: COL.blue }, name: "similarity" },
      { x: [pos], y: [1], mode: "markers", marker: { color: COL.rust, size: 9 }, name: "position " + pos }],
      lay({ height: 340, title: { text: `similarity of position ${pos} with every other position`, font: { size: 13.5 } },
        xaxis: { title: { text: "position" } }, yaxis: { title: { text: "PE(pos)·PE(p) / (d/2)" }, range: [-0.4, 1.05] }, showlegend: false,
        margin: { l: 60, r: 15, t: 42, b: 55 } }), CFG);
    $("c3-stats").innerHTML = `Position ${pos}, d = ${d}: the fastest hand (pair 0) turns once every ${(2 * Math.PI).toFixed(2)} positions; the slowest (pair ${half - 1}) ` +
      `once every ${Math.round(2 * Math.PI * Math.pow(10000, (2 * (half - 1)) / d)).toLocaleString("en")} positions. The similarity depends only on the distance |pos − p|, ` +
      `which is why PE(pos + k) can be written as a fixed rotation of PE(pos).`;
  }

  // ---------------------------------------------------------------- C4 causal mask + generation loop
  let c4t = 0, c4timer = null;
  function c4draw() {
    const g = D().gen, nSteps = g.steps.length;
    c4t = Math.max(0, Math.min(nSteps, c4t));
    const n = g.n_prompt + c4t, toks = g.tokens.slice(0, n);
    const labels = toks.map((t, i) => `${i + 1}·${t.trim() || "␣"}`);
    $("c4-text").innerHTML = toks.map((t, i) => `<span class="${i < g.n_prompt ? "tk-p" : (i === n - 1 && c4t > 0 ? "tk-new" : "tk-g")}">${t.replace(/ /g, "&nbsp;")}</span>`).join("") +
      (c4t < nSteps ? `<span class="tk-cursor">▌</span>` : "");
    const att = $("c4-layer").value === "first" ? g.att_first : g.att_last;
    const z = toks.map((_, i) => toks.map((_, j) => (j > i ? -Infinity : att[i][j])));
    heat("c4a", z, labels, labels, `causal attention, ${$("c4-layer").value} layer (mean of ${g.n_heads} heads), ${n} × ${n}`,
      { zmin: 0, zmax: 1, showscale: true, maskBelow: true, noText: n > 11, fs: 10, height: 470, tickangle: -50, ml: 95, mb: 95,
        xt: "token looked at", yt: "token asking", rowLab: "query", colLab: "key" });
    if (c4t < nSteps) {
      const st = g.steps[c4t];
      Plotly.react("c4b", [{ type: "bar", orientation: "h", y: st.cands.map(c => JSON.stringify(c[0])), x: st.cands.map(c => c[1]),
        marker: { color: st.cands.map((c, k) => (k === 0 ? COL.teal : "#b9c2c6")) }, text: st.cands.map(c => c[1].toFixed(3)), textposition: "outside",
        hovertemplate: "%{y}: %{x:.4f}<extra></extra>" }],
        lay({ height: 470, title: { text: `step ${c4t + 1}: top 5 candidates for the next token`, font: { size: 13.5 } },
          xaxis: { title: { text: "probability (softmax of the logits, T = 1)" }, range: [0, Math.max(...st.cands.map(c => c[1])) * 1.3] },
          yaxis: { autorange: "reversed", automargin: true }, margin: { l: 110, r: 30, t: 42, b: 55 } }), CFG);
      $("c4-stats").innerHTML = `Greedy decoding takes the most probable token, <b>${JSON.stringify(st.chosen)}</b> (${st.cands[0][1].toFixed(3)}). ` +
        `Press <b>Next token</b> to append it: the sequence grows by one row and one column, and the new row may look at every earlier token, never at later ones.`;
    } else {
      Plotly.react("c4b", [], lay({ height: 470, title: { text: "finished: the next greedy token is a line break", font: { size: 13.5 } },
        xaxis: { visible: false }, yaxis: { visible: false } }), CFG);
      $("c4-stats").innerHTML = `Done after ${nSteps} tokens. In the last layer, positions after the first put on average <b>${g.first_token_share_last}</b> of their attention ` +
        `on the very first token: GPT-2 models use it as a resting place when nothing else is relevant. The sentence is fluent and invented: the model has seen no forecast.`;
    }
    $("c4-count").textContent = `${c4t} / ${nSteps} new tokens`;
  }
  function c4stop() { if (c4timer) { clearInterval(c4timer); c4timer = null; $("c4-play").textContent = "⏵ Play"; } }

  // ---------------------------------------------------------------- self-test (run by common/test_page.py)
  window.PAGE_SELFTEST = function () {
    const fails = [], d = D();
    if (!d.presets) return ["S2_DATA missing"];
    for (const key of ["agri", "random", "double"]) {
      const p = d.presets[key], r = attention(p.X, p.W_Q, p.W_K, p.W_V, true, false), rc = attention(p.X, p.W_Q, p.W_K, p.W_V, true, true);
      const e = Math.max(maxAbsDiff(r.S, p.ref.S), maxAbsDiff(r.A, p.ref.A), maxAbsDiff(r.Z, p.ref.Z), maxAbsDiff(rc.A, p.ref.A_causal));
      if (!(e < 1e-8)) fails.push(`QKV preset ${key}: JS differs from NumPy by ${e}`);
      if (r.A.some(row => Math.abs(row.reduce((a, b) => a + b, 0) - 1) > 1e-12)) fails.push(`QKV preset ${key}: a row does not sum to 1`);
    }
    const pr = d.pe_ref, pe = sinusoidal(pr.pe.length, pr.d), e2 = maxAbsDiff(pe, pr.pe);
    if (!(e2 < 1e-9)) fails.push(`positional encoding: JS differs from NumPy by ${e2}`);
    ["c1c", "c2a", "c3a", "c4a"].forEach(id => { const el = $(id); if (!el || !el.data) fails.push(`chart ${id} not drawn`); });
    return fails;
  };

  function init() {
    if (!window.S2_DATA || !$("c1-mats")) return;
    c1build();
    $("c2-dk").addEventListener("input", c2draw); c2draw();
    $("c3-d").addEventListener("input", c3draw); $("c3-pos").addEventListener("input", c3draw); c3draw();
    $("c4-next").addEventListener("click", () => { c4stop(); c4t++; c4draw(); });
    $("c4-back").addEventListener("click", () => { c4stop(); c4t--; c4draw(); });
    $("c4-reset").addEventListener("click", () => { c4stop(); c4t = 0; c4draw(); });
    $("c4-layer").addEventListener("change", c4draw);
    $("c4-play").addEventListener("click", () => {
      if (c4timer) { c4stop(); return; }
      if (c4t >= D().gen.steps.length) c4t = 0;
      $("c4-play").textContent = "⏸ Pause"; c4draw();
      c4timer = setInterval(() => { if (c4t >= D().gen.steps.length) { c4stop(); return; } c4t++; c4draw(); }, 1600);
    });
    c4draw();
  }
  document.addEventListener("DOMContentLoaded", init);
  window.S2_EXPLORER = { attention, sinusoidal };
})();
